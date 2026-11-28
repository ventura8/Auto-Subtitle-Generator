# Key Logic & Pipeline

## Core Processing Pipeline (The 6-Step Flow)

1. **Audio Prep**: Extracts audio from video and converts it to **16kHz Mono
   32-bit Float WAV**.
1. **Vocal Separation**: Uses `BS-Roformer` to isolate vocals, removing
   background music/noise for better transcription accuracy. Inputs longer
   than `separation_chunk_minutes` (default 30) are separated in resumable
   chunks and the stems joined as 16 kHz mono, so multi-hour recordings are
   bounded in RAM and never approach the 4 GB WAV limit.
1. **AI Transcription**: Uses `faster-whisper` (Large-v3) with **Contextual
   Prompting** and anti-hallucination filtering by default. `--asr` /
   `asr.engine` can select NVIDIA Canary or Parakeet, or `auto` routing by
   language (see [ASR engine dispatch](#asr-engine-dispatch-defined-in-modulespipelinetranscriptionpy)).
1. **AI Translation**: Uses the configured translation engine (`nllb` or
   `translategemma`) in an **isolated subprocess** (`isolated_translator.py`).
   With `models.nllb: auto` the NLLB size is chosen to fit the card, and the
   batch is sized from the VRAM free once the model is loaded; cues are
   batched by length to keep padding small (see
   `docs/hardware_optimization.md`).
   For non-English source language, the pivot-to-English phase and
   target-language translations run inside the same batch worker so model
   weights are loaded once per file.
1. **Final Muxing**: Embeds the original video and all generated SRT tracks into
   a final `_multilang` file that keeps the input video extension.
1. **Processing Summaries**:
   - Per-file summary: Logs total processing speed, media duration, and elapsed
     time after each input file.
   - Multi-file batch summary: Logs aggregate counts, total media duration,
     elapsed time, overall speed, and a per-file stats list.

## Key Logic Components

### `_transcribe_video_audio` (orchestrated in `auto_subtitle.py`)

- **Role**: Simplified, single-function transcription logic.
- **Hallucination Protection**: Filters out known AI artifacts (e.g., "Thanks
  for watching") during silent/noisy periods.
- **Contextual Seeding**: Automatically uses the video filename as the initial
  prompt context.

### ASR engine dispatch (defined in `modules/pipeline/transcription.py`)

`transcribe_video_audio(video_path, model_mgr, forced_lang, forced_prompt)`
keeps its signature and returns `(segments, iso639_1, transcribe_path)` for
every engine.

```mermaid
graph TD
    P["_prepare_audio<br/>(temp WAV / vocal stem)"] --> E{"asr_settings.active_engine()"}
    E -- "whisper" --> W["Faster-Whisper<br/>(original path)"]
    E -- "canary / parakeet / auto" --> L{"--lang / whisper.language?"}
    L -- "yes" --> R
    L -- "no" --> S["open_pcm_source + block VAD<br/>(streamed spans)"]
    S --> V["Language vote<br/>(Whisper, 8 x 30 s windows)"]
    V --> R{"routing.resolve"}
    R -- "whisper (WARNING reason)" --> W
    R -- "canary / parakeet" --> N["offload Whisper, get_asr(engine)"]
    N -- "load failed / no VRAM (WARNING)" --> W
    N --> D["Batched decode + filters"]
    D -- "AsrEngineFailed (WARNING)" --> W
    D --> C["Cues -> Segments"]
```

1. **Whisper** (`engine == whisper`): the original path runs untouched — no
   extra decode, no language vote — unless
   `whisper.force_detected_language` is set without a forced language.
1. **Audio source** (`modules/asr/audio_source.py`): a 16 kHz mono WAV is
   read span by span through `soundfile`; any other file up to 30 min is
   decoded in memory; anything longer is transcoded once to
   `<base>_asr16k.wav` in the work directory (reused on resume when its
   length matches). Silero VAD runs in 600 s blocks with spans carried across
   block edges; spans are capped at `asr.max_segment_seconds`.
1. **Language** (`modules/asr/language_id.py`): a forced language is
   normalised to ISO 639-1. Otherwise Whisper's `detect_language` scores 8
   windows of 30 s spread across cumulative speech time and the summed
   probabilities pick the winner. A winner share below 0.6 logs a
   "mixed-language audio" warning. No speech, or no scorable window, leaves
   the language to Whisper.
1. **Routing** (`modules/asr/routing.py`): `auto` looks the language up in
   `asr.routes`. An unsupported or undetected language, a model that does
   not fit the free VRAM under `auto`, or a load failure falls back to
   Whisper with a WARNING. Under `auto`, Whisper reuses the model already
   loaded for the vote.
1. **NVIDIA decode** (`modules/asr/pipeline.py`, `canary.py`,
   `parakeet.py`): Whisper is offloaded, `ModelManager.get_asr(engine)`
   loads the pinned checkpoint, and spans are batched by length (order
   restored) with OOM bisection. Canary is given the source language;
   Parakeet TDT runs with the `tdt_guard` symbol cap and frame mask.
1. **Filters**: zlib ratio > 2.4, more than 25 chars/s, repeated-phrase
   loops, low Canary log-probability, then the known hallucination phrases;
   one WARNING summarises what was dropped.
1. **Decoded-speech guard**: at least 30 s of speech with less than 20 %
   decoded raises `AsrEngineFailed`, and the file is redone with Whisper in
   the voted language rather than treated as "no speech".
1. **Cues** (`modules/asr/cues.py`): Parakeet groups its token times into
   cues at sentence ends and pauses; Canary has no timestamps, so its text is
   split at punctuation and the proportional times are snapped to pauses a
   second, finer VAD pass finds inside each span. Romanian cedilla ş/ţ is
   folded to comma-below ș/ț for every engine.
1. **Cleanup**: `offload_whisper()` and `offload_asr()` run in `finally`.
   Translation later reuses an English pivot SRT or skips a target SRT only
   while its cue timings match the new source; a stale one is regenerated.

### Resume candidate selection (orchestrated in `auto_subtitle.py`)

- **Role**: Reuses valid source SRT files to avoid repeating transcription.
- **Translation safety**: When the recorded source language is available,
  configured translation-target SRT files are excluded from source candidates.
  If the recorded source is unavailable, existing SRT discovery remains a
  fallback for resumability.
- **Symlink hardening**: Candidate resume SRTs (`_read_resume_srt`), English
  pivot SRTs (`_load_reusable_pivot_srt_data`), and target language outputs
  (`_classify_target_language_state`) check for and refuse symbolic links or
  Windows junctions (`is_link`). They bind descriptors using `bind_input` so the
  validated bytes rather than pathnames are parsed, and
  `modules/subtitles/srt_io.py` opens files with `O_NOFOLLOW` /
  `_safe_srt_opener` to prevent victim subtitle leaks.

### Per-video work directory (defined in `modules/workdir.py`)

- **Role**: The single home for every temporary artifact of one input video:
  `<folder>/<base_name>.asg-temp/`. It holds `*_temp.wav`, the isolated
  `*_(Vocals)_*.wav` stem, the `<base>_asr16k.wav` transcode of the NVIDIA
  ASR path, `*.common_input.json`, `*.manifest.json`,
  `*.pivot_pivoted.json`, `.temp_output.*.json` worker outputs (staged as
  `.asg-tmp-<hex>.tmp` entries), `*.source_lang.txt`, and every `.asg-tmp-*`
  scratch entry. Only the per-language SRT files and the `_multilang`
  container are written beside the video. Nothing a model reads is read from
  here: see [Private audio stage](#private-audio-stage-defined-in-modulesmediaaudio_stagepy).
- **Lifecycle**: `ensure_work_dir` creates it (`0700`, refusing a planted
  symlink or junction at that name) on first use. `_finish_temp_hygiene` in
  `auto_subtitle.py` decides at the end of every video: a terminal state
  (muxed output written, output already present, or no speech) calls
  `purge_work_dir` and the legacy `cleanup_temp_files` sweep; any other exit
  (failure, exception, Ctrl+C, power loss) keeps the directory so the next run
  resumes. The translation worker likewise keeps its manifest, input, pivot and
  partial outputs when it fails and removes them only after success.
- **Bound to the input**: before any stage runs, `bind_work_dir_to_source`
  compares the `source.json` stamp (input size and mtime) with the current
  video. A missing or different stamp discards the whole directory, so a
  video replaced by another file of the same name (even one with the same
  duration) never resumes from the previous file's extracted audio, vocals
  or chunk stems. If the stale directory cannot be removed the video fails
  rather than reusing it. The same outcome (`BIND_CHANGED`) makes that run
  ignore the SRT files beside the video: transcription is not resumed from
  them, every target language is redone and the English pivot SRT is not
  reused. Deliverables are never deleted, only regenerated.
- **Resume checks**: a resumed vocal stem must be a regular file whose probed
  duration matches `*_temp.wav` (within 2 s), otherwise it is discarded; a
  resumed `*.pivot_pivoted.json` must be a list of cue objects with string
  text and the same cue timings as the current input, otherwise it is
  discarded and the pivot pass reruns.
- **Shallow purge**: files and links directly inside the work directory are
  unlinked (links are never followed), `.asg-tmp-*` scratch directories are
  emptied one level down, then `rmdir`. Unknown sub-directories are left in
  place and reported, and the purge never recurses.

### Symlink-safe sidecar writes (defined in `modules/safe_io.py`)

- **Role**: Every file the pipeline writes (source and translated SRTs,
  `*.common_input.json`, `*.manifest.json`, `*.pivot_pivoted.json`,
  `*.source_lang.txt`, `*_temp.wav`, and the final `_multilang` container) is
  produced through `atomic_text_writer` or, for FFmpeg, `tool_output`
  (wrapped by `ffmpeg_utils.ffmpeg_output`). Both accept `scratch_dir=` so
  the scratch entry is created inside the work directory even when the
  destination is beside the video. `atomic_binary_writer` and
  `copy_file_into` land a finished file produced in the private audio stage
  (another filesystem, so no rename) in the work directory the same way.
- **Threat model**: The input directory is untrusted. A planted symlink with a
  predictable sidecar name would otherwise be followed by `open(..., "w")` or
  FFmpeg `-y` and overwrite whatever it points at.
- **Mechanism**: Every write is a `ScratchReservation` — a private `0700`
  directory beside the destination, an exclusively created file inside it
  (`O_CREAT | O_EXCL | O_NOFOLLOW`, umask applied at creation), and the
  recorded device/inode identities of both. Text is written through the
  creation descriptor and never reopened by pathname. FFmpeg never gets a
  pathname under the input tree either: on POSIX it writes through
  `-f <muxer> /dev/fd/N` for the still-held exclusive descriptor, so a
  scratch entry swapped for a link mid-encode is never followed (the link is
  then refused at promotion); on Windows it writes into a private
  `tempfile.mkdtemp()` directory and the finished file is copied in through
  `copy_file_into`. Promotion re-verifies both identities and, on POSIX,
  renames through the held directory descriptor (`renameat`), so a renamed
  or replaced scratch directory cannot redirect it; a symlink destination or
  a replaced scratch entry raises `SymlinkRefusedError`. Discard is bound the
  same way and removes the directory with `rmdir` only — never recursively.
- **Naming**: Scratch entries use the opaque prefix
  `.asg-tmp-<stem[:24]>-<sha256[:8]>-`, so long basenames cannot hit
  `ENAMETOOLONG` and distinct owners cannot collide. They are removed by
  their reservation (also on `TimeoutExpired` and `KeyboardInterrupt`, via
  `finally`); any entry orphaned by a power loss is removed by
  `purge_work_dir` when the video finishes. The legacy `cleanup_temp_files`
  sweep of the video folder deliberately does not match these entries and
  never walks a directory found in the untrusted input folder.

### Descriptor-bound input reads (defined in `modules/media/input_binding.py`)

- **Threat model**: The input directory is untrusted for reads too. A
  planted `vacation.mp4 → ~/Videos/private.mp4` symlink would otherwise be
  collected, followed by FFmpeg `-i`, transcribed, and stream-copied next to
  the link as `vacation_multilang.mp4`. Collection
  (`modules/media/file_utils.py`) skips top-level links and junctions, never
  descends into linked directories, and keeps only regular files whose real
  path stays inside the selected folder — but that is a pathname check, and
  model loading leaves minutes in which the file or a parent directory can be
  swapped for a link before FFprobe/FFmpeg open it.
- **Mechanism**: `process_video` holds `bind_input(video_path)` for the whole
  pipeline. `get_input_files` registers the selected folder via
  `set_input_root` (pathname form to match collected paths; `realpath` taken
  at selection time to open, so a folder selected through a symlink works
  while a link planted at the root later is refused). On POSIX the root is
  opened with `O_DIRECTORY | O_NOFOLLOW`, each component below it and the file
  are opened relative to the previous descriptor with `O_NOFOLLOW`, and
  `fstat` must report a regular file; a swapped component raises
  `InputRefusedError`. `media_source(path)` then returns `/dev/fd/N` plus the
  fd to inherit, and `get_audio_duration`, `extract_clean_audio` and the
  final mux pass it through `pass_fds`, calling `rewind_inputs` right before
  each spawn because `/dev/fd` can share the file offset (macOS).
- **Mux subtitle inputs**: every SRT sidecar (source and translated) is
  refused when it is a link and re-validated with `validate_srt` right before
  the mux, then bound with `bind_input` like the video, validated again through
  the bound descriptor, and passed to FFmpeg as
  `-f srt -i /dev/fd/N` with `-map N:s`. A sidecar swapped for a media file
  therefore fails the SRT demuxer and contributes no video or audio streams.
- **Windows fallback**: no `O_NOFOLLOW` and no fd passing; a held handle pins
  the file but not the directory chain FFmpeg walks by pathname. Components
  are checked with `is_link`, the file is opened after an `lstat` check with
  `fstat` identity compared, and the bytes are copied from that handle into
  `tempfile.mkdtemp()` under the user's `%TEMP%`. FFmpeg reads the copy,
  removed on close.
- **Resume and summary**: binding happens before
  `workdir.bind_work_dir_to_source`; `source_stamp` reads through
  `stat_input` (fstat of the bound descriptor) and records device, inode,
  size and mtime. `_process_batch_video` holds a non-strict outer binding and
  passes `probe=False` to `build_file_summary` when it was refused, so a
  rejected pathname is never handed to FFprobe.

### Private audio stage (defined in `modules/media/audio_stage.py`)

- **Threat model**: the work directory lives in the untrusted input folder and
  stays listable to its owner, who can keep writing while a model loads
  (minutes). Audio-Separator writes `{base}_temp_(Vocals)_<model>.wav` by
  pathname, so a link planted at that predictable name in a listable scratch
  directory would be written through (arbitrary overwrite); and a
  `*_temp.wav`, vocal stem or `*_sepchunk_NNN.wav` swapped for a link after
  it was written would make Whisper, Canary/Parakeet or FFmpeg read another
  file and leak its speech into the subtitles.
- **Mechanism**: `transcribe_video_audio` opens an `AudioStage`, a
  `tempfile.mkdtemp()` directory (`0700`) under the user's temp location,
  outside the input tree, removed when transcription ends. Work-directory
  audio enters it with `import_file` *before any model loads*: the file is
  opened with `input_binding.open_bound_input` (no link followed below the
  selected input folder, regular file required) and its bytes copied from that
  descriptor. Audio-Separator reads the staged `*_temp.wav` and writes into a
  stage sub-directory; chunk inputs, raw and trimmed chunk stems and the
  joined vocal track are produced in the stage. The work directory only
  receives finished files through `safe_io.copy_file_into` so a later run can
  resume; a resumed file is staged the same way before use. Whisper, the
  language vote and the NVIDIA engines read the staged copy.
- **Transcode**: the `<base>_asr16k.wav` transcode stays in the work
  directory (it can be several GB) and is opened once through
  `open_bound_input`; `soundfile` reads that held descriptor for the whole
  decode.
- **Cost**: one extra copy of the transcription audio in `%TEMP%` / `$TMPDIR`
  per video (16 kHz mono float, about 230 MB per hour), plus the vocal stem.

### Chunked vocal separation (defined in `modules/pipeline/transcription.py`)

- **Why**: Audio-Separator calls `librosa.load` on the whole input at
  44.1 kHz stereo float32 and writes a stem of the same shape. A 4-hour file
  is a 5 GB array before the model starts, several times that at peak, and a
  5 GB stem past the RIFF limit. The model itself bounds VRAM by segmenting
  internally, so this is a host-RAM and file-format problem.
- **Dispatch**: `_separate` probes the extracted WAV; anything longer than
  `config.SEPARATION_CHUNK_MINUTES` takes `_run_chunked_separation`, else the
  single pass is unchanged. `0` disables chunking.
- **Windows**: `_chunk_windows` tiles the duration; a tail under 60 s folds
  into the previous window (4 h 00 m 05 s becomes eight windows, the last
  30 m 05 s).
- **Per chunk**: cut the window with 2 s of context on each side into the
  separator's directory in the private audio stage. `write_audio_window`
  never points FFmpeg `-y` at a pathname under the input tree: it writes
  through `ffmpeg_output` (held scratch descriptor or private temp file),
  then promotes (refusing a planted symlink). The separator
  runs on the promoted chunk, then the context is trimmed and downmixed to
  16 kHz mono float onto a staged `<base>_sepchunk_NNN.wav` the same way
  (callers pass the final path; they must not nest a second
  `ffmpeg_output`), which is copied into the work directory for resume.
  Peak RAM for a 30-minute chunk is around 3 GB.
- **Join**: the concat manifest lists every chunk stem as an absolute path,
  because FFmpeg resolves relative entries against the manifest's own
  directory rather than the working directory.
- **Resume**: `_is_finished_chunk` reuses a chunk stem that is a regular file
  of the expected duration (within 0.5 s) by staging it; a truncated one is
  redone. A power loss mid-separation costs at most one chunk.
- **Join**: `concat_audio_files` writes `stems.list` through
  `atomic_text_writer` and stream-copies the *staged* stems (never the
  work-directory copies written minutes earlier) into a staged
  `<base>_temp_(Vocals)_chunked.wav` (RF64 when large), which is then copied
  into the work directory. The chunk stems are then removed. The joined name
  matches the resume scan in `_get_separated_vocal_path`, which validates it
  against `*_temp.wav`.
- **Other stages**: extraction adds `-rf64 auto` so a >17 h source WAV stays
  valid; `faster-whisper` decodes to 16 kHz mono (0.9 GB for 4 h) and windows
  internally; the Canary/Parakeet path streams spans (see
  [ASR engine dispatch](#asr-engine-dispatch-defined-in-modulespipelinetranscriptionpy));
  translation holds only text; muxing is a stream copy.

### `SystemOptimizer` (defined in `modules/models.py`)

- **Role**: Auto-detects hardware and sets performance profiles (ULTRA, HIGH,
  etc.).

### `ModelManager` (defined in `modules/models.py`)

- **Role**: Lazy loader for heavy AI models, ensuring they reside in memory
  once. `get_asr(engine)` / `offload_asr()` hold one NVIDIA ASR model (Canary
  or Parakeet) at a time and warn when VRAM stays allocated after release.

### `modules/runtime/model_cache.py` (Model Download Integrity & Auto-Recovery)

- **Role**: Detects corrupt or incomplete model checkpoints across BS-Roformer,
  Faster-Whisper, Canary, Parakeet, NLLB, and TranslateGemma (including a
  corrupt safetensors header).
- **Auto-Recovery**: Automatically purges stale/corrupted disk caches and
  triggers a clean re-download transparently before inference.

### `run_batch_translation_worker` (defined in `modules/isolated_translator.py`)

- **Role**: Runs optional pivot translation and all target jobs in one worker
  lifecycle.
- **Benefit**: Prevents duplicate translator weight loading for non-English
  input.
- **Containment**: the manifest arrives on stdin; every `input`, `output` and
  `en_output` must name an entry *directly* inside the work directory
  (`ManifestPathError` otherwise). `_load_contained_manifest` then holds the
  directory those validated paths live in (`_job_directory`; the
  command-line value is only compared, never opened) with
  `modules/held_dir.py`'s `HeldDirectory` before the model loads. On POSIX
  every job read, existence check, write and unlink goes through that
  `O_NOFOLLOW` directory descriptor (`dir_fd`), entries are
  opened with `O_NOFOLLOW` and must be regular files, so neither a link
  planted at a job file nor a work directory replaced by a link is followed
  after validation. On Windows the directory identity and a link/junction
  check are re-verified before every operation, and a read compares the
  opened file's identity with its `lstat`.
- **Writes**: JSON is written through the descriptor of an exclusively
  created `.asg-tmp-<hex>.tmp` entry and renamed onto the destination only if
  that entry is still the one created; nothing is closed and reopened by
  name. The parent reads worker outputs and the manifest it pipes to the
  worker through `open_bound_input` (`_read_work_file`), refusing links.

### `utils.log` (shared utility)

- **Role**: Thread-safe logging to both console and `subtitle_gen.log`.
