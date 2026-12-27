import copy
import importlib
import os
import unittest
from unittest.mock import MagicMock, mock_open, patch

config = importlib.import_module("modules.configuration.config")


class TestCoverageConfig(unittest.TestCase):
    def setUp(self):
        self.addCleanup(importlib.reload, config)

        original_target_languages = copy.deepcopy(config.TARGET_LANGUAGES)
        original_translator_engine = config.TRANSLATOR_ENGINE
        original_initial_prompt = config.INITIAL_PROMPT
        original_whisper_model_size = config.WHISPER_MODEL_SIZE
        original_forced_language = config.FORCED_LANGUAGE
        original_nllb_model_id = config.NLLB_MODEL_ID
        original_translategemma_model_id = config.TRANSLATEGEMMA_MODEL_ID
        original_audio_separator_model_id = config.AUDIO_SEPARATOR_MODEL_ID
        original_nllb_num_beams = config.NLLB_NUM_BEAMS
        original_nllb_length_penalty = config.NLLB_LENGTH_PENALTY
        original_nllb_repetition_penalty = config.NLLB_REPETITION_PENALTY
        original_nllb_no_repeat_ngram_size = config.NLLB_NO_REPEAT_NGRAM_SIZE
        original_vad_min_silence_ms = config.VAD_MIN_SILENCE_MS

        self.addCleanup(setattr, config, "TARGET_LANGUAGES", original_target_languages)
        self.addCleanup(setattr, config, "TRANSLATOR_ENGINE", original_translator_engine)
        self.addCleanup(setattr, config, "INITIAL_PROMPT", original_initial_prompt)
        self.addCleanup(setattr, config, "WHISPER_MODEL_SIZE", original_whisper_model_size)
        self.addCleanup(setattr, config, "FORCED_LANGUAGE", original_forced_language)
        self.addCleanup(setattr, config, "NLLB_MODEL_ID", original_nllb_model_id)
        self.addCleanup(setattr, config, "TRANSLATEGEMMA_MODEL_ID", original_translategemma_model_id)
        self.addCleanup(setattr, config, "AUDIO_SEPARATOR_MODEL_ID", original_audio_separator_model_id)
        self.addCleanup(setattr, config, "NLLB_NUM_BEAMS", original_nllb_num_beams)
        self.addCleanup(setattr, config, "NLLB_LENGTH_PENALTY", original_nllb_length_penalty)
        self.addCleanup(setattr, config, "NLLB_REPETITION_PENALTY", original_nllb_repetition_penalty)
        self.addCleanup(setattr, config, "NLLB_NO_REPEAT_NGRAM_SIZE", original_nllb_no_repeat_ngram_size)
        self.addCleanup(setattr, config, "VAD_MIN_SILENCE_MS", original_vad_min_silence_ms)

        config.TARGET_LANGUAGES = {}
        config.TRANSLATOR_ENGINE = "nllb"
        config.INITIAL_PROMPT = "Transcribe the following audio file."

    def test_load_whisper_config_extra(self):
        w_conf = {"model_size": "base", "language": False, "use_vocal_separation": False, "use_prompt": False}
        config._load_whisper_config(w_conf, MagicMock())
        self.assertEqual(config.WHISPER_MODEL_SIZE, "base")
        self.assertIsNone(config.FORCED_LANGUAGE)
        self.assertFalse(config.USE_VOCAL_SEPARATION)
        self.assertIsNone(config.INITIAL_PROMPT)

    def test_load_whisper_config_custom_prompt_empty(self):
        w_conf = {"use_prompt": True, "custom_prompt": ""}
        config._load_whisper_config(w_conf, MagicMock())
        self.assertEqual(config.INITIAL_PROMPT, "Transcribe the following audio file.")

    def test_load_hallucination_config(self):
        h_conf = {"silence_threshold": 0.5, "repetition_threshold": 10, "known_phrases": ["test phrase"]}
        config._load_hallucination_config(h_conf, MagicMock())
        self.assertEqual(config.HALLUCINATION_SILENCE_THRESHOLD, 0.5)
        self.assertEqual(config.HALLUCINATION_REPETITION_THRESHOLD, 10)
        self.assertEqual(config.HALLUCINATION_PHRASES, ["test phrase"])

    def test_load_performance_overrides_empty(self):
        opt = MagicMock()
        opt.config = {"existing": 1}
        original_config = copy.deepcopy(opt.config)
        config._load_performance_overrides({}, opt, MagicMock())
        self.assertEqual(opt.config, original_config)

    def test_load_performance_overrides_full(self):
        p_conf = {"whisper_beam": 1, "nllb_batch": 2, "whisper_workers": 3, "ffmpeg_threads": 4}
        opt = MagicMock()
        opt.config = {}
        config._load_performance_overrides(p_conf, opt, MagicMock())
        self.assertEqual(opt.config["whisper_beam"], 1)
        self.assertEqual(opt.config["nllb_batch"], 2)
        self.assertEqual(opt.config["whisper_workers"], 3)
        self.assertEqual(opt.config["ffmpeg_threads"], 4)

    def test_load_nllb_config(self):
        n_conf = {"num_beams": 1, "length_penalty": 1.2, "repetition_penalty": 1.3, "no_repeat_ngram_size": 2}
        config._load_nllb_config(n_conf, MagicMock())
        self.assertEqual(config.NLLB_NUM_BEAMS, 1)
        self.assertEqual(config.NLLB_LENGTH_PENALTY, 1.2)
        self.assertEqual(config.NLLB_REPETITION_PENALTY, 1.3)
        self.assertEqual(config.NLLB_NO_REPEAT_NGRAM_SIZE, 2)

    def test_load_type_and_model_config(self):
        conf = {"file_types": {"extensions": [".mp4"]}, "models": {"nllb": "nllb-model", "audio_separator": "sep-model"}}
        config._load_type_and_model_config(conf, MagicMock())
        self.assertIn(".mp4", config.VIDEO_EXTENSIONS)
        self.assertEqual(config.NLLB_MODEL_ID, "nllb-model")
        self.assertEqual(config.AUDIO_SEPARATOR_MODEL_ID, "sep-model")

    def test_get_yaml_module_import_error(self):
        with patch("importlib.import_module", side_effect=ImportError("missing yaml")):
            self.assertIsNone(config._get_yaml_module())

    def test_load_optional_mapping_section_invalid_raises(self):
        section, logger = MagicMock(), MagicMock()
        with self.assertRaises(ValueError):
            config._load_optional_mapping_section(["bad"], section, logger, "whisper")

    def test_load_translation_engine_ignores_missing_engine(self):
        logger = MagicMock()
        original_engine = config.TRANSLATOR_ENGINE
        config._load_translation_engine({}, logger)
        self.assertEqual(config.TRANSLATOR_ENGINE, original_engine)

    def test_empty_target_languages_mapping_means_transcription_only(self):
        with patch.dict(config.TARGET_LANGUAGES, {"es": {"code": "spa_Latn"}}, clear=True):
            config._load_target_languages({}, MagicMock())
            self.assertEqual(config.TARGET_LANGUAGES, {})

    def test_load_target_languages_none_clears_existing_languages(self):
        logger = MagicMock()
        with patch.object(config, "TARGET_LANGUAGES", {"de": {"code": "deu_Latn", "label": "German"}}):
            config._load_target_languages(None, logger)
            self.assertEqual(config.TARGET_LANGUAGES, {})
        logger.assert_not_called()

    def test_normalize_target_languages_missing_code_skips_entry(self):
        logger = MagicMock()
        normalized = config._normalize_target_languages({"en": {"label": "English"}}, logger)
        self.assertEqual(normalized, {})
        logger.assert_called()

    def test_apply_performance_tuning_invalid_raises(self):
        optimizer, logger = MagicMock(), MagicMock()
        with self.assertRaises(ValueError):
            config._apply_performance_tuning(["bad"], optimizer, logger)

    def test_load_config_not_found(self):
        optimizer = MagicMock()
        with patch("os.path.exists", return_value=False):
            res = config.load_config(optimizer, MagicMock())
            self.assertTrue(res)
            self.assertIn("en", config.TARGET_LANGUAGES)
        optimizer.reset.assert_called_once()

    def test_load_config_rejects_non_mapping_target_languages(self):
        optimizer = MagicMock()
        fake_yaml = MagicMock()
        fake_yaml.YAMLError = ValueError
        fake_yaml.safe_load.return_value = {"target_languages": ["en"]}
        logger = MagicMock()

        with (
            patch("os.path.exists", return_value=True),
            patch("builtins.open", mock_open(read_data="target_languages: []")),
            patch("modules.configuration.config._get_yaml_module", return_value=fake_yaml),
        ):
            self.assertFalse(config.load_config(optimizer, logger))

        logger.assert_called_with(unittest.mock.ANY, "ERROR")

    def test_load_config_exception(self):
        with patch("os.path.exists", return_value=True), patch("builtins.open", side_effect=OSError("Error")):
            res = config.load_config(MagicMock(), MagicMock())
            self.assertFalse(res)

    def test_nllb_to_iso(self):
        with patch.object(config, "TARGET_LANGUAGES", {"custom": {"code": "custom_code"}}):
            self.assertEqual(config.nllb_to_iso("custom_code"), "custom")
        self.assertEqual(config.nllb_to_iso("ron_Latn"), "ro")
        self.assertEqual(config.nllb_to_iso("eng_Latn"), "en")
        self.assertEqual(config.nllb_to_iso("spa_Latn"), "es")
        self.assertEqual(config.nllb_to_iso("lvs_Latn"), "lv")
        self.assertEqual(config.nllb_to_iso("nonexistent_Latn"), "no")
        self.assertEqual(config.nllb_to_iso("en"), "en")
        self.assertEqual(config.nllb_to_iso(None), "en")

    def test_load_base_config_translation_engine(self):
        conf = {"translation": {"engine": "Nllb"}}
        config._load_base_config_snippet(conf, MagicMock())
        self.assertEqual(config.TRANSLATOR_ENGINE, "nllb")

    def test_normalize_target_languages_boolean_key(self):
        logger = MagicMock()
        raw = {False: {"code": "nob_Latn", "label": "Norwegian"}}

        normalized = config._normalize_target_languages(raw, logger)

        self.assertIn("no", normalized)
        self.assertEqual(normalized["no"]["code"], "nob_Latn")

    def test_load_base_config_normalizes_boolean_target_key(self):
        logger = MagicMock()
        conf = {"target_languages": {False: {"code": "nob_Latn", "label": "Norwegian"}}}

        config._load_base_config_snippet(conf, logger)

        self.assertIn("no", config.TARGET_LANGUAGES)

    def test_handle_hf_token_prompt_full_flow(self):
        logger = MagicMock()
        conf = {
            "translation": {"engine": "translategemma"},
            "models": {"translategemma": "google/translategemma-12b-it"},
        }
        mocked_open = mock_open(read_data='translation:\n  engine: "translategemma"\n')
        with (
            patch("os.path.exists", return_value=True),
            patch("builtins.open", mocked_open),
            patch("sys.stdin.isatty", return_value=True),
            patch.dict("os.environ", {}, clear=False),
            patch("builtins.input", return_value="hf_test_token"),
            patch("modules.configuration.config._has_hf_login", return_value=False),
            patch("webbrowser.open") as mock_browser,
            patch("builtins.print"),
            patch(
                "modules.configuration.config._get_yaml_module",
                return_value=MagicMock(safe_load=MagicMock(return_value=conf), YAMLError=ValueError),
            ),
        ):
            os.environ.pop("HF_TOKEN", None)
            self.assertTrue(config.load_config(MagicMock(), logger))
            self.assertEqual(os.environ.get("HF_TOKEN"), "hf_test_token")
            self.assertEqual(mock_browser.call_count, 2)

    def test_stored_hf_login_counts_without_the_environment_variable(self):
        hub = MagicMock()
        with patch.dict("os.environ", {}, clear=False), patch("importlib.import_module", return_value=hub):
            os.environ.pop("HF_TOKEN", None)
            hub.get_token.return_value = "stored"
            self.assertTrue(config._has_hf_login())
            hub.get_token.return_value = None
            self.assertFalse(config._has_hf_login())
            hub.get_token.side_effect = OSError("unreadable")
            self.assertFalse(config._has_hf_login())

    def test_hf_token_prompt_treats_closed_stdin_as_no_token(self):
        # Windows reports NUL as a terminal, so an unattended run reaches the prompt with nothing to read.
        with patch("builtins.input", side_effect=EOFError):
            self.assertEqual(config._read_hf_token(), "")

    def test_handle_hf_token_prompt_empty_input_skips_env(self):
        logger = MagicMock()
        optimizer = MagicMock()
        optimizer.config = {}
        conf = {
            "debug_logging": False,
            "translation": {"engine": "translategemma"},
            "target_languages": {"en": {"code": "eng_Latn", "label": "English"}},
        }
        with (
            patch("sys.stdin.isatty", return_value=True),
            patch.dict("os.environ", {}, clear=False),
            patch("builtins.input", return_value="   "),
            patch("webbrowser.open"),
            patch("builtins.print"),
            patch("builtins.open", mock_open()) as mock_file,
            patch(
                "modules.configuration.config._get_yaml_module",
                return_value=MagicMock(safe_load=MagicMock(return_value=conf), YAMLError=ValueError),
            ),
        ):
            os.environ.pop("HF_TOKEN", None)
            config._handle_hf_token_prompt()
            self.assertNotIn("HF_TOKEN", os.environ)
            self.assertTrue(config.load_config(optimizer, logger))
            mock_file().write.assert_not_called()
            self.assertEqual(config.TRANSLATOR_ENGINE, "translategemma")

    def test_load_config_nllb_vad_and_performance(self):
        logger = MagicMock()
        optimizer = MagicMock()
        optimizer.config = {}
        conf = {
            "debug_logging": True,
            "translation": {"engine": "nllb"},
            "target_languages": {"it": {"code": "ita_Latn", "label": "Italian"}},
            "whisper": {
                "model_size": "small",
                "language": "it",
                "use_vocal_separation": True,
                "use_prompt": True,
                "custom_prompt": "custom",
                "custom_prompt_priority": True,
            },
            "hallucinations": {
                "silence_threshold": 0.3,
                "repetition_threshold": 9,
                "known_phrases": ["x"],
            },
            "models": {
                "nllb": "nllb-model",
                "audio_separator": "sep-model",
                "translategemma": "gemma-model",
            },
            "nllb": {
                "num_beams": 6,
                "length_penalty": 1.5,
                "repetition_penalty": 1.1,
                "no_repeat_ngram_size": 3,
            },
            "vad": {"min_silence_duration_ms": 750},
            "performance": {
                "whisper_beam": 2,
                "nllb_batch": 4,
                "whisper_workers": 5,
                "ffmpeg_threads": 6,
            },
        }
        with (
            patch("os.path.exists", return_value=True),
            patch("builtins.open", mock_open(read_data="irrelevant")),
            patch("warnings.filterwarnings"),
            patch(
                "modules.configuration.config._get_yaml_module",
                return_value=MagicMock(safe_load=MagicMock(return_value=conf), YAMLError=ValueError),
            ),
        ):
            self.assertTrue(config.load_config(optimizer, logger))

        self.assertTrue(config.DEBUG_LOGGING)
        self.assertEqual(config.TRANSLATOR_ENGINE, "nllb")
        self.assertEqual(config.WHISPER_MODEL_SIZE, "small")
        self.assertEqual(config.FORCED_LANGUAGE, "it")
        self.assertEqual(config.INITIAL_PROMPT, "custom")
        self.assertEqual(config.NLLB_MODEL_ID, "nllb-model")
        self.assertEqual(config.AUDIO_SEPARATOR_MODEL_ID, "sep-model")
        self.assertEqual(config.TRANSLATEGEMMA_MODEL_ID, "gemma-model")
        self.assertEqual(config.NLLB_NUM_BEAMS, 6)
        self.assertEqual(config.NLLB_NO_REPEAT_NGRAM_SIZE, 3)
        self.assertEqual(config.VAD_MIN_SILENCE_MS, 750)
        self.assertEqual(optimizer.config["ffmpeg_threads"], 6)


if __name__ == "__main__":
    unittest.main()


class TestSeparationChunkingConfig(unittest.TestCase):
    def setUp(self):
        original = config.SEPARATION_CHUNK_MINUTES
        self.addCleanup(setattr, config, "SEPARATION_CHUNK_MINUTES", original)

    def test_default_is_thirty_minutes(self):
        config._reset_config_defaults()
        self.assertEqual(config.SEPARATION_CHUNK_MINUTES, 30)

    def test_value_is_loaded_in_minutes(self):
        logger = MagicMock()
        config._load_whisper_config({"separation_chunk_minutes": 45}, logger)
        self.assertEqual(config.SEPARATION_CHUNK_MINUTES, 45)
        logger.assert_any_call("[Config] Separation Chunking: 45 min")

    def test_zero_disables_and_says_so(self):
        logger = MagicMock()
        config._load_whisper_config({"separation_chunk_minutes": 0}, logger)
        self.assertEqual(config.SEPARATION_CHUNK_MINUTES, 0)
        logger.assert_any_call("[Config] Separation Chunking: DISABLED")

    def test_negative_clamps_to_zero(self):
        config._load_whisper_config({"separation_chunk_minutes": -5}, MagicMock())
        self.assertEqual(config.SEPARATION_CHUNK_MINUTES, 0)

    def test_invalid_value_keeps_default_and_warns(self):
        config._reset_config_defaults()
        logger = MagicMock()
        config._load_whisper_config({"separation_chunk_minutes": "lots"}, logger)
        self.assertEqual(config.SEPARATION_CHUNK_MINUTES, 30)
        logger.assert_any_call("[Config] Invalid separation_chunk_minutes; keeping default.", "WARNING")

    def test_missing_key_leaves_value_untouched(self):
        with patch.object(config, "SEPARATION_CHUNK_MINUTES", 12):
            config._load_whisper_config({}, MagicMock())
            self.assertEqual(config.SEPARATION_CHUNK_MINUTES, 12)
