import os
import tempfile
import unittest
from unittest.mock import patch

from modules import safe_io, utils
from modules.models import Segment
from modules.subtitles.srt_io import save_srt
from tests.tool_output_fake import run_tool


def _reserve_closed(final_path, scratch_dir=None):
    """Reserve a scratch entry and close its descriptor, as a pathname writer would see it."""
    reservation = safe_io._reserve(final_path, scratch_dir)
    os.close(reservation.fd)
    reservation.fd = None
    return reservation


def _fail_tool(_output):
    raise RuntimeError("ffmpeg failed")


class TestSafeIO(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = self.tmp.name
        self.victim = os.path.join(self.folder, "victim.txt")
        with open(self.victim, "w", encoding="utf-8") as fh:
            fh.write("keep me")

    def tearDown(self):
        self.tmp.cleanup()

    def _plant_symlink(self, name, target=None):
        link = os.path.join(self.folder, name)
        self._symlink_or_skip(target or self.victim, link)
        return link

    def _symlink_or_skip(self, target, link):
        """Create a symlink; skip the test only on Windows hosts that refuse symlink creation."""
        try:
            os.symlink(target, link)
        except OSError as exc:
            if os.name == "nt":
                self.skipTest(f"symlink creation unavailable on this Windows host: {exc}")
            raise

    def _assert_victim_untouched(self):
        with open(self.victim, "r", encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "keep me")

    def _folder_entries(self):
        return sorted(e for e in os.listdir(self.folder) if e != "victim.txt")

    # --- atomic_text_writer -------------------------------------------------

    def test_atomic_text_writer_writes_plain_file(self):
        path = os.path.join(self.folder, "movie.common_input.json")
        with safe_io.atomic_text_writer(path) as fh:
            fh.write("{}")
        with open(path, "r", encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "{}")
        self.assertEqual(self._folder_entries(), ["movie.common_input.json"])

    def test_atomic_text_writer_honours_umask_without_changing_it(self):
        path = os.path.join(self.folder, "movie.en.srt")
        with patch("modules.safe_io.os.umask") as mock_umask:
            with safe_io.atomic_text_writer(path) as fh:
                fh.write("x")
        mock_umask.assert_not_called()
        if os.name != "nt":
            expected = 0o666 & ~_current_umask()
            self.assertEqual(os.stat(path).st_mode & 0o777, expected)

    def test_atomic_text_writer_refuses_symlink_destination(self):
        link = self._plant_symlink("movie.common_input.json")

        def _write_through(path):
            with safe_io.atomic_text_writer(path) as fh:
                fh.write("pwned")

        with self.assertRaises(safe_io.SymlinkRefusedError):
            _write_through(link)
        self._assert_victim_untouched()
        self.assertTrue(os.path.islink(link))
        self.assertEqual(self._folder_entries(), ["movie.common_input.json"])

    def test_atomic_text_writer_discards_scratch_on_error(self):
        path = os.path.join(self.folder, "movie.manifest.json")

        def _fail_mid_write():
            with safe_io.atomic_text_writer(path) as fh:
                fh.write("partial")
                raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            _fail_mid_write()
        self.assertFalse(os.path.exists(path))
        self.assertEqual(self._folder_entries(), [])

    def test_atomic_text_writer_survives_scratch_dir_swap(self):
        # A live attacker renames the private scratch directory away and plants
        # a symlink (to a directory holding a symlink to the victim) in its
        # place while the writer holds the handle. Content must go through the
        # descriptor, and promotion must be refused.
        if os.name == "nt":
            self.skipTest("Windows prevents renaming a directory while a child file handle is held open")
        path = os.path.join(self.folder, "movie.en.srt")

        def _swap_scratch_mid_write():
            with safe_io.atomic_text_writer(path) as fh:
                fh.write("pwned")
                self._swap_scratch_dir_for_symlink()

        with self.assertRaises(safe_io.SymlinkRefusedError):
            _swap_scratch_mid_write()
        self._assert_victim_untouched()
        self.assertFalse(os.path.exists(path))

    def _swap_scratch_dir_for_symlink(self):
        scratch_dirs = [e for e in os.listdir(self.folder) if e.startswith(safe_io.SCRATCH_PREFIX)]
        self.assertEqual(len(scratch_dirs), 1)
        scratch_dir = os.path.join(self.folder, scratch_dirs[0])
        moved = scratch_dir + ".moved"
        os.rename(scratch_dir, moved)
        decoy_dir = os.path.join(self.folder, "decoy-dir")
        os.mkdir(decoy_dir)
        for name in os.listdir(moved):
            self._symlink_or_skip(self.victim, os.path.join(decoy_dir, name))
        self._plant_symlink(scratch_dirs[0], decoy_dir)
        self.addCleanup(self._remove_tree_no_follow, moved)
        self.addCleanup(self._remove_tree_no_follow, decoy_dir)

    @staticmethod
    def _remove_tree_no_follow(path):
        if os.path.islink(path) or not os.path.isdir(path):
            return
        for name in os.listdir(path):
            os.remove(os.path.join(path, name))
        os.rmdir(path)

    # --- save_srt ------------------------------------------------------------

    def test_save_srt_ignores_planted_tmp_symlink(self):
        # A predictable "<srt>.tmp" symlink must never be followed.
        self._plant_symlink("movie.en.srt.tmp")
        target = os.path.join(self.folder, "movie.en.srt")
        save_srt([Segment(0.0, 1.0, "hi")], target)
        self._assert_victim_untouched()
        with open(target, "r", encoding="utf-8") as fh:
            self.assertIn("hi", fh.read())

    # --- reserve / promote / discard ----------------------------------------

    def test_reserve_uses_private_scratch_dir(self):
        final = os.path.join(self.folder, "movie_temp.wav")
        reservation = _reserve_closed(final)
        self.assertEqual(os.fspath(reservation), reservation.path)
        self.assertEqual(os.path.dirname(reservation.dir_path), self.folder)
        self.assertTrue(os.path.basename(reservation.dir_path).startswith(f"{safe_io.SCRATCH_PREFIX}movie_temp-"))
        self.assertTrue(reservation.path.endswith(".wav"))
        self.assertIsNone(reservation.fd)
        if os.name != "nt":
            self.assertEqual(os.stat(reservation.dir_path).st_mode & 0o777, 0o700)
        safe_io.discard_temp_path(reservation)
        self.assertEqual(self._folder_entries(), [])

    def test_scratch_tag_is_bounded_and_collision_resistant(self):
        long_a = "x" * 240
        long_b = "x" * 239 + "y"
        self.assertNotEqual(safe_io.scratch_tag(long_a), safe_io.scratch_tag(long_b))
        self.assertLess(len(safe_io.scratch_tag(long_a)), 40)
        reservation = _reserve_closed(os.path.join(self.folder, f"{long_a}.wav"))
        self.assertTrue(os.path.exists(reservation.path))
        safe_io.discard_temp_path(reservation)
        self.assertEqual(self._folder_entries(), [])

    def test_promote_temp_path_refuses_symlink(self):
        link = self._plant_symlink("movie_temp.wav")
        reservation = _reserve_closed(link)
        with self.assertRaises(safe_io.SymlinkRefusedError):
            safe_io.promote_temp_path(reservation, link)
        self._assert_victim_untouched()
        self.assertTrue(os.path.islink(link))
        # A failed promotion leaves the reservation intact for the caller to discard.
        self.assertTrue(os.path.isfile(reservation.path))
        safe_io.discard_temp_path(reservation)
        self.assertEqual(self._folder_entries(), ["movie_temp.wav"])

    def test_promote_temp_path_refuses_replaced_scratch_dir(self):
        # Attacker renames the 0700 directory away and recreates a plain
        # directory + regular file with the same names (no symlink involved).
        final = os.path.join(self.folder, "movie_temp.wav")
        reservation = _reserve_closed(final)
        moved = reservation.dir_path + ".moved"
        os.rename(reservation.dir_path, moved)
        os.mkdir(reservation.dir_path)
        with open(reservation.path, "w", encoding="utf-8") as fh:
            fh.write("attacker content")
        self.addCleanup(self._remove_tree_no_follow, moved)
        self.addCleanup(self._remove_tree_no_follow, reservation.dir_path)
        with self.assertRaises(safe_io.SymlinkRefusedError):
            safe_io.promote_temp_path(reservation, final)
        self.assertFalse(os.path.exists(final))
        # The attacker's replacement directory must not be deleted by us.
        self.assertTrue(os.path.isdir(reservation.dir_path))
        self.assertTrue(os.path.isfile(reservation.path))

    def test_discard_temp_path_never_deletes_replaced_directory(self):
        final = os.path.join(self.folder, "movie_temp.wav")
        reservation = _reserve_closed(final)
        moved = reservation.dir_path + ".moved"
        os.rename(reservation.dir_path, moved)
        os.mkdir(reservation.dir_path)
        bystander = os.path.join(reservation.dir_path, "unrelated.txt")
        with open(bystander, "w", encoding="utf-8") as fh:
            fh.write("bystander")
        self.addCleanup(self._remove_tree_no_follow, moved)
        self.addCleanup(self._remove_tree_no_follow, reservation.dir_path)
        safe_io.discard_temp_path(reservation)
        self.assertTrue(os.path.isfile(bystander))
        # Our real scratch file (in the moved dir) is still removed when bound by dir_fd.
        if safe_io.DIR_FD_SUPPORTED:
            self.assertEqual(os.listdir(moved), [])

    def test_promote_temp_path_moves_and_cleans_scratch_dir(self):
        final = os.path.join(self.folder, "movie_multilang.mp4")
        reservation = _reserve_closed(final)
        with open(reservation.path, "wb") as fh:
            fh.write(b"video")
        safe_io.promote_temp_path(reservation, final)
        with open(final, "rb") as fh:
            self.assertEqual(fh.read(), b"video")
        self.assertEqual(self._folder_entries(), ["movie_multilang.mp4"])
        if os.name != "nt":
            self.assertEqual(os.stat(final).st_mode & 0o777, 0o666 & ~_current_umask())

    # --- pathname fallback (platforms without dir_fd support, e.g. Windows) ---

    def test_pathname_fallback_round_trip_and_tamper_detection(self):
        final = os.path.join(self.folder, "movie.en.srt")
        with patch("modules.safe_io.DIR_FD_SUPPORTED", False):
            with safe_io.atomic_text_writer(final) as fh:
                fh.write("ok")
            with open(final, "r", encoding="utf-8") as fh:
                self.assertEqual(fh.read(), "ok")

            reservation = _reserve_closed(os.path.join(self.folder, "movie_temp.wav"))
            self.assertIsNone(reservation.dir_fd)
            # Move the real file aside (keeping its inode allocated, so the
            # filesystem cannot recycle the number) and put a different regular
            # file at the reserved pathname.
            moved = reservation.path + ".moved"
            os.rename(reservation.path, moved)
            with open(reservation.path, "w", encoding="utf-8") as fh:
                fh.write("replacement")
            final_path = os.path.join(self.folder, "movie_temp.wav")
            with self.assertRaises(safe_io.SymlinkRefusedError):
                safe_io.promote_temp_path(reservation, final_path)
            safe_io.discard_temp_path(reservation)  # refuses to delete the replacement, leaves it
            self.assertTrue(os.path.isfile(reservation.path))
            os.remove(reservation.path)
            os.remove(moved)
            os.rmdir(reservation.dir_path)
        self.assertEqual(self._folder_entries(), ["movie.en.srt"])

    def test_reserve_cleans_up_when_file_creation_fails(self):
        with patch("modules.safe_io._create_exclusive", side_effect=OSError("disk full")):
            target = os.path.join(self.folder, "movie_temp.wav")
            with self.assertRaises(OSError):
                _reserve_closed(target)
        self.assertEqual(self._folder_entries(), [])

    def test_name_reservation_retries_then_gives_up(self):
        with patch("modules.safe_io.secrets.token_hex", return_value="fixed"):
            first = _reserve_closed(os.path.join(self.folder, "movie_temp.wav"))
            self.addCleanup(safe_io.discard_temp_path, first)
            target = os.path.join(self.folder, "movie_temp.wav")
            with self.assertRaises(FileExistsError):
                _reserve_closed(target)
            with patch("modules.safe_io._create_private_dir", return_value=first.dir_path):
                with self.assertRaises(FileExistsError):
                    _reserve_closed(target)

    # --- tool_output (external writers such as FFmpeg) ----------------------

    def _skip_without_fd_output(self):
        if not safe_io.FD_OUTPUT_SUPPORTED:
            self.skipTest("/dev/fd outputs are POSIX-only")

    def test_tool_output_writes_through_held_descriptor(self):
        self._skip_without_fd_output()
        final = os.path.join(self.folder, "movie_temp.wav")
        with safe_io.tool_output(final, scratch_dir=self.folder) as output:
            self.assertEqual(output.target, f"/dev/fd/{output.reservation.fd}")
            self.assertEqual(output.pass_fds, (output.reservation.fd,))
            with open(output.target, "wb") as fh:
                fh.write(b"RIFF")
        with open(final, "rb") as fh:
            self.assertEqual(fh.read(), b"RIFF")
        self.assertEqual(self._folder_entries(), ["movie_temp.wav"])

    def test_tool_output_swapped_scratch_entry_never_redirects_the_write(self):
        # Regression for the FFmpeg -y TOCTOU: the scratch entry is replaced by a
        # symlink to a victim file while the tool runs. The tool writes through the
        # held descriptor, so the victim is never opened, and promotion refuses.
        self._skip_without_fd_output()
        final = os.path.join(self.folder, "movie_temp.wav")

        def swap_then_write(output):
            os.remove(output.reservation.path)
            self._symlink_or_skip(self.victim, output.reservation.path)
            with open(output.target, "wb") as fh:
                fh.write(b"overwritten")

        context = safe_io.tool_output(final, scratch_dir=self.folder)
        with self.assertRaises(safe_io.SymlinkRefusedError):
            run_tool(context, swap_then_write)
        self._assert_victim_untouched()
        self.assertFalse(os.path.lexists(final))

    def test_tool_output_discards_scratch_when_the_tool_fails(self):
        self._skip_without_fd_output()
        context = safe_io.tool_output(os.path.join(self.folder, "movie_multilang.mp4"), scratch_dir=self.folder)
        with self.assertRaises(RuntimeError):
            run_tool(context, _fail_tool)
        self.assertEqual(self._folder_entries(), [])

    def test_tool_output_private_dir_is_outside_the_input_tree(self):
        final = os.path.join(self.folder, "movie_multilang.mp4")
        with safe_io.tool_output(final, scratch_dir=self.folder, bind_descriptor=False) as output:
            self.assertEqual(output.pass_fds, ())
            self.assertFalse(os.path.abspath(output.target).startswith(os.path.abspath(self.folder) + os.sep))
            self.assertTrue(output.target.endswith(".mp4"))
            private_dir = output.private_dir
            with open(output.target, "wb") as fh:
                fh.write(b"video")
        with open(final, "rb") as fh:
            self.assertEqual(fh.read(), b"video")
        self.assertFalse(os.path.exists(private_dir))
        self.assertEqual(self._folder_entries(), ["movie_multilang.mp4"])

    def test_tool_output_private_dir_is_removed_when_the_tool_fails(self):
        private_dirs = []

        def write_then_fail(output):
            private_dirs.append(output.private_dir)
            with open(output.target, "wb") as fh:
                fh.write(b"partial")
            _fail_tool(output)

        with patch("modules.safe_io.FD_OUTPUT_SUPPORTED", False):
            context = safe_io.tool_output(os.path.join(self.folder, "movie_multilang.mp4"), scratch_dir=self.folder)
        with self.assertRaises(RuntimeError):
            run_tool(context, write_then_fail)
        self.assertEqual(len(private_dirs), 1)
        self.assertFalse(os.path.exists(private_dirs[0]))
        self.assertEqual(self._folder_entries(), [])

    def test_tool_output_refuses_symlinked_destination_up_front(self):
        link = self._plant_symlink("movie_temp.wav")
        # Refused when the output is requested, before any tool could be started.
        with self.assertRaises(safe_io.SymlinkRefusedError):
            safe_io.tool_output(link, scratch_dir=self.folder)
        self._assert_victim_untouched()

    # --- cleanup_temp_files --------------------------------------------------

    def test_cleanup_temp_files_never_touches_scratch_dirs(self):
        # A planted directory (or junction) carrying a scratch-looking name must
        # never be walked or removed by the per-video cleanup scan.
        planted = os.path.join(self.folder, f"{safe_io.SCRATCH_PREFIX}{safe_io.scratch_tag('movie_temp')}-deadbeef")
        os.mkdir(planted)
        with open(os.path.join(planted, "precious.txt"), "w", encoding="utf-8") as fh:
            fh.write("precious")
        with open(os.path.join(self.folder, "movie_temp.wav"), "w", encoding="utf-8") as fh:
            fh.write("")
        utils.cleanup_temp_files(self.folder, "movie", "movie.mp4")
        self.assertTrue(os.path.isfile(os.path.join(planted, "precious.txt")))
        self.assertFalse(os.path.exists(os.path.join(self.folder, "movie_temp.wav")))

    # --- atomic_binary_writer / copy_file_into ------------------------------

    def test_atomic_binary_writer_writes_bytes(self):
        path = os.path.join(self.folder, "movie_temp.wav")
        with safe_io.atomic_binary_writer(path) as fh:
            fh.write(b"RIFF\x00")
        with open(path, "rb") as fh:
            self.assertEqual(fh.read(), b"RIFF\x00")
        self.assertEqual(self._folder_entries(), ["movie_temp.wav"])

    def test_copy_file_into_lands_a_private_file_in_the_scratch_dir_owner(self):
        with tempfile.TemporaryDirectory() as private:
            source = os.path.join(private, "movie_temp_(Vocals)_m.wav")
            with open(source, "wb") as fh:
                fh.write(b"\x01" * 1000)
            work_dir = os.path.join(self.folder, "movie.asg-temp")
            os.mkdir(work_dir)
            target = os.path.join(work_dir, "movie_temp_(Vocals)_m.wav")
            safe_io.copy_file_into(source, target, scratch_dir=work_dir)
            with open(target, "rb") as fh:
                self.assertEqual(fh.read(), b"\x01" * 1000)
            self.assertEqual(os.listdir(work_dir), ["movie_temp_(Vocals)_m.wav"])

    def test_copy_file_into_refuses_symlink_destination(self):
        link = self._plant_symlink("movie_temp_(Vocals)_m.wav")
        with tempfile.TemporaryDirectory() as private:
            source = os.path.join(private, "stem.wav")
            with open(source, "wb") as fh:
                fh.write(b"WAVE")
            with self.assertRaises(safe_io.SymlinkRefusedError):
                safe_io.copy_file_into(source, link)
        self._assert_victim_untouched()
        self.assertEqual(self._folder_entries(), ["movie_temp_(Vocals)_m.wav"])

    def test_copy_file_into_discards_scratch_when_source_is_missing(self):
        target = os.path.join(self.folder, "movie_sepchunk_000.wav")
        missing = os.path.join(self.folder, "missing.wav")
        with self.assertRaises(FileNotFoundError):
            safe_io.copy_file_into(missing, target)
        self.assertEqual(self._folder_entries(), [])


def _current_umask():
    value = os.umask(0)
    os.umask(value)
    return value


if __name__ == "__main__":
    unittest.main()
