"""Tests for input path normalization."""

import unittest
from unittest.mock import patch

from modules.media import file_utils


def test_resolve_input_path_removes_matching_double_quotes():
    assert file_utils.resolve_input_path('  "video file.mp4"  ') == "video file.mp4"


def test_resolve_input_path_preserves_mismatched_quotes():
    assert file_utils.resolve_input_path("  \"video file.mp4'  ") == "\"video file.mp4'"


def test_resolve_input_path_removes_matching_single_quotes_from_prompt():
    with patch("builtins.input", return_value="  'video file.mp4'  "):
        assert file_utils.resolve_input_path(None) == "video file.mp4"


def test_input_resolving_to_another_drive_is_skipped_not_fatal(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"data")
    case = unittest.TestCase()
    with (
        patch("modules.media.input_binding.os.path.commonpath", side_effect=ValueError("Paths don't have the same drive")),
        patch.object(file_utils, "log") as log,
    ):
        case.assertFalse(file_utils._is_safe_input_file(str(clip), str(tmp_path)))
    case.assertIn("outside the selected folder", log.call_args.args[0])
