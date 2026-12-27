"""A cue whose text holds blank lines must not break the SRT file."""

import os
import tempfile
import unittest

from modules.models import Segment
from modules.subtitles import srt_io


class TestCueText(unittest.TestCase):
    def test_blank_lines_inside_a_cue_keep_the_file_valid(self):
        segments = [Segment(0.0, 1.0, "unu"), Segment(1.0, 2.0, "doi")]
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "movie.en.srt")
            srt_io.save_translated_srt(segments, ["Lead-in:\n\n \none", "two"], path)
            self.assertTrue(srt_io.validate_srt(path))
            texts = [segment.text for segment in srt_io.parse_srt(path)]
        self.assertEqual(texts, ["Lead-in:\none", "two"])


if __name__ == "__main__":
    unittest.main()
