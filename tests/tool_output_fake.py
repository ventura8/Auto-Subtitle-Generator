"""A stand-in for ``safe_io.tool_output`` that records how the block it guarded ended."""

import contextlib
from types import SimpleNamespace

_UNSET = object()


def run_tool(context, tool):
    """Run ``tool(output)`` inside a ``tool_output`` context as one call, so a test asserts on a single raise."""
    with context as output:
        tool(output)


class FakeToolOutput:
    """Yields a fixed ``target`` and records the exception (or ``None``) the block ended with."""

    def __init__(self, target="video_temp.scratch.wav", pass_fds=()):
        self.target = target
        self.pass_fds = pass_fds
        self.final_paths = []
        self.outcome = _UNSET

    @property
    def entered(self):
        """True once the block guarded by the fake has finished, with or without an error."""
        return self.outcome is not _UNSET

    @contextlib.contextmanager
    def __call__(self, final_path, scratch_dir=None, bind_descriptor=True):
        self.final_paths.append((final_path, scratch_dir, bind_descriptor))
        try:
            yield SimpleNamespace(target=self.target, pass_fds=self.pass_fds)
        except BaseException as exc:
            self.outcome = exc
            raise
        self.outcome = None


class FakeFfmpegOutput(FakeToolOutput):
    """Stand-in for ``ffmpeg_utils.ffmpeg_output``: yields ``(output args, fds, written file)``."""

    def __init__(self, target="vid.scratch.mp4", pass_fds=(), muxer="mp4"):
        super().__init__(target, pass_fds)
        self.muxer = muxer

    @contextlib.contextmanager
    def __call__(self, final_path, scratch_dir=None, bind_descriptor=True):
        with super().__call__(final_path, scratch_dir, bind_descriptor) as output:
            yield ["-f", self.muxer, output.target], output.pass_fds, output.target
