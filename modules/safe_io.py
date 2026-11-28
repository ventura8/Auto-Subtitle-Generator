"""Symlink-safe file writes for sidecar and temp outputs.

The pipeline writes sidecars (SRT, JSON manifests, temp WAV, muxed video) next
to user-supplied videos. That directory is untrusted: a planted symlink with a
predictable sidecar name would otherwise be followed by ``open(..., "w")`` or
FFmpeg ``-y`` and overwrite whatever the link points at.

External writers never get a pathname under the input tree: ``tool_output``
hands FFmpeg ``/dev/fd/N`` for the held exclusive descriptor (POSIX) or a file
in a private ``tempfile.mkdtemp()`` directory whose result is copied in
(Windows). A scratch entry in the listable work directory that is swapped for
a link after its creation therefore cannot redirect the write.

Every write is reserved as a ``ScratchReservation``: a private ``0700``
directory (inside the per-video work directory when ``scratch_dir`` is given,
otherwise beside the destination), an exclusively created file inside it, and
the recorded identities (device, inode) of both. Text is written through the
creation descriptor and never reopened by pathname. Promotion and discard are
bound to the reservation: on POSIX the held directory descriptor is used
(``renameat``/``unlinkat``), so a renamed scratch directory cannot redirect the
move; elsewhere the identities are re-verified before any pathname operation.
Cleanup never recurses (``rmdir`` only), so a planted junction or directory
that happens to carry a scratch name is never walked.
"""

import contextlib
import hashlib
import os
import secrets
import shutil
import stat
import tempfile
from dataclasses import dataclass

SCRATCH_PREFIX = ".asg-tmp-"
_TAG_STEM_LENGTH = 24
_NAME_ATTEMPTS = 64
COPY_CHUNK_BYTES = 8 * 1024 * 1024
_CREATE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
_DIR_OPEN_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
DIR_FD_SUPPORTED = {os.open, os.stat, os.unlink, os.rename} <= os.supports_dir_fd
# A child can reopen an inherited descriptor as /dev/fd/N (Linux, macOS, BSD), never on Windows.
FD_OUTPUT_SUPPORTED = os.name == "posix" and DIR_FD_SUPPORTED and os.path.isdir("/dev/fd")
_PRIVATE_OUTPUT_PREFIX = "asg-out-"


class SymlinkRefusedError(OSError):
    """Raised when a pipeline output path is occupied by a symbolic link or was tampered with."""


@dataclass
class ScratchReservation:
    """A private scratch file plus the identities needed to promote or discard it safely."""

    path: str
    dir_path: str
    file_name: str
    dir_id: tuple
    file_id: tuple
    dir_fd: int | None = None
    fd: int | None = None

    def __fspath__(self):
        return self.path


def reject_symlink(path):
    """Raise SymlinkRefusedError if ``path`` is a symbolic link."""
    if os.path.islink(path):
        raise SymlinkRefusedError(f"Refusing to write through symlink: {path}")


def scratch_tag(name):
    """Return a bounded tag that identifies the owner of a scratch entry without collisions."""
    digest = hashlib.sha256(name.encode("utf-8", "surrogateescape")).hexdigest()[:8]
    return f"{name[:_TAG_STEM_LENGTH]}-{digest}"


@dataclass
class ToolOutput:
    """Where an external writer (FFmpeg) must write, and the descriptors it inherits.

    ``target`` is either ``/dev/fd/N`` for the still-held exclusive descriptor
    of a scratch entry (POSIX) or a file inside a private directory under the
    user's temp folder, outside the untrusted input tree. It is never a
    pathname inside the listable work directory, so a scratch entry swapped
    for a link cannot redirect the write.
    """

    target: str
    pass_fds: tuple
    reservation: ScratchReservation | None = None
    private_dir: str | None = None


def tool_output(final_path, scratch_dir=None, bind_descriptor=True):
    """Return a context manager yielding a ``ToolOutput`` for an external writer; it lands the result on ``final_path``.

    On POSIX with ``bind_descriptor`` the tool writes through ``/dev/fd/N`` of
    the exclusively created scratch file, which stays open for the whole run
    (the caller must name the output format, since ``/dev/fd/N`` carries no
    extension), and the file is promoted with a bound rename. Otherwise the
    tool writes into a private ``tempfile.mkdtemp()`` directory and the
    finished file is copied onto ``final_path`` through the creation
    descriptor of a reserved scratch entry. On any exception nothing is
    promoted and every scratch entry is removed.
    """
    reject_symlink(final_path)
    if bind_descriptor and FD_OUTPUT_SUPPORTED:
        return _descriptor_output(final_path, scratch_dir)
    return _private_output(final_path, scratch_dir)


@contextlib.contextmanager
def _descriptor_output(final_path, scratch_dir):
    """Hand the tool the held exclusive descriptor and promote the scratch file on success."""
    reservation = _reserve(final_path, scratch_dir)
    promoted = False
    try:
        yield ToolOutput(f"/dev/fd/{reservation.fd}", (reservation.fd,), reservation=reservation)
        promote_temp_path(reservation, final_path)
        promoted = True
    finally:
        if not promoted:
            discard_temp_path(reservation)


@contextlib.contextmanager
def _private_output(final_path, scratch_dir):
    """Let the tool write in a private temp directory, then copy the result in atomically."""
    private_dir = tempfile.mkdtemp(prefix=_PRIVATE_OUTPUT_PREFIX)
    target = os.path.join(private_dir, f"output{os.path.splitext(final_path)[1] or '.tmp'}")
    try:
        yield ToolOutput(target, (), private_dir=private_dir)
        copy_file_into(target, final_path, scratch_dir)
    finally:
        with contextlib.suppress(OSError):
            os.remove(target)
        with contextlib.suppress(OSError):
            os.rmdir(private_dir)


def promote_temp_path(reservation, final_path):
    """Atomically move the reserved file onto ``final_path``, refusing symlink or tampered targets."""
    reject_symlink(final_path)
    _verify_reservation(reservation)
    if reservation.dir_fd is not None:
        os.rename(reservation.file_name, final_path, src_dir_fd=reservation.dir_fd)
    else:
        os.replace(reservation.path, final_path)
    _release(reservation)


def discard_temp_path(reservation):
    """Best-effort removal of a reserved scratch file that will not be promoted.

    With a held directory descriptor the unlink is bound to the reserved
    directory even if its pathname was renamed or replaced; otherwise the
    identities are re-verified first so a replacement entry is never touched.
    """
    with contextlib.suppress(OSError):
        if reservation.dir_fd is not None:
            _verify_file(reservation, os.stat(reservation.file_name, dir_fd=reservation.dir_fd, follow_symlinks=False))
            os.unlink(reservation.file_name, dir_fd=reservation.dir_fd)
        else:
            _verify_reservation(reservation)
            os.remove(reservation.path)
    _release(reservation)


@contextlib.contextmanager
def atomic_text_writer(path, encoding="utf-8", scratch_dir=None):
    """Yield a text handle whose content lands on ``path`` only on success.

    Content goes through the creation descriptor of a reserved scratch file
    and is promoted with a bound rename after the identities are re-verified.
    On any exception the scratch file is discarded and the error re-raised.
    ``scratch_dir`` places the scratch entry in the per-video work directory
    instead of beside ``path``; both must be on the same filesystem.
    """
    with _atomic_writer(path, scratch_dir, "w", encoding) as file_handle:
        yield file_handle


@contextlib.contextmanager
def atomic_binary_writer(path, scratch_dir=None):
    """Binary counterpart of ``atomic_text_writer``."""
    with _atomic_writer(path, scratch_dir, "wb", None) as file_handle:
        yield file_handle


def copy_file_into(source_path, final_path, scratch_dir=None):
    """Copy a private file onto ``final_path`` atomically, never following a link at the destination.

    Used to keep a resumable copy in the work directory of a file produced in a
    private directory on another filesystem, where a rename is not possible.
    """
    with open(source_path, "rb") as source, atomic_binary_writer(final_path, scratch_dir) as target:
        shutil.copyfileobj(source, target, COPY_CHUNK_BYTES)


@contextlib.contextmanager
def _atomic_writer(path, scratch_dir, mode, encoding):
    """Write through the creation descriptor of a reserved scratch file and promote it on success."""
    reject_symlink(path)
    reservation = _reserve(path, scratch_dir)
    promoted = False
    try:
        with os.fdopen(reservation.fd, mode, encoding=encoding) as file_handle:
            reservation.fd = None
            yield file_handle
        promote_temp_path(reservation, path)
        promoted = True
    finally:
        if not promoted:
            discard_temp_path(reservation)


def _reserve(final_path, scratch_dir=None):
    """Create the private directory and exclusive file for ``final_path``; the fd stays open."""
    extension = os.path.splitext(final_path)[1] or ".tmp"
    dir_path = _create_private_dir(_scratch_parent(final_path, scratch_dir), _scratch_prefix(final_path))
    dir_fd = os.open(dir_path, _DIR_OPEN_FLAGS) if DIR_FD_SUPPORTED else None
    try:
        fd, file_name = _create_exclusive(dir_path, dir_fd, "output-", extension)
        dir_id = _identity(_stat_dir(dir_path, dir_fd))
        file_id = _identity(os.fstat(fd))
    except BaseException:
        _close_quietly(dir_fd)
        with contextlib.suppress(OSError):
            os.rmdir(dir_path)
        raise
    return ScratchReservation(os.path.join(dir_path, file_name), dir_path, file_name, dir_id, file_id, dir_fd, fd)


def _scratch_parent(final_path, scratch_dir):
    """Return the directory that hosts the scratch entry: ``scratch_dir`` or the destination's directory."""
    if scratch_dir:
        return scratch_dir
    return os.path.dirname(final_path) or "."


def _stat_dir(dir_path, dir_fd):
    """Stat the scratch directory through its held descriptor when one exists."""
    return os.fstat(dir_fd) if dir_fd is not None else os.lstat(dir_path)


def _scratch_prefix(final_path):
    """Build the opaque directory prefix for ``final_path``."""
    stem = os.path.splitext(os.path.basename(final_path))[0]
    return f"{SCRATCH_PREFIX}{scratch_tag(stem)}-"


def create_private_dir(directory, tag):
    """Create a private ``0700`` scratch directory tagged for ``tag`` under ``directory`` and return its path."""
    return _create_private_dir(directory, f"{SCRATCH_PREFIX}{scratch_tag(tag)}-")


def _create_private_dir(directory, prefix):
    """Create a ``0700`` directory with an unpredictable name under ``directory``."""
    for _ in range(_NAME_ATTEMPTS):
        dir_path = os.path.join(directory, f"{prefix}{secrets.token_hex(8)}")
        try:
            os.mkdir(dir_path, 0o700)
        except FileExistsError:
            continue
        return dir_path
    raise FileExistsError(f"Could not reserve a unique scratch directory in {directory}")


def _create_exclusive(dir_path, dir_fd, prefix, suffix):
    """Exclusively create a scratch file (umask applied at creation) and return ``(fd, name)``."""
    for _ in range(_NAME_ATTEMPTS):
        file_name = f"{prefix}{secrets.token_hex(8)}{suffix}"
        target = file_name if dir_fd is not None else os.path.join(dir_path, file_name)
        try:
            fd = os.open(target, _CREATE_FLAGS, 0o666, dir_fd=dir_fd)
        except FileExistsError:
            continue
        return fd, file_name
    raise FileExistsError(f"Could not reserve a unique scratch file in {dir_path}")


def _verify_reservation(reservation):
    """Raise SymlinkRefusedError unless the scratch directory and file are still the ones reserved."""
    dir_stat = os.lstat(reservation.dir_path)
    if not stat.S_ISDIR(dir_stat.st_mode) or _identity(dir_stat) != reservation.dir_id:
        raise SymlinkRefusedError(f"Scratch directory was replaced: {reservation.dir_path}")
    if reservation.dir_fd is not None:
        file_stat = os.stat(reservation.file_name, dir_fd=reservation.dir_fd, follow_symlinks=False)
    else:
        file_stat = os.lstat(reservation.path)
    _verify_file(reservation, file_stat)


def _verify_file(reservation, file_stat):
    """Raise SymlinkRefusedError unless ``file_stat`` describes the reserved regular file."""
    if not stat.S_ISREG(file_stat.st_mode) or _identity(file_stat) != reservation.file_id:
        raise SymlinkRefusedError(f"Scratch file was replaced: {reservation.path}")


def _release(reservation):
    """Close held descriptors and remove the (now empty) private directory without recursing."""
    _close_quietly(reservation.fd)
    _close_quietly(reservation.dir_fd)
    reservation.fd = reservation.dir_fd = None
    with contextlib.suppress(OSError):
        if _identity(os.lstat(reservation.dir_path)) == reservation.dir_id:
            os.rmdir(reservation.dir_path)


def _identity(stat_result):
    """Return the (device, inode) pair that identifies a filesystem object."""
    return (stat_result.st_dev, stat_result.st_ino)


def _close_quietly(fd):
    """Close a descriptor if one is held, ignoring errors."""
    if fd is not None:
        with contextlib.suppress(OSError):
            os.close(fd)
