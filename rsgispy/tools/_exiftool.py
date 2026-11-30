"""
Internal minimal interface to the `ExifTool <https://exiftool.org>`_
command-line program, replacing the ``pyexiftool`` package.

:class:`ExifToolHelper` runs one ``exiftool -stay_open`` process for the life
of a ``with`` block, so reading or writing many files does not start a new
Perl process for each one. The methods mirror the parts of the
``pyexiftool`` API that rsgispy used (``get_metadata`` and ``set_tags``).

ExifTool itself is a separate program and is not installed by pip; it must be
on ``PATH`` (or passed as ``executable``, or set with the ``RSGISPY_EXIFTOOL``
environment variable).
"""

import json
import os
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Union

import rsgispy

__all__ = ["ExifToolHelper", "find_exiftool"]

EXIFTOOL_ENV_VAR = "RSGISPY_EXIFTOOL"

# Group-prefixed tag names (``"EXIF:Model"``) and numeric values (``-n``), as
# the pyexiftool ``ExifToolHelper`` defaults.
_COMMON_ARGS = ["-G", "-n", "-charset", "filename=utf8"]


def find_exiftool(executable: Optional[str] = None) -> Optional[str]:
    """
    Find the ExifTool executable.

    :param executable: Optional executable name or path. If ``None``, the
                       ``RSGISPY_EXIFTOOL`` environment variable is used, then
                       ``exiftool`` on ``PATH``.
    :return: The full path to the executable, or ``None`` if not found.
    """
    if executable is None:
        executable = os.environ.get(EXIFTOOL_ENV_VAR) or "exiftool"
    return shutil.which(executable)


def _as_file_list(files: Union[str, os.PathLike, Sequence[Any]]) -> List[str]:
    """Return ``files`` as a list of path strings."""
    if isinstance(files, (str, os.PathLike)):
        return [os.fspath(files)]
    return [os.fspath(f) for f in files]


def _format_tag_value(value: Any) -> str:
    """Format a tag value as text for an ExifTool ``-TAG=VALUE`` argument."""
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


class ExifToolHelper:
    """
    Read and write image metadata with a persistent ExifTool process.

    Use as a context manager:

    .. code:: python

        from rsgispy.tools._exiftool import ExifToolHelper

        with ExifToolHelper() as et:
            meta = et.get_metadata("photo.jpg")[0]
            et.set_tags("photo.jpg", {"XMP:RelativeAltitude": 80.0},
                        params=["-overwrite_original"])

    :param executable: Optional ExifTool executable name or path (see
                       :func:`find_exiftool`).
    """

    def __init__(self, executable: Optional[str] = None):
        self._executable = executable
        self._proc: Optional[subprocess.Popen] = None
        self._stderr_fp: Optional[Any] = None
        self._seq = 0

    # ------------------------------------------------------------------
    # Process management
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Start the ExifTool process (called by ``__enter__``)."""
        if self._proc is not None:
            return
        exe = find_exiftool(self._executable)
        if exe is None:
            raise rsgispy.RSGISPyException(
                "The ExifTool program was not found. Install it from "
                "https://exiftool.org (or with your package manager, e.g. "
                "'conda install -c conda-forge exiftool', 'brew install "
                "exiftool' or 'apt install libimage-exiftool-perl') and make "
                f"sure it is on PATH, or set the {EXIFTOOL_ENV_VAR} "
                "environment variable to its path."
            )
        # stderr goes to a temporary file, which is read after each command;
        # a pipe could fill up and block ExifTool while stdout is being read.
        # pylint: disable=consider-using-with
        self._stderr_fp = tempfile.TemporaryFile()
        self._proc = subprocess.Popen(
            [exe, "-stay_open", "True", "-@", "-", "-common_args", *_COMMON_ARGS],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_fp,
        )

    def close(self) -> None:
        """Stop the ExifTool process."""
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(b"-stay_open\nFalse\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                proc.kill()
                proc.wait()
            finally:
                if proc.stdout is not None:
                    proc.stdout.close()
        if self._stderr_fp is not None:
            self._stderr_fp.close()
            self._stderr_fp = None

    def __enter__(self) -> "ExifToolHelper":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.close()
        return False

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------
    def execute(self, *args: str) -> str:
        """
        Run one ExifTool command and return its standard output.

        :param args: Command-line arguments (one per element; no quoting).
        :return: The decoded standard output of the command.
        :raises rsgispy.RSGISPyException: if ExifTool reports a non-zero exit
                                          status.
        """
        if self._proc is None:
            raise rsgispy.RSGISPyException(
                "ExifToolHelper is not running; use it in a 'with' block."
            )
        for arg in args:
            if "\n" in arg or "\r" in arg:
                raise rsgispy.RSGISPyException(
                    f"ExifTool arguments cannot contain line breaks: {arg!r}"
                )
        self._seq += 1
        seq = self._seq
        stderr_pos = self._stderr_fp.seek(0, os.SEEK_END)
        cmd_lines = [
            *args,
            "-echo4",
            f"=${{status}}=status{seq}",
            f"-execute{seq}",
        ]
        try:
            self._proc.stdin.write(("\n".join(cmd_lines) + "\n").encode("utf-8"))
            self._proc.stdin.flush()
        except OSError as err:
            raise rsgispy.RSGISPyException(
                f"Could not send a command to ExifTool: {err}"
            ) from err

        ready_line = f"{{ready{seq}}}".encode("ascii")
        out_lines: List[bytes] = []
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise rsgispy.RSGISPyException(
                    "ExifTool exited unexpectedly." + self._read_stderr(stderr_pos)
                )
            if line.rstrip(b"\r\n") == ready_line:
                break
            out_lines.append(line)

        err_text = self._read_stderr(stderr_pos, raw=True)
        status = 0
        status_tag = f"=status{seq}"
        err_lines = []
        for err_line in err_text.splitlines():
            if err_line.endswith(status_tag) and err_line.startswith("="):
                try:
                    status = int(err_line[1:-len(status_tag)])
                except ValueError:
                    status = 1
            elif err_line.strip():
                err_lines.append(err_line)
        if status != 0:
            raise rsgispy.RSGISPyException(
                f"ExifTool failed (status {status}): " + "; ".join(err_lines)
            )
        return b"".join(out_lines).decode("utf-8", errors="replace")

    def _read_stderr(self, start_pos: int, raw: bool = False) -> str:
        """Return the stderr text written since ``start_pos``."""
        self._stderr_fp.seek(start_pos)
        text = self._stderr_fp.read().decode("utf-8", errors="replace")
        if raw:
            return text
        return f" {text.strip()}" if text.strip() else ""

    def get_metadata(
        self,
        files: Union[str, os.PathLike, Sequence[Any]],
        params: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Read all the metadata from one or more files.

        :param files: A file path or a sequence of file paths.
        :param params: Optional extra ExifTool arguments.
        :return: One dictionary per file, keyed by group-prefixed tag names
                 (e.g. ``"EXIF:Model"``) plus ``"SourceFile"``, with numeric
                 values as numbers.
        """
        file_lst = _as_file_list(files)
        if not file_lst:
            return []
        out_txt = self.execute("-j", *(params or []), *file_lst)
        if not out_txt.strip():
            return []
        try:
            return json.loads(out_txt)
        except json.JSONDecodeError as err:
            raise rsgispy.RSGISPyException(
                f"Could not parse the ExifTool output: {err}"
            ) from err

    def set_tags(
        self,
        files: Union[str, os.PathLike, Sequence[Any]],
        tags: Dict[str, Any],
        params: Optional[Sequence[str]] = None,
    ) -> str:
        """
        Write tag values to one or more files.

        :param files: A file path or a sequence of file paths.
        :param tags: Mapping of tag names (e.g. ``"EXIF:GPSLatitude"``) to
                     values. A list value writes each item (list-type tags).
        :param params: Optional extra ExifTool arguments, e.g.
                       ``["-P", "-overwrite_original"]``.
        :return: The ExifTool output text (e.g. ``"1 image files updated"``).
        """
        file_lst = _as_file_list(files)
        if not file_lst:
            raise rsgispy.RSGISPyException("No files were given to set_tags.")
        if not tags:
            raise rsgispy.RSGISPyException("No tags were given to set_tags.")
        tag_args = []
        for tag, value in tags.items():
            values = value if isinstance(value, (list, tuple)) else [value]
            tag_args.extend(f"-{tag}={_format_tag_value(v)}" for v in values)
        return self.execute(*(params or []), *tag_args, *file_lst)
