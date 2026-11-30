"""
Internal shared HTTP streaming download and SQLite download-queue helpers
for :mod:`rsgispy.tools` and :mod:`rsgispy.dataaccess`.
"""

import contextlib
import json
import os
import sqlite3
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import rsgispy
import rsgispy.tools.hashing

__all__ = [
    "stream_http_download",
    "write_download_queue_db",
    "read_download_queue_db",
    "process_download_queue_db",
]


def _enter_resource(stack: contextlib.ExitStack, obj: Any) -> Any:
    """Enter ``obj`` as a context manager if supported, else close on exit."""
    if hasattr(obj, "__enter__") and hasattr(obj, "__exit__"):
        return stack.enter_context(obj)
    if hasattr(obj, "close"):
        stack.callback(obj.close)
    return obj


# pylint: disable=too-many-arguments,too-many-locals
def stream_http_download(
    session: Any,
    url: str,
    out_file_path: str,
    *,
    tmp_file_path: Optional[str] = None,
    chunk_size: int = 2**20,
    total_bytes: Optional[int] = None,
    timeout: float = 60.0,
    get_kwargs: Optional[Dict[str, Any]] = None,
    expected_md5: Optional[str] = None,
    use_pbar: bool = True,
    complete_label: Optional[str] = None,
    check_response_fn: Optional[Callable[[Any, str], bool]] = None,
) -> None:
    """
    Stream a remote HTTP resource to a ``.incomplete`` staging file, optionally
    verify its MD5 checksum, and atomically move it to ``out_file_path`` via
    :func:`os.replace`.

    Any partial staging file is removed if an error occurs during download or
    checksum verification.

    :param session: ``requests.Session``-compatible object providing ``.get()``.
    :param url: Remote URL to download.
    :param out_file_path: Final destination file path.
    :param tmp_file_path: Optional custom staging file path (defaults to
                          ``f"{out_file_path}.incomplete"``).
    :param chunk_size: Streaming chunk size in bytes (Default = ``1 MiB``).
    :param total_bytes: Optional expected size in bytes for progress estimation;
                        falls back to the response ``content-length`` header.
    :param timeout: Request timeout in seconds (Default = ``60.0``).
    :param get_kwargs: Optional extra keyword arguments passed to
                       ``session.get()``.
    :param expected_md5: Optional expected MD5 hex digest to verify before
                         finalising the download.
    :param use_pbar: Display a tqdm progress bar when ``True`` (Default = ``True``).
    :param complete_label: Optional label printed on completion (defaults to
                           ``out_file_path``).
    :param check_response_fn: Response validator callable ``(response, url) -> bool``.
                              Defaults to
                              :func:`rsgispy.tools.http.check_http_response`.
    """
    if check_response_fn is None:
        # pylint: disable=import-outside-toplevel
        from rsgispy.tools.http import check_http_response

        check_response_fn = check_http_response

    staging_path = (
        tmp_file_path
        if tmp_file_path is not None
        else f"{out_file_path}.incomplete"
    )
    tqdm_cls = rsgispy.get_tqdm()
    req_kwargs = dict(get_kwargs) if get_kwargs is not None else {}

    try:
        with contextlib.ExitStack() as stack:
            ses = _enter_resource(stack, session)
            resp = _enter_resource(
                stack,
                ses.get(url, stream=True, timeout=timeout, **req_kwargs),
            )
            if check_response_fn(resp, url):
                total = (
                    int(total_bytes)
                    if total_bytes is not None
                    else int(resp.headers.get("content-length", 0))
                )
                n_chunks = int(total / chunk_size) + 1
                with open(staging_path, "wb") as out_fp:
                    for chunk in tqdm_cls(
                        resp.iter_content(chunk_size=chunk_size),
                        total=n_chunks,
                        disable=not use_pbar,
                    ):
                        if chunk:
                            out_fp.write(chunk)

        if not os.path.exists(staging_path):
            raise rsgispy.RSGISPyException(
                "Failed to download file - unknown error"
            )

        if expected_md5 is not None:
            md5_checksum = rsgispy.tools.hashing.create_md5_hash(staging_path)
            if md5_checksum.lower() != str(expected_md5).strip().lower():
                raise rsgispy.RSGISPyException("Error - checksum mismatch.")

        os.replace(staging_path, out_file_path)
        label = complete_label if complete_label is not None else out_file_path
        print(f"Download Complete: {label}")
    except Exception:
        if os.path.exists(staging_path):
            with contextlib.suppress(OSError):
                os.remove(staging_path)
        raise


_SQLITE_HEADER = b"SQLite format 3\x00"


def _open_queue_db(db_file: str) -> sqlite3.Connection:
    """
    Open (creating if needed) a SQLite download-queue database.

    Each record is stored as a JSON object in the ``record`` column, with the
    ``downloaded`` flag mirrored into its own column so pending records can be
    selected without decoding every row.

    :param db_file: Path to the SQLite database file.
    :return: An open :class:`sqlite3.Connection`.
    """
    if os.path.isfile(db_file) and os.path.getsize(db_file) > 0:
        with open(db_file, "rb") as in_fp:
            header = in_fp.read(len(_SQLITE_HEADER))
        if header != _SQLITE_HEADER:
            raise rsgispy.RSGISPyException(
                f"'{db_file}' is not a SQLite database. Download listing "
                "databases are now stored with SQLite rather than the pysondb "
                "JSON format used previously; please regenerate the database."
            )
    conn = sqlite3.connect(db_file)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS dwnld_queue ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "downloaded INTEGER NOT NULL DEFAULT 0, "
        "record TEXT NOT NULL)"
    )
    conn.commit()
    return conn


def write_download_queue_db(
    db_file: str,
    records: Sequence[Dict[str, Any]],
) -> None:
    """
    Open or initialise a SQLite download-queue database and append ``records``.

    The database file is created (with an empty queue) even when ``records``
    is empty.

    :param db_file: Path to the SQLite database file.
    :param records: Sequence of queue record dictionaries to append. Each
                    should include a boolean ``downloaded`` key.
    """
    with contextlib.closing(_open_queue_db(db_file)) as conn:
        with conn:
            conn.executemany(
                "INSERT INTO dwnld_queue (downloaded, record) VALUES (?, ?)",
                [
                    (
                        int(bool(rcd.get("downloaded", False))),
                        json.dumps({k: v for k, v in rcd.items() if k != "id"}),
                    )
                    for rcd in records
                ],
            )


def read_download_queue_db(
    db_file: str,
    pending_only: bool = False,
) -> List[Dict[str, Any]]:
    """
    Read the records from a SQLite download-queue database.

    :param db_file: Path to the SQLite database file.
    :param pending_only: Only return records with ``downloaded=False`` when
                         ``True`` (Default = ``False``).
    :return: List of record dictionaries, each including its integer ``id``.
    """
    if not os.path.isfile(db_file):
        raise rsgispy.RSGISPyException(
            f"Download database file does not exist: '{db_file}'"
        )
    sql = "SELECT id, downloaded, record FROM dwnld_queue"
    if pending_only:
        sql += " WHERE downloaded = 0"
    sql += " ORDER BY id"
    with contextlib.closing(_open_queue_db(db_file)) as conn:
        rows = conn.execute(sql).fetchall()
    out_records = []
    for rcd_id, downloaded, rcd_json in rows:
        rcd = json.loads(rcd_json)
        rcd["downloaded"] = bool(downloaded)
        rcd["id"] = rcd_id
        out_records.append(rcd)
    return out_records


def _mark_downloaded(conn: sqlite3.Connection, rcd_id: int, lcl_path: str) -> None:
    """Set ``downloaded=True`` and ``lcl_path`` for queue record ``rcd_id``."""
    (rcd_json,) = conn.execute(
        "SELECT record FROM dwnld_queue WHERE id = ?", (rcd_id,)
    ).fetchone()
    rcd = json.loads(rcd_json)
    rcd["lcl_path"] = lcl_path
    rcd["downloaded"] = True
    with conn:
        conn.execute(
            "UPDATE dwnld_queue SET downloaded = 1, record = ? WHERE id = ?",
            (json.dumps(rcd), rcd_id),
        )


def process_download_queue_db(
    db_file: str,
    download_record_fn: Callable[[Dict[str, Any]], Tuple[bool, str]],
    *,
    use_pbar: bool = True,
) -> None:
    """
    Process pending (``downloaded=False``) records in a SQLite download-queue
    database, updating each completed entry with ``lcl_path`` and
    ``downloaded=True``. Each record is committed as soon as it completes, so
    an interrupted run can be resumed.

    :param db_file: Path to the SQLite database file.
    :param download_record_fn: Callback accepting a queue record dict and
                               returning ``(success, local_path)``.
    :param use_pbar: Display a tqdm progress bar when ``True`` (Default = ``True``).
    """
    tqdm_cls = rsgispy.get_tqdm()
    dwld_files = read_download_queue_db(db_file, pending_only=True)

    with contextlib.closing(_open_queue_db(db_file)) as conn:
        for record in tqdm_cls(dwld_files, disable=not use_pbar):
            success, lcl_path = download_record_fn(record)
            if success:
                _mark_downloaded(conn, record["id"], lcl_path)
