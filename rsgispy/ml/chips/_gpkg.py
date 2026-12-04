"""
SQLite helpers for ``chips.gpkg``: connections, GeoPackage geometry blobs,
layer creation (through GDAL, via pyogrio), indexes, triggers, metadata and
in-place reads and writes.

rsgispy changes attributes in place with :mod:`sqlite3`, inside transactions,
and never rewrites a whole layer: rewriting a layer drops the triggers, QGIS
styles and feature ids.
"""

import contextlib
import os
import sqlite3
import struct
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
import shapely

import rsgispy
from rsgispy.ml.chips import _schema

_ENVELOPE_BYTES = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}


# ---------------------------------------------------------------------------
# GeoPackage geometry blobs
# ---------------------------------------------------------------------------


def _header_len(blob: bytes) -> int:
    flags = blob[3]
    return 8 + _ENVELOPE_BYTES.get((flags >> 1) & 0x07, 0)


def encode_geoms(geoms: Sequence[Any], srs_id: int) -> List[Optional[bytes]]:
    """
    Encode shapely geometries as GeoPackage geometry blobs (little-endian
    header with an XY envelope, then ISO WKB).
    """
    arr = np.asarray(geoms, dtype=object)
    if arr.size == 0:
        return []
    wkbs = shapely.to_wkb(arr, byte_order=1, output_dimension=2)
    bounds = shapely.bounds(arr)
    empties = shapely.is_empty(arr)
    out: List[Optional[bytes]] = []
    srs = struct.pack("<i", int(srs_id))
    for wkb, bnd, empty in zip(wkbs, bounds, empties, strict=True):
        if wkb is None:
            out.append(None)
        elif empty:
            out.append(b"GP\x00" + bytes([0x01 | 0x10]) + srs + wkb)
        else:
            env = struct.pack("<4d", bnd[0], bnd[2], bnd[1], bnd[3])
            out.append(b"GP\x00" + bytes([0x01 | 0x02]) + srs + env + wkb)
    return out


def decode_geoms(blobs: Sequence[Optional[bytes]]) -> np.ndarray:
    """Decode GeoPackage geometry blobs to an array of shapely geometries."""
    wkbs = [None if blob is None else bytes(blob[_header_len(blob):]) for blob in blobs]
    if not wkbs:
        return np.empty(0, dtype=object)
    return shapely.from_wkb(np.asarray(wkbs, dtype=object))


def _blob_envelope(blob: Optional[bytes]) -> Optional[tuple]:
    if blob is None:
        return None
    blob = bytes(blob)
    flags = blob[3]
    if flags & 0x10:
        return None
    env_ind = (flags >> 1) & 0x07
    if env_ind >= 1:
        endian = "<" if flags & 0x01 else ">"
        minx, maxx, miny, maxy = struct.unpack(endian + "4d", blob[8:40])
        return minx, maxx, miny, maxy
    geom = shapely.from_wkb(blob[_header_len(blob):])
    if geom is None or geom.is_empty:
        return None
    bnd = geom.bounds
    return bnd[0], bnd[2], bnd[1], bnd[3]


def _st_isempty(blob: Optional[bytes]) -> Optional[int]:
    if blob is None:
        return None
    blob = bytes(blob)
    if blob[3] & 0x10:
        return 1
    return 0 if _blob_envelope(blob) is not None else 1


def _st_env(idx: int):
    def _func(blob: Optional[bytes]) -> Optional[float]:
        env = _blob_envelope(blob)
        return None if env is None else env[idx]

    return _func


def _st_srid(blob: Optional[bytes]) -> Optional[int]:
    if blob is None:
        return None
    blob = bytes(blob)
    endian = "<" if blob[3] & 0x01 else ">"
    return struct.unpack(endian + "i", blob[4:8])[0]


def _st_geometrytype(blob: Optional[bytes]) -> Optional[str]:
    if blob is None:
        return None
    geom = shapely.from_wkb(bytes(blob)[_header_len(bytes(blob)):])
    return None if geom is None else geom.geom_type.upper()


def register_gpkg_functions(con: sqlite3.Connection) -> None:
    """
    Register the GeoPackage SQL functions that the R-tree triggers of a
    GeoPackage use (``ST_IsEmpty``, ``ST_MinX``, ``ST_MaxX``, ``ST_MinY``,
    ``ST_MaxY``, plus ``ST_SRID`` and ``ST_GeometryType``). GDAL and QGIS
    provide them; plain :mod:`sqlite3` does not, so without them any
    ``INSERT`` or ``UPDATE`` of a feature table fails.

    :param con: An open SQLite connection.
    """
    con.create_function("ST_IsEmpty", 1, _st_isempty, deterministic=True)
    con.create_function("ST_MinX", 1, _st_env(0), deterministic=True)
    con.create_function("ST_MaxX", 1, _st_env(1), deterministic=True)
    con.create_function("ST_MinY", 1, _st_env(2), deterministic=True)
    con.create_function("ST_MaxY", 1, _st_env(3), deterministic=True)
    con.create_function("ST_SRID", 1, _st_srid, deterministic=True)
    con.create_function("ST_GeometryType", 1, _st_geometrytype, deterministic=True)


def connect(index_path: str, *, readonly: bool = False) -> sqlite3.Connection:
    """
    Open a connection to a ``chips.gpkg`` with the GeoPackage functions
    registered. The connection is in autocommit mode: use :func:`transaction`
    for writes.

    :param index_path: Path of the GeoPackage.
    :param readonly: Whether to refuse writes (``PRAGMA query_only``).
    """
    if not os.path.isfile(index_path):
        raise rsgispy.RSGISPyException(f"Chip index '{index_path}' does not exist.")
    con = sqlite3.connect(index_path, timeout=60.0, isolation_level=None)
    register_gpkg_functions(con)
    con.execute("PRAGMA busy_timeout = 60000")
    if readonly:
        con.execute("PRAGMA query_only = 1")
    return con


@contextlib.contextmanager
def transaction(con: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Run the enclosed statements in one ``BEGIN IMMEDIATE`` transaction."""
    con.execute("BEGIN IMMEDIATE")
    try:
        yield con
    except BaseException:
        con.execute("ROLLBACK")
        raise
    con.execute("COMMIT")


@contextlib.contextmanager
def open_index(index_path: str, *, readonly: bool = False) -> Iterator[sqlite3.Connection]:
    """Context manager: :func:`connect`, then close."""
    con = connect(index_path, readonly=readonly)
    try:
        yield con
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------

_NUMPY_TYPES = {
    "TEXT": object,
    "REAL": "float64",
    "INTEGER": "int64",
    "DATE": "datetime64[D]",
}


def create_layer(index_path: str, layer: _schema.LayerDef, crs: Optional[str] = None) -> None:
    """
    Create an empty layer (or attribute table) through GDAL, so that it is
    registered in ``gpkg_contents`` and, with geometry, gets an R-tree index.

    :param index_path: GeoPackage path (created if it does not exist).
    :param layer: The layer definition.
    :param crs: CRS of the geometry column (layers with geometry only).
    """
    import pyogrio.raw  # pylint: disable=import-outside-toplevel

    fields = [col.name for col in layer.columns]
    data = [np.array([], dtype=_NUMPY_TYPES[col.sql_type]) for col in layer.columns]
    layer_opts: Dict[str, str] = {}
    if layer.fid != _schema.FID_COL:
        layer_opts["FID"] = layer.fid
    if layer.geometry:
        layer_opts["GEOMETRY_NAME"] = _schema.GEOM_COL
        pyogrio.raw.write(
            index_path,
            np.array([], dtype=object),
            data,
            fields,
            layer=layer.name,
            driver="GPKG",
            geometry_type="MultiPolygon",
            crs=crs,
            layer_options=layer_opts,
        )
    else:
        pyogrio.raw.write(
            index_path,
            None,
            data,
            fields,
            layer=layer.name,
            driver="GPKG",
            layer_options=layer_opts or None,
        )


def list_tables(con: sqlite3.Connection) -> List[str]:
    """Names of the tables registered in ``gpkg_contents``."""
    return [row[0] for row in con.execute("SELECT table_name FROM gpkg_contents")]


def table_exists(con: sqlite3.Connection, table: str) -> bool:
    """Whether a table exists in the database."""
    row = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
    ).fetchone()
    return row is not None


def table_columns(con: sqlite3.Connection, table: str) -> Dict[str, str]:
    """Column name to declared type of a table."""
    return {
        row[1]: str(row[2]).upper()
        for row in con.execute(f"PRAGMA table_info({_schema.quote_ident(table)})")
    }


def list_triggers(con: sqlite3.Connection, table: Optional[str] = None) -> List[str]:
    """Names of the triggers (of one table, or all)."""
    if table is None:
        rows = con.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'")
    else:
        rows = con.execute(
            "SELECT name FROM sqlite_master WHERE type = 'trigger' AND tbl_name = ?", (table,)
        )
    return [row[0] for row in rows]


def list_indexes(con: sqlite3.Connection, table: Optional[str] = None) -> List[str]:
    """Names of the indexes (of one table, or all)."""
    if table is None:
        rows = con.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
    else:
        rows = con.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = ?", (table,)
        )
    return [row[0] for row in rows]


def geometry_srs_id(con: sqlite3.Connection, table: str) -> int:
    """The ``srs_id`` of a layer's geometry column."""
    row = con.execute(
        "SELECT srs_id FROM gpkg_geometry_columns WHERE table_name = ?", (table,)
    ).fetchone()
    if row is None:
        raise rsgispy.RSGISPyException(f"Layer '{table}' has no geometry column.")
    return int(row[0])


def unregister_table(con: sqlite3.Connection, table: str) -> None:
    """
    Remove the GeoPackage registration (``gpkg_contents``, geometry columns,
    feature count, extensions and R-tree) of a table that no longer exists, so
    that it can be created again.
    """
    for meta_tbl in ("gpkg_contents", "gpkg_geometry_columns", "gpkg_ogr_contents", "gpkg_extensions"):
        if table_exists(con, meta_tbl):
            con.execute(f"DELETE FROM {meta_tbl} WHERE table_name = ?", (table,))
    con.execute(f"DROP TABLE IF EXISTS {_schema.quote_ident(f'rtree_{table}_{_schema.GEOM_COL}')}")


def add_column(con: sqlite3.Connection, table: str, name: str, sql_type: str) -> None:
    """Add a column to a table."""
    con.execute(
        f"ALTER TABLE {_schema.quote_ident(table)} ADD COLUMN "
        f"{_schema.quote_ident(name)} {sql_type}"
    )


def drop_triggers(con: sqlite3.Connection, names: Iterable[str]) -> None:
    """Drop triggers (if they exist)."""
    for name in names:
        con.execute(f"DROP TRIGGER IF EXISTS {_schema.quote_ident(name)}")


def create_target_objects(con: sqlite3.Connection, name: str, *, replace: bool = True) -> None:
    """Create (or re-create) the indexes and triggers of a target layer."""
    for sql in _schema.target_index_sql(name):
        con.execute(sql)
    if replace:
        drop_triggers(con, _schema.target_trigger_names(name))
    existing = set(list_triggers(con))
    for trig_name, sql in zip(_schema.target_trigger_names(name), _schema.target_trigger_sql(name), strict=True):
        if trig_name not in existing:
            con.execute(sql)


def create_core_objects(con: sqlite3.Connection, *, replace: bool = True) -> None:
    """Create (or re-create) the indexes and triggers of the core layers."""
    for sql in _schema.core_index_sql():
        con.execute(sql)
    if replace:
        drop_triggers(con, _schema.review_log_trigger_names())
    existing = set(list_triggers(con))
    for trig_name, sql in zip(
        _schema.review_log_trigger_names(), _schema.review_log_trigger_sql()
    , strict=True):
        if trig_name not in existing:
            con.execute(sql)


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


def set_meta(con: sqlite3.Connection, values: Mapping[str, Any]) -> None:
    """Insert or replace key/value rows of ``rsgispy_meta``."""
    tbl = _schema.quote_ident(_schema.META_TABLE)
    for key, val in values.items():
        cur = con.execute(f"UPDATE {tbl} SET value = ? WHERE key = ?", (str(val), key))
        if cur.rowcount == 0:
            con.execute(f"INSERT INTO {tbl} (key, value) VALUES (?, ?)", (key, str(val)))


def get_meta(con: sqlite3.Connection) -> Dict[str, str]:
    """The key/value rows of ``rsgispy_meta``."""
    tbl = _schema.quote_ident(_schema.META_TABLE)
    return {row[0]: row[1] for row in con.execute(f"SELECT key, value FROM {tbl}")}


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


def _py_value(val: Any) -> Any:
    """Convert numpy / pandas scalars to Python values for sqlite3."""
    if val is None:
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        fval = float(val)
        return None if np.isnan(fval) else fval
    if isinstance(val, float):
        return None if np.isnan(val) else val
    if isinstance(val, (np.bool_, bool)):
        return int(val)
    if val is pd.NA or val is pd.NaT:
        return None
    if isinstance(val, pd.Timestamp):
        return val.strftime("%Y-%m-%d")
    return val


def insert_rows(
    con: sqlite3.Connection,
    table: str,
    records: Sequence[Mapping[str, Any]],
    *,
    geoms: Optional[Sequence[Any]] = None,
    srs_id: Optional[int] = None,
) -> int:
    """
    Insert rows into a table (inside the caller's transaction).

    :param con: Connection.
    :param table: Table name.
    :param records: One mapping per row: column name to value.
    :param geoms: Optional shapely geometries, one per row.
    :param srs_id: ``srs_id`` of the geometry column (with ``geoms``).
    :return: Number of rows inserted.
    """
    if not records:
        return 0
    cols: List[str] = []
    for rec in records:
        for key in rec:
            if key not in cols:
                cols.append(key)
    all_cols = list(cols)
    blobs: Optional[List[Optional[bytes]]] = None
    if geoms is not None:
        if srs_id is None:
            srs_id = geometry_srs_id(con, table)
        blobs = encode_geoms(geoms, srs_id)
        all_cols.append(_schema.GEOM_COL)
    sql = (
        f"INSERT INTO {_schema.quote_ident(table)} ("
        + ", ".join(_schema.quote_ident(c) for c in all_cols)
        + ") VALUES ("
        + ", ".join("?" for _ in all_cols)
        + ")"
    )
    rows = []
    for idx, rec in enumerate(records):
        row = [_py_value(rec.get(col)) for col in cols]
        if blobs is not None:
            row.append(blobs[idx])
        rows.append(row)
    con.executemany(sql, rows)
    return len(rows)


def update_rows(
    con: sqlite3.Connection,
    table: str,
    key_col: Union[str, Sequence[str]],
    records: Sequence[Mapping[str, Any]],
) -> int:
    """
    Update rows in place (inside the caller's transaction). Each record holds
    the key column(s) and the columns to set.

    :param key_col: The key column, or several columns that together
                    identify a row.
    :return: Number of rows changed.
    """
    keys = [key_col] if isinstance(key_col, str) else list(key_col)
    where = " AND ".join(f"{_schema.quote_ident(k)} = ?" for k in keys)
    n_changed = 0
    for rec in records:
        cols = [col for col in rec if col not in keys]
        if not cols:
            continue
        sql = (
            f"UPDATE {_schema.quote_ident(table)} SET "
            + ", ".join(f"{_schema.quote_ident(c)} = ?" for c in cols)
            + f" WHERE {where}"
        )
        cur = con.execute(sql, [_py_value(rec[c]) for c in cols] + [_py_value(rec[k]) for k in keys])
        n_changed += cur.rowcount
    return n_changed


def read_table(
    con: sqlite3.Connection,
    table: str,
    *,
    columns: Optional[Sequence[str]] = None,
    where: Optional[str] = None,
    params: Sequence[Any] = (),
    geometry: bool = True,
    crs: Optional[str] = None,
    keep_fid: bool = False,
    order_by: Optional[str] = None,
) -> pd.DataFrame:
    """
    Read a table into a DataFrame, or a GeoDataFrame when it has a geometry
    column and ``geometry`` is ``True``. ``DATE`` columns are kept as
    ``YYYY-MM-DD`` strings.
    """
    import geopandas as gpd  # pylint: disable=import-outside-toplevel

    tbl_cols = table_columns(con, table)
    if not tbl_cols:
        raise rsgispy.RSGISPyException(f"Table '{table}' does not exist in the chip index.")
    has_geom = _schema.GEOM_COL in tbl_cols
    if columns is None:
        sel = [c for c in tbl_cols if c != _schema.GEOM_COL]
    else:
        sel = list(columns)
    if not keep_fid and _schema.FID_COL in sel and columns is None:
        sel.remove(_schema.FID_COL)
    read_geom = has_geom and geometry
    q_cols = [_schema.quote_ident(c) for c in sel]
    if read_geom:
        q_cols.append(_schema.quote_ident(_schema.GEOM_COL))
    sql = f"SELECT {', '.join(q_cols)} FROM {_schema.quote_ident(table)}"
    if where:
        sql += f" WHERE {where}"
    sql += f" ORDER BY {order_by}" if order_by else " ORDER BY rowid"
    rows = con.execute(sql, list(params)).fetchall()
    if read_geom:
        blobs = [row[-1] for row in rows]
        data = pd.DataFrame.from_records([row[:-1] for row in rows], columns=sel)
        geoms = decode_geoms(blobs)
        if crs is None:
            crs = geometry_crs(con, table)
        return gpd.GeoDataFrame(data, geometry=gpd.GeoSeries(geoms, index=data.index), crs=crs)
    return pd.DataFrame.from_records(rows, columns=sel)


def geometry_crs(con: sqlite3.Connection, table: str) -> Optional[str]:
    """The CRS of a layer as ``AUTH:CODE`` (or WKT when it has no code)."""
    row = con.execute(
        "SELECT s.organization, s.organization_coordsys_id, s.definition "
        "FROM gpkg_geometry_columns g JOIN gpkg_spatial_ref_sys s ON g.srs_id = s.srs_id "
        "WHERE g.table_name = ?",
        (table,),
    ).fetchone()
    if row is None:
        return None
    org, code, definition = row
    if org and code is not None and str(org).upper() not in ("NONE", ""):
        return f"{str(org).upper()}:{int(code)}"
    return definition


def count_rows(con: sqlite3.Connection, table: str, where: Optional[str] = None,
               params: Sequence[Any] = ()) -> int:
    """Number of rows in a table."""
    sql = f"SELECT COUNT(*) FROM {_schema.quote_ident(table)}"
    if where:
        sql += f" WHERE {where}"
    return int(con.execute(sql, list(params)).fetchone()[0])
