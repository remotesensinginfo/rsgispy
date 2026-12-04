"""
Reading a chip's box from a raster and writing chip GeoTIFFs.

Every raster reference of a chip dataset is read the same way: the chip's box
is read, at the pixel size wanted, from the referenced raster. The raster can
be a chip-sized file (a *materialised* chip) or a larger scene, mosaic or
classification (a *virtual* chip). When the raster is on the chip's grid (same
CRS and pixel size, aligned corners) the box is read as a window, so the
values are copied unchanged; otherwise the box is warped onto the chip's grid.
A materialised chip is written from the array read from its source, so it
reads back to exactly the same array.
"""

import math
import os
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine, from_origin
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds

import rsgispy

Box = Tuple[float, float, float, float]
"""``(xmin, ymin, xmax, ymax)`` in the chip's native CRS."""

_ALIGN_TOL = 1e-6
"""Tolerance, in pixels, for a raster to count as on the chip's grid."""

_KERNEL_PAD = {"nearest": 1, "bilinear": 2, "cubic": 3, "cubic_spline": 3, "lanczos": 4}
"""Source pixels read around the box, so resampling kernels have neighbours."""


def box_shape(box: Box, res: float) -> Tuple[int, int]:
    """
    ``(height, width)`` in pixels of a box at ``res``; raises when the box is
    not a whole number of pixels.
    """
    width = (box[2] - box[0]) / res
    height = (box[3] - box[1]) / res
    n_cols = int(round(width))
    n_rows = int(round(height))
    if n_cols < 1 or n_rows < 1 or abs(width - n_cols) > _ALIGN_TOL or abs(height - n_rows) > _ALIGN_TOL:
        raise rsgispy.RSGISPyException(
            f"The box {tuple(box)} is not a whole number of {res} m pixels."
        )
    return n_rows, n_cols


def box_transform(box: Box, res: float) -> Affine:
    """The north-up transform of a box at ``res``."""
    return from_origin(box[0], box[3], res, res)


class RasterCache:
    """
    Keeps recently used rasters open while many chips are read, so a scene
    or mosaic is opened once rather than once per chip. Use as a context
    manager; the rasters are closed on exit.
    """

    def __init__(self, max_open: int = 32) -> None:
        self.max_open = max_open
        self._open: Dict[str, Any] = {}
        self._crs_epsg: Dict[str, Optional[int]] = {}

    def __enter__(self) -> "RasterCache":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def get(self, path: str):
        """An open rasterio dataset for ``path``."""
        if path in self._open:
            src = self._open.pop(path)
            self._open[path] = src
            return src
        if len(self._open) >= self.max_open:
            old_path = next(iter(self._open))
            self._open.pop(old_path).close()
        try:
            src = rasterio.open(path)
        except rasterio.errors.RasterioIOError as exc:
            raise rsgispy.RSGISPyException(f"Could not open raster '{path}': {exc}") from exc
        self._open[path] = src
        return src

    def epsg(self, path: str, src) -> Optional[int]:
        """The EPSG code of a raster's CRS (cached), or ``None``."""
        if path not in self._crs_epsg:
            self._crs_epsg[path] = None if src.crs is None else src.crs.to_epsg()
        return self._crs_epsg[path]

    def close(self) -> None:
        """Close every open raster."""
        for src in self._open.values():
            src.close()
        self._open.clear()


def _read_filled(src, bands: Sequence[int], row_off: int, col_off: int, height: int, width: int,
                 fill: float, dtype: np.dtype) -> np.ndarray:
    """Read a window that may extend beyond the raster; pixels outside get ``fill``."""
    out = np.full((len(bands), height, width), fill, dtype=dtype)
    row0 = max(row_off, 0)
    col0 = max(col_off, 0)
    row1 = min(row_off + height, src.height)
    col1 = min(col_off + width, src.width)
    if row1 > row0 and col1 > col0:
        data = src.read(list(bands), window=Window(col0, row0, col1 - col0, row1 - row0))
        out[:, row0 - row_off:row1 - row_off, col0 - col_off:col1 - col_off] = data
    return out


def _is_aligned(src, same_crs: bool, box: Box, res: float) -> Optional[Tuple[int, int]]:
    """``(row_off, col_off)`` of the box when the raster is on the chip's grid, else ``None``."""
    if not same_crs:
        return None
    trans = src.transform
    if trans.b != 0.0 or trans.d != 0.0:
        return None
    if abs(trans.a - res) > _ALIGN_TOL * res or abs(-trans.e - res) > _ALIGN_TOL * res:
        return None
    col = (box[0] - trans.c) / res
    row = (trans.f - box[3]) / res
    if abs(col - round(col)) > _ALIGN_TOL or abs(row - round(row)) > _ALIGN_TOL:
        return None
    return int(round(row)), int(round(col))


def _nodata_mask(arr: np.ndarray, nodata: Optional[float]) -> Optional[np.ndarray]:
    if nodata is None:
        return None
    if isinstance(nodata, float) and math.isnan(nodata):
        return np.isnan(arr) if np.issubdtype(arr.dtype, np.floating) else None
    return arr == nodata


def _cast(arr: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if arr.dtype == dtype:
        return arr
    if np.issubdtype(arr.dtype, np.floating) and not np.issubdtype(dtype, np.floating):
        arr = np.where(np.isfinite(arr), np.rint(arr), 0)
    return arr.astype(dtype)


def read_box(
    src,
    crs: str,
    box: Box,
    res: float,
    *,
    bands: Optional[Sequence[int]] = None,
    resampling: str = "nearest",
    use_src_nodata: bool = True,
    dst_nodata: Optional[float] = None,
    dtype: Optional[str] = None,
    src_epsg: Optional[int] = None,
) -> Tuple[np.ndarray, bool, Optional[float]]:
    """
    Read a chip's box from an open raster.

    :param src: An open rasterio dataset.
    :param crs: The chip's native CRS (``EPSG:<code>``).
    :param box: ``(xmin, ymin, xmax, ymax)`` in ``crs``.
    :param res: Pixel size to read at.
    :param bands: 1-based bands to read (Default = all).
    :param resampling: Resampling used when the box is warped.
    :param use_src_nodata: Treat the raster's nodata value as no data: it is
                           left out when resampling and replaced by
                           ``dst_nodata``. When ``False`` the raw values are
                           returned (pixels outside the raster get the
                           raster's nodata value, or 0).
    :param dst_nodata: Nodata value of the result (Default = the raster's).
    :param dtype: Data type of the result (Default = the raster's).
    :param src_epsg: EPSG code of the raster's CRS, if already known.
    :return: ``(array of shape (bands, height, width), resampled, nodata)``,
             where ``resampled`` says whether the box was warped and
             ``nodata`` is the nodata value of the result (or ``None``).
    """
    # pylint: disable=too-many-arguments,too-many-locals
    n_rows, n_cols = box_shape(box, res)
    if bands is None:
        bands = list(range(1, src.count + 1))
    for band in bands:
        if not 1 <= band <= src.count:
            raise rsgispy.RSGISPyException(
                f"Band {band} does not exist in '{src.name}' ({src.count} bands)."
            )
    if src.crs is None:
        raise rsgispy.RSGISPyException(f"'{src.name}' has no CRS.")
    src_dtype = np.result_type(*[np.dtype(src.dtypes[b - 1]) for b in bands])
    src_nd = src.nodata
    fill = 0 if src_nd is None else src_nd
    dst_crs = CRS.from_user_input(crs)
    if src_epsg is None:
        src_epsg = src.crs.to_epsg()
    same_crs = (src_epsg is not None and src_epsg == dst_crs.to_epsg()) or src.crs == dst_crs
    offsets = _is_aligned(src, same_crs, box, res)
    if offsets is not None:
        raw = _read_filled(src, bands, offsets[0], offsets[1], n_rows, n_cols, fill, src_dtype)
        resampled = False
    else:
        raw = _warp_box(src, bands, dst_crs, box, res, (n_rows, n_cols), resampling,
                        src_nd if use_src_nodata else None, fill, src_dtype)
        resampled = True
    out_dtype = np.dtype(dtype) if dtype is not None else src_dtype
    if not use_src_nodata:
        return _cast(raw, out_dtype), resampled, dst_nodata
    mask = _nodata_mask(raw, src_nd)
    if mask is not None and np.issubdtype(raw.dtype, np.floating):
        raw = np.where(mask, 0, raw)
    out = _cast(raw, out_dtype)
    eff_nd = dst_nodata if dst_nodata is not None else src_nd
    if mask is not None and eff_nd is not None:
        out[mask] = eff_nd
    return out, resampled, eff_nd


def _warp_box(src, bands: Sequence[int], dst_crs: CRS, box: Box, res: float,
              shape: Tuple[int, int], resampling: str, src_nodata: Optional[float],
              fill: float, dtype: np.dtype) -> np.ndarray:
    """Warp the box onto the chip's grid, reading only the source pixels needed."""
    dst = np.full((len(bands),) + tuple(shape), fill, dtype=dtype)
    src_box = transform_bounds(dst_crs, src.crs, *box, densify_pts=21)
    if not all(math.isfinite(v) for v in src_box):
        return dst
    win = from_bounds(*src_box, transform=src.transform)
    pad = _KERNEL_PAD.get(resampling, 2)
    col0 = int(math.floor(win.col_off)) - pad
    row0 = int(math.floor(win.row_off)) - pad
    col1 = int(math.ceil(win.col_off + win.width)) + pad
    row1 = int(math.ceil(win.row_off + win.height)) + pad
    if col1 <= 0 or row1 <= 0 or col0 >= src.width or row0 >= src.height:
        return dst
    arr = _read_filled(src, bands, row0, col0, row1 - row0, col1 - col0, fill, dtype)
    src_trans = src.window_transform(Window(col0, row0, col1 - col0, row1 - row0))
    # The destination is pre-filled and never initialised by GDAL, and the
    # destination nodata is only set together with the source nodata: a
    # destination nodata alone makes GDAL change real values that equal it.
    reproject(
        source=arr,
        destination=dst,
        src_transform=src_trans,
        src_crs=src.crs,
        src_nodata=src_nodata,
        dst_transform=box_transform(box, res),
        dst_crs=dst_crs,
        dst_nodata=src_nodata,
        resampling=Resampling[resampling],
        init_dest_nodata=False,
    )
    return dst


def chip_creation_opts(dtype: np.dtype, creation_opts: Optional[Mapping[str, Any]] = None
                       ) -> Dict[str, Any]:
    """GeoTIFF creation options of chip files: DEFLATE with a predictor, plus ``creation_opts``."""
    opts: Dict[str, Any] = {
        "COMPRESS": "DEFLATE",
        "PREDICTOR": "3" if np.issubdtype(dtype, np.floating) else "2",
    }
    if creation_opts:
        upper = {str(k).upper(): v for k, v in dict(creation_opts).items()}
        opts.update(upper)
    return opts


def write_chip(
    path: str,
    arr: np.ndarray,
    crs: str,
    transform: Affine,
    *,
    nodata: Optional[float],
    band_names: Optional[Sequence[str]] = None,
    tags: Optional[Mapping[str, Any]] = None,
    classes: Optional[Mapping[int, Tuple[str, str]]] = None,
    creation_opts: Optional[Mapping[str, Any]] = None,
) -> None:
    """
    Write a chip GeoTIFF (atomically: a temporary file is renamed into place).

    :param path: Output file.
    :param arr: ``(bands, height, width)`` array.
    :param crs: The chip's native CRS.
    :param transform: The chip's transform at the array's pixel size.
    :param nodata: Nodata value (or ``None``).
    :param band_names: Band descriptions.
    :param tags: Dataset tags (e.g. ``RSGISPY_CHIP_ID``).
    :param classes: Class value to ``(name, colour)``: writes a colour table
                    and class names (:func:`rsgispy.imageutils.colourtable.set_thematic_classes`).
    :param creation_opts: Extra GeoTIFF creation options.
    """
    # pylint: disable=too-many-arguments
    from rsgispy.imageutils.colourtable import set_thematic_classes  # pylint: disable=import-outside-toplevel

    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_path = f"{path}.tmp{os.getpid()}.tif"
    profile = {
        "driver": "GTiff",
        "dtype": arr.dtype.name,
        "count": int(arr.shape[0]),
        "height": int(arr.shape[1]),
        "width": int(arr.shape[2]),
        "crs": CRS.from_user_input(crs),
        "transform": transform,
        "nodata": nodata,
    }
    profile.update(chip_creation_opts(arr.dtype, creation_opts))
    try:
        with rasterio.open(tmp_path, "w", **profile) as dst:
            dst.write(arr)
            if band_names:
                for idx, name in enumerate(band_names, start=1):
                    dst.set_band_description(idx, str(name))
            if tags:
                dst.update_tags(**{k: str(v) for k, v in tags.items()})
        if classes:
            set_thematic_classes(tmp_path, dict(classes), ignore_zero=False, calc_stats=False)
        os.replace(tmp_path, path)
    finally:
        for leftover in (tmp_path, tmp_path + ".aux.xml"):
            if os.path.exists(leftover):
                os.remove(leftover)


def class_colours(classes: Sequence[Any]) -> Dict[int, Tuple[str, str]]:
    """Class value to ``(name, colour)`` for a colour table; classes without a colour get one."""
    palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2",
        "#7f7f7f", "#bcbd22", "#17becf", "#aec7e8", "#ffbb78", "#98df8a", "#ff9896",
    ]
    out: Dict[int, Tuple[str, str]] = {}
    for idx, cls in enumerate(classes):
        colour = cls.colour if cls.colour else palette[idx % len(palette)]
        out[int(cls.value)] = (cls.name, colour[:7])
    return out


def input_valid_mask(arr: np.ndarray, ispec: Any, nodata: Optional[float]
                     ) -> Tuple[np.ndarray, Optional[float]]:
    """
    The valid mask of an input array, and its cloud fraction.

    A pixel is valid when no data band is nodata (the band's ``nodata``, else
    the input's, else the raster's) or NaN, and the quality band, if the
    input has one, is not one of its ``invalid_values``. The cloud fraction
    is the share of all the chip's pixels whose quality value is one of
    ``cloud_values`` (``None`` without ``cloud_values``).

    :param arr: ``(bands, height, width)`` array with all the input's bands.
    :param ispec: The :class:`~rsgispy.ml.chips.InputSpec`.
    :param nodata: Nodata value of the array as read.
    :return: ``(valid mask (height, width), cloud fraction)``.
    """
    valid = np.ones(arr.shape[1:], dtype=bool)
    for idx in ispec.data_band_idxs:
        band = arr[idx]
        band_nd = ispec.bands[idx].nodata
        if band_nd is None:
            band_nd = nodata
        if np.issubdtype(band.dtype, np.floating):
            valid &= np.isfinite(band)
        if band_nd is not None and not (isinstance(band_nd, float) and math.isnan(band_nd)):
            valid &= band != band_nd
    cloud_frac: Optional[float] = None
    if ispec.mask is not None:
        qual = arr[ispec.band_names.index(ispec.mask["band"])]
        invalid = ispec.mask.get("invalid_values") or []
        if invalid:
            valid &= ~np.isin(qual, invalid)
        clouds = ispec.mask.get("cloud_values")
        if clouds:
            cloud_frac = float(np.isin(qual, clouds).mean())
    return valid, cloud_frac
