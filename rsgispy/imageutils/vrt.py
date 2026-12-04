# pylint: disable=too-many-lines
"""
GDAL VRT generation utilities (stacking, mosaicking, band subsetting)
for :mod:`rsgispy.imageutils`.
"""

from dataclasses import dataclass
import math
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import xml.etree.ElementTree as ET

import numpy as np
import rasterio
import rasterio.crs
from rasterio.enums import ColorInterp, Resampling
from rasterio.errors import RasterioIOError
from rasterio.transform import Affine

try:  # rasterio's parser for paths such as 's3://...' or 'zip://...'
    from rasterio._path import _parse_path
except ImportError:  # pragma: no cover
    _parse_path = None

import rsgispy
from rsgispy import get_gdal_datatype_name as _gdal_typename
from rsgispy.imageprocess import (
    normalise_creation_options as _normalise_creation_options,
    parse_epsg_crs as _parse_epsg_crs,
)
from rsgispy.tools.files import ensure_parent_dir

__all__ = [
    "create_stack_images_vrt",
    "create_mosaic_images_vrt",
    "create_vrt_band_subset",
]

#: Resampling names GDAL can use when it reads a VRT source. For any other
#: name GDAL only logs a warning when the VRT is read and uses nearest neighbour.
_VRT_SOURCE_RESAMPLING = frozenset(
    "near nearest bilinear cubic cubicspline lanczos average rms mode gauss".split()
)

#: GDAL names of the colour interpretations ``name.capitalize()`` gets wrong.
_GDAL_COLOR_INTERP_NAMES = {
    "Y": "YCbCr_Y",
    "Cb": "YCbCr_Cb",
    "Cr": "YCbCr_Cr",
    "other_ir": "OtherIR",
}


def _resampling_to_vrt_name(
    interp_method: Union[int, str, Resampling],
) -> str:
    """
    Convert an interpolation method to a GDAL VRT ``resampling`` attribute string.
    """
    if isinstance(interp_method, str):
        norm = interp_method.strip().lower().replace("_", "")
        aliases = {
            "median": "med",
            "nearestneighbour": "nearest",
            "nearestneighbor": "nearest",
        }
        return aliases.get(norm, norm)
    resamp = rsgispy.get_rasterio_interp_type(interp_method)
    if resamp == Resampling.nearest:
        return "nearest"
    return resamp.name.replace("_", "")


def _vrt_source_resampling(interp_method: Union[int, str, Resampling]) -> str:
    """
    Return the VRT source ``resampling`` name for ``interp_method``, raising an
    error for a method GDAL cannot use when it reads VRT sources.
    """
    resamp_name = _resampling_to_vrt_name(interp_method)
    if resamp_name not in _VRT_SOURCE_RESAMPLING:
        raise rsgispy.RSGISPyException(
            f"Interpolation method '{resamp_name}' cannot be used for a VRT. "
            f"Choose from: {', '.join(sorted(_VRT_SOURCE_RESAMPLING))}."
        )
    return resamp_name


@dataclass(frozen=True)
class _VrtSrcInfo:
    """
    The metadata of an input image that a VRT needs. The image is closed once
    this has been read, so VRTs of thousands of images stay within the
    operating system's limit on open files.
    """

    # pylint: disable=too-many-instance-attributes
    name: str
    gdal_path: str
    width: int
    height: int
    count: int
    transform: Affine
    crs: Optional[rasterio.crs.CRS]
    dtypes: Tuple[str, ...]
    block_shapes: Tuple[Tuple[int, int], ...]
    nodatavals: Tuple[Optional[float], ...]
    descriptions: Tuple[Optional[str], ...]
    colorinterp: Tuple[ColorInterp, ...]
    colormaps: Mapping[int, Mapping[int, Tuple[int, ...]]]
    scales: Tuple[float, ...]
    offsets: Tuple[float, ...]
    units: Tuple[Optional[str], ...]

    @property
    def georeferenced(self) -> bool:
        """Whether the image has a geotransform (rasterio gives the identity if not)."""
        return not self.transform.is_identity

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        """``(left, bottom, right, top)`` of a north-up image."""
        trans = self.transform
        return (
            trans.c,
            trans.f + trans.e * self.height,
            trans.c + trans.a * self.width,
            trans.f,
        )


def _to_gdal_path(img_path: Union[str, "os.PathLike[str]"]) -> str:
    """
    Return the path GDAL opens for ``img_path``: rasterio's URL forms, such as
    ``s3://`` or ``zip://``, become ``/vsi`` paths; other paths are unchanged.
    """
    path = os.fspath(img_path)
    if _parse_path is None:
        return path
    return _parse_path(path).as_vsi()


def _read_vrt_src_info(img_path: Union[str, "os.PathLike[str]"]) -> _VrtSrcInfo:
    """
    Open ``img_path`` (a local file, a GDAL ``/vsi`` path or a URL rasterio
    accepts), read the metadata a VRT needs and close it again.
    """
    path = os.fspath(img_path)
    gdal_path = _to_gdal_path(path)
    if not gdal_path.startswith("/vsi") and not os.path.exists(gdal_path):
        raise rsgispy.RSGISPyException(
            f"Input image file does not exist: '{path}'."
        )
    try:
        with rasterio.open(path, "r") as ds:
            colorinterp = tuple(ds.colorinterp)
            colormaps = {}
            for b_idx, c_interp in enumerate(colorinterp, start=1):
                if c_interp == ColorInterp.palette:
                    try:
                        colormaps[b_idx] = ds.colormap(b_idx)
                    except ValueError:  # a palette band without a colour table
                        pass
            return _VrtSrcInfo(
                name=path,
                gdal_path=gdal_path,
                width=ds.width,
                height=ds.height,
                count=ds.count,
                transform=ds.transform,
                crs=ds.crs,
                dtypes=tuple(ds.dtypes),
                block_shapes=tuple(tuple(shp) for shp in ds.block_shapes),
                nodatavals=tuple(ds.nodatavals),
                descriptions=tuple(ds.descriptions),
                colorinterp=colorinterp,
                colormaps=colormaps,
                scales=tuple(ds.scales),
                offsets=tuple(ds.offsets),
                units=tuple(ds.units),
            )
    except RasterioIOError as err:
        raise rsgispy.RSGISPyException(
            f"Could not open input image '{path}': {err}"
        ) from err


def _read_vrt_src_infos(
    input_imgs: Sequence[Union[str, "os.PathLike[str]"]],
) -> List[_VrtSrcInfo]:
    """
    Read the VRT metadata of each image in ``input_imgs``, one at a time.
    """
    if isinstance(input_imgs, (str, os.PathLike)):
        raise rsgispy.RSGISPyException(
            "input_imgs must be a sequence of image paths, not a single path."
        )
    if not input_imgs:
        raise rsgispy.RSGISPyException(
            "input_imgs must contain at least one image path."
        )
    return [_read_vrt_src_info(img_path) for img_path in input_imgs]


def _check_north_up(src: _VrtSrcInfo) -> None:
    """
    Raise an error for an image that a VRT mosaic or stack cannot place, as
    ``gdalbuildvrt`` does: one with no geotransform, or one that is rotated or
    not north-up.
    """
    trans = src.transform
    if not src.georeferenced:
        raise rsgispy.RSGISPyException(
            f"Input image '{src.name}' has no geotransform, so it cannot be "
            "placed in a VRT mosaic or stacked with georeferenced images."
        )
    if trans.b != 0 or trans.d != 0 or trans.a <= 0 or trans.e >= 0:
        raise rsgispy.RSGISPyException(
            f"Input image '{src.name}' does not have a north-up geotransform "
            f"{trans.to_gdal()}: VRT mosaics and stacks need north-up images, "
            "as gdalbuildvrt does. Warp the image to a north-up grid first."
        )


def _compute_vrt_grid(
    srcs: Sequence[_VrtSrcInfo],
    resolution: str = "average",
    vrt_extent: Optional[Tuple[float, float, float, float]] = None,
    vrt_out_res_x: Optional[float] = None,
    vrt_out_res_y: Optional[float] = None,
    align_out_pxls: bool = False,
    allow_proj_diff: bool = False,
) -> Tuple[int, int, Affine, Optional[rasterio.crs.CRS]]:
    """
    Calculate the VRT output dimensions, affine transform, and CRS from the
    input images, which must be north-up and georeferenced.
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    if not srcs:
        raise rsgispy.RSGISPyException(
            "At least one input image must be provided to create a VRT."
        )

    if (vrt_out_res_x is None) != (vrt_out_res_y is None):
        raise rsgispy.RSGISPyException(
            "The X and Y resolution cannot be defined independently."
        )

    for src in srcs:
        _check_north_up(src)

    ref_crs = srcs[0].crs
    if not allow_proj_diff:
        for src in srcs[1:]:
            if src.crs != ref_crs:
                raise rsgispy.RSGISPyException(
                    f"Input dataset '{src.name}' projection ({src.crs}) does not match "
                    f"reference projection ({ref_crs}). Set allow_proj_diff=True to override."
                )

    x_res_list = [src.transform.a for src in srcs]
    y_res_list = [-src.transform.e for src in srcs]

    res_mode = resolution.strip().lower()
    if vrt_out_res_x is not None and vrt_out_res_y is not None:
        res_x = abs(float(vrt_out_res_x))
        res_y = abs(float(vrt_out_res_y))
        if not all(math.isfinite(res) and res > 0 for res in (res_x, res_y)):
            raise rsgispy.RSGISPyException(
                "vrt_out_res_x and vrt_out_res_y must be finite and not zero, "
                f"got ({vrt_out_res_x}, {vrt_out_res_y})."
            )
    elif res_mode == "highest":
        res_x = min(x_res_list)
        res_y = min(y_res_list)
    elif res_mode == "lowest":
        res_x = max(x_res_list)
        res_y = max(y_res_list)
    elif res_mode == "average":
        res_x = sum(x_res_list) / len(x_res_list)
        res_y = sum(y_res_list) / len(y_res_list)
    elif res_mode == "user":
        raise rsgispy.RSGISPyException(
            "resolution='user' requires vrt_out_res_x and vrt_out_res_y to be specified."
        )
    else:
        raise rsgispy.RSGISPyException(
            f"Unsupported resolution mode '{resolution}'. Choose from "
            "'average', 'highest', 'lowest', or 'user'."
        )

    if vrt_extent is not None:
        if isinstance(vrt_extent, rsgispy.BBox):
            min_x, min_y, max_x, max_y = vrt_extent.as_geo()
        else:
            if len(vrt_extent) < 4:
                raise rsgispy.RSGISPyException(
                    "vrt_extent must contain 4 values: (min_x, min_y, max_x, max_y)."
                )
            min_x, min_y, max_x, max_y = (float(v) for v in vrt_extent[:4])
        if not (
            all(math.isfinite(v) for v in (min_x, min_y, max_x, max_y))
            and min_x < max_x
            and min_y < max_y
        ):
            raise rsgispy.RSGISPyException(
                "vrt_extent must be (min_x, min_y, max_x, max_y) with min < max, "
                f"got ({min_x}, {min_y}, {max_x}, {max_y})."
            )
    else:
        all_bounds = [src.bounds for src in srcs]
        min_x = min(bnds[0] for bnds in all_bounds)
        min_y = min(bnds[1] for bnds in all_bounds)
        max_x = max(bnds[2] for bnds in all_bounds)
        max_y = max(bnds[3] for bnds in all_bounds)

    if align_out_pxls:
        min_x = math.floor(min_x / res_x) * res_x
        min_y = math.floor(min_y / res_y) * res_y
        max_x = math.ceil(max_x / res_x) * res_x
        max_y = math.ceil(max_y / res_y) * res_y

    width = max(1, int(round((max_x - min_x) / res_x)))
    height = max(1, int(round((max_y - min_y) / res_y)))
    transform = Affine(res_x, 0.0, min_x, 0.0, -res_y, max_y)
    return width, height, transform, ref_crs


def _ungeoref_vrt_grid(
    srcs: Sequence[_VrtSrcInfo], regrid: bool
) -> Tuple[int, int, Affine, Optional[rasterio.crs.CRS]]:
    """
    Return the grid of a VRT stack of ungeoreferenced images. Without a
    position to align them by they must all be the same size, as for
    ``gdalbuildvrt -separate``.
    """
    if regrid:
        raise rsgispy.RSGISPyException(
            "vrt_extent, vrt_out_res_x/vrt_out_res_y and align_out_pxls need "
            "georeferenced input images."
        )
    sizes = sorted({(src.width, src.height) for src in srcs})
    if len(sizes) > 1:
        raise rsgispy.RSGISPyException(
            "Ungeoreferenced images can only be stacked if they are all the same "
            f"size; got (width, height) sizes {sizes}."
        )
    return srcs[0].width, srcs[0].height, Affine.identity(), srcs[0].crs


def _format_vrt_source_path(
    input_img: str, out_vrt_file: str, write_abs_path: bool
) -> Tuple[str, str]:
    """
    Return ``(source_filename_text, relativeToVRT_attr)`` for a VRT source.
    GDAL virtual file system paths (``/vsi...``) are written as they are.
    Relative paths use ``/`` on every platform, which GDAL also reads on
    Windows, so a VRT and its images can be moved between systems.
    """
    if input_img.startswith("/vsi"):
        return input_img, "0"
    abs_in = os.path.abspath(input_img)
    if write_abs_path:
        return abs_in, "0"
    vrt_dir = os.path.dirname(os.path.abspath(out_vrt_file))
    try:
        rel_path = os.path.relpath(abs_in, vrt_dir)
    except ValueError:  # e.g. the image is on another Windows drive
        return abs_in, "0"
    return rel_path.replace(os.sep, "/"), "1"


def _format_vrt_nodata(val: Any) -> str:
    """
    Format a no-data value exactly for VRT XML text.

    Whole numbers within the 64-bit integer range are written as integers,
    because GDAL reads the ``NoDataValue`` of Int64/UInt64 bands as an integer,
    stopping at a decimal point or exponent. Other values use the shortest
    text that reads back as the same float.
    """
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    fval = float(val)
    if math.isnan(fval):
        return "nan"
    if fval.is_integer() and abs(fval) <= 2**64:
        return str(int(fval))
    return repr(fval)


def _append_complex_source(
    band_elem: ET.Element,
    src: _VrtSrcInfo,
    src_band: int,
    src_path: str,
    rel_attr: str,
    vrt_transform: Affine,
    resampling_str: str = "nearest",
    src_nodata: Optional[float] = None,
    scale_offset: Optional[float] = None,
    scale_ratio: Optional[float] = None,
) -> None:
    """
    Append a ``<ComplexSource>`` element to a ``<VRTRasterBand>`` element.
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    cs_elem = ET.SubElement(band_elem, "ComplexSource")
    if resampling_str and resampling_str != "nearest":
        cs_elem.attrib["resampling"] = resampling_str

    sf_elem = ET.SubElement(cs_elem, "SourceFilename")
    sf_elem.attrib["relativeToVRT"] = rel_attr
    sf_elem.text = src_path

    sb_elem = ET.SubElement(cs_elem, "SourceBand")
    sb_elem.text = str(src_band)

    dtype_str = _gdal_typename(src.dtypes[src_band - 1])
    block_y, block_x = (
        src.block_shapes[src_band - 1]
        if src.block_shapes and len(src.block_shapes) >= src_band
        else (src.height, src.width)
    )
    sp_elem = ET.SubElement(cs_elem, "SourceProperties")
    sp_elem.attrib["RasterXSize"] = str(src.width)
    sp_elem.attrib["RasterYSize"] = str(src.height)
    sp_elem.attrib["DataType"] = dtype_str
    sp_elem.attrib["BlockXSize"] = str(block_x)
    sp_elem.attrib["BlockYSize"] = str(block_y)

    src_rect = ET.SubElement(cs_elem, "SrcRect")
    src_rect.attrib["xOff"] = "0"
    src_rect.attrib["yOff"] = "0"
    src_rect.attrib["xSize"] = str(src.width)
    src_rect.attrib["ySize"] = str(src.height)

    # Adding 0.0 turns a negative zero into 0 (else written as "-0").
    dst_x_off = (src.transform.c - vrt_transform.c) / vrt_transform.a + 0.0
    dst_y_off = (src.transform.f - vrt_transform.f) / vrt_transform.e + 0.0
    dst_x_size = (src.width * abs(src.transform.a)) / abs(vrt_transform.a)
    dst_y_size = (src.height * abs(src.transform.e)) / abs(vrt_transform.e)

    dst_rect = ET.SubElement(cs_elem, "DstRect")
    dst_rect.attrib["xOff"] = f"{float(dst_x_off):.17g}"
    dst_rect.attrib["yOff"] = f"{float(dst_y_off):.17g}"
    dst_rect.attrib["xSize"] = f"{float(dst_x_size):.17g}"
    dst_rect.attrib["ySize"] = f"{float(dst_y_size):.17g}"

    if src_nodata is not None:
        nd_elem = ET.SubElement(cs_elem, "NODATA")
        nd_elem.text = _format_vrt_nodata(src_nodata)

    if scale_offset is not None:
        so_elem = ET.SubElement(cs_elem, "ScaleOffset")
        so_elem.text = f"{float(scale_offset):.17g}"
    if scale_ratio is not None:
        sr_elem = ET.SubElement(cs_elem, "ScaleRatio")
        sr_elem.text = f"{float(scale_ratio):.17g}"


def _append_vrt_srs(vrt_root: ET.Element, crs: rasterio.crs.CRS) -> None:
    """
    Append an ``<SRS>`` element holding ``crs`` as WKT to a ``<VRTDataset>``.

    No ``dataAxisToSRSAxisMapping`` attribute is written, so GDAL applies the
    traditional GIS axis order (x = easting/longitude), which is how the
    ``<GeoTransform>`` is written. A fixed ``"1,2"`` mapping is wrong for CRSs
    whose authority axis order is latitude/longitude or northing/easting
    (e.g., EPSG:4326, EPSG:3035): GDAL swaps the axes, so warping the VRT
    finds the data in the wrong place and returns only fill values.
    """
    srs_elem = ET.SubElement(vrt_root, "SRS")
    srs_elem.text = crs.to_wkt()


def _new_vrt_root(
    width: int,
    height: int,
    transform: Affine,
    crs: Optional[rasterio.crs.CRS],
) -> ET.Element:
    """
    Create a ``<VRTDataset>`` element with its SRS and, unless the grid is
    ungeoreferenced (the identity transform), its geotransform.
    """
    vrt_root = ET.Element(
        "VRTDataset",
        attrib={"rasterXSize": str(width), "rasterYSize": str(height)},
    )
    if crs is not None:
        _append_vrt_srs(vrt_root, crs)
    if not transform.is_identity:
        gt_elem = ET.SubElement(vrt_root, "GeoTransform")
        gt_elem.text = ", ".join(f"{v:.16e}" for v in transform.to_gdal())
    return vrt_root


def _apply_vrt_band_creation_opts(
    band_elem: ET.Element,
    creation_opts: Optional[Dict[str, Any]],
) -> None:
    """
    Apply VRT band creation options (such as ``BLOCKXSIZE`` and ``BLOCKYSIZE``)
    to a ``<VRTRasterBand>`` element.
    """
    if not creation_opts:
        return
    for key, val in creation_opts.items():
        key_up = str(key).upper()
        if key_up == "BLOCKXSIZE":
            band_elem.attrib["blockXSize"] = str(val)
        elif key_up == "BLOCKYSIZE":
            band_elem.attrib["blockYSize"] = str(val)


def _append_vrt_band(
    vrt_root: ET.Element,
    band_idx: int,
    dtype: str,
    creation_opts: Optional[Dict[str, Any]],
    desc: Optional[str] = None,
    nodata: Optional[float] = None,
    hide_nodata: bool = False,
    derived: bool = False,
) -> ET.Element:
    """
    Append a ``<VRTRasterBand>`` with its description and no-data value
    (``derived`` makes it a ``VRTDerivedRasterBand`` for a pixel function).
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    band_attrib = {"dataType": _gdal_typename(dtype), "band": str(band_idx)}
    if derived:
        band_attrib["subClass"] = "VRTDerivedRasterBand"
    band_elem = ET.SubElement(vrt_root, "VRTRasterBand", attrib=band_attrib)
    _apply_vrt_band_creation_opts(band_elem, creation_opts)
    if desc:
        ET.SubElement(band_elem, "Description").text = str(desc)
    if nodata is not None:
        ET.SubElement(band_elem, "NoDataValue").text = _format_vrt_nodata(nodata)
    if hide_nodata:
        ET.SubElement(band_elem, "HideNoDataValue").text = "1"
    return band_elem


def _append_band_colour(
    band_elem: ET.Element,
    src: _VrtSrcInfo,
    src_band: int,
    palette_only: bool = False,
) -> None:
    """
    Copy the colour interpretation and any colour table of band ``src_band``
    of ``src`` to a VRT band (with ``palette_only``, only if it has a colour
    table).
    """
    c_interp = (
        src.colorinterp[src_band - 1]
        if len(src.colorinterp) >= src_band
        else ColorInterp.undefined
    )
    colormap = src.colormaps.get(src_band)
    if c_interp == ColorInterp.undefined or (palette_only and not colormap):
        return
    ET.SubElement(band_elem, "ColorInterp").text = _GDAL_COLOR_INTERP_NAMES.get(
        c_interp.name, c_interp.name.capitalize()
    )
    if colormap:
        ct_elem = ET.SubElement(band_elem, "ColorTable")
        for idx in range(max(colormap) + 1):
            rgba = colormap.get(idx, (0, 0, 0, 0))
            ET.SubElement(
                ct_elem,
                "Entry",
                attrib={f"c{i}": str(int(v)) for i, v in enumerate(rgba, start=1)},
            )


def _append_band_scaling(
    band_elem: ET.Element, sources: Sequence[Tuple[_VrtSrcInfo, int]]
) -> None:
    """
    Copy the units, offset and scale of the source bands ``sources`` (pairs
    of an image and a 1-based band number) to a VRT band, as GDAL writes
    them: no empty unit, offset of 0 or scale of 1. The unit is written only
    if every source has it, and the offset and scale only if every source
    has the same pair, so that they hold for every pixel of the band.
    """
    units = {src.units[b_idx - 1] or None for src, b_idx in sources}
    scalings = {
        (float(src.offsets[b_idx - 1]), float(src.scales[b_idx - 1]))
        for src, b_idx in sources
    }
    unit = units.pop() if len(units) == 1 else None
    offset, scale = scalings.pop() if len(scalings) == 1 else (0.0, 1.0)
    if unit:
        ET.SubElement(band_elem, "UnitType").text = str(unit)
    if offset != 0.0:
        ET.SubElement(band_elem, "Offset").text = repr(offset)
    if scale != 1.0:
        ET.SubElement(band_elem, "Scale").text = repr(scale)


def _write_vrt_xml(vrt_root: ET.Element, out_vrt_file: str) -> None:
    """
    Indent and write a ``<VRTDataset>`` XML tree to ``out_vrt_file``, creating
    its directory if needed.
    """
    out_vrt_file = ensure_parent_dir(out_vrt_file)
    ET.indent(vrt_root, space="  ")
    xml_bytes = ET.tostring(vrt_root, encoding="utf-8", xml_declaration=False)
    with open(out_vrt_file, "wb") as out_f:
        out_f.write(xml_bytes)
        out_f.write(b"\n")


def create_stack_images_vrt(
    input_imgs: Sequence[str],
    out_vrt_file: str,
    vrt_extent: Optional[Tuple[float, float, float, float]] = None,
    vrt_out_res_x: Optional[float] = None,
    vrt_out_res_y: Optional[float] = None,
    resolution: str = "average",
    interp_method: Union[int, str, Resampling] = rsgispy.INTERP_NEAREST_NEIGHBOUR,
    align_out_pxls: bool = False,
    src_nodata: Optional[float] = None,
    vrt_nodata: Optional[float] = None,
    hide_nodata: bool = False,
    allow_proj_diff: bool = False,
    out_epsg: Optional[int] = None,
    write_abs_path: bool = False,
    band_names: Optional[Sequence[str]] = None,
    options: Optional[Union[Sequence[str], Mapping[str, Any]]] = None,
) -> None:
    """
    Create a GDAL VRT file by stacking bands from a sequence of input images into
    a multi-band VRT dataset using ``rasterio`` to inspect image metadata.

    The images must be north-up and georeferenced (as for ``gdalbuildvrt``), or
    all ungeoreferenced and the same size. A band with a colour table keeps it.
    Each band keeps its scale, offset and units (``gdalbuildvrt -separate``
    keeps the scale and offset).

    :param input_imgs: Sequence of input image paths: local files, GDAL virtual
                       file system paths (e.g., ``/vsis3/bucket/key.tif``) or
                       URLs rasterio accepts (e.g., ``s3://bucket/key.tif``).
    :param out_vrt_file: Output file path for the generated VRT.
    :param vrt_extent: Optional extent ``(minX, minY, maxX, maxY)`` for the VRT image.
    :param vrt_out_res_x: Optional X resolution of the output VRT.
    :param vrt_out_res_y: Optional Y resolution of the output VRT.
    :param resolution: Resolution strategy when ``vrt_out_res_x``/``y`` are not set:
                       ``'average'``, ``'highest'``, ``'lowest'``, or ``'user'``
                       (Default = ``'average'``).
    :param interp_method: Interpolation method ``rsgispy.INTERP_*`` or
                          ``rasterio.enums.Resampling`` used when a source is
                          resampled: nearest neighbour, bilinear, cubic, cubic
                          spline, Lanczos, average, mode, RMS or Gauss
                          (Default = INTERP_NEAREST_NEIGHBOUR).
    :param align_out_pxls: Whether to align output bounds to multiples of the output
                           pixel resolution (Default = False).
    :param src_nodata: Optional override for source image no-data values.
    :param vrt_nodata: Optional override for VRT band-level no-data values.
    :param hide_nodata: Whether to hide the no-data value on VRT bands (Default = False).
    :param allow_proj_diff: Whether to allow input images with differing projections
                            without raising an error (Default = False).
    :param out_epsg: Optional EPSG code to assign as the output VRT projection.
    :param write_abs_path: Whether to write absolute paths to source images in the VRT
                           rather than relative paths (Default = False). GDAL
                           virtual file system paths are always written as given.
    :param band_names: Optional sequence of band descriptions for the output stacked bands.
    :param options: Optional VRT creation options
                    (e.g., ``{'BLOCKXSIZE': 256, 'BLOCKYSIZE': 256}``).

    .. code:: python

        import rsgispy.imageutils.vrt
        rsgispy.imageutils.vrt.create_stack_images_vrt(
            ["band1.tif", "band2.tif", "band3.tif"], "stack.vrt"
        )
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    resampling_str = _vrt_source_resampling(interp_method)
    creation_opts = _normalise_creation_options(options)
    srcs = _read_vrt_src_infos(input_imgs)

    if any(src.georeferenced for src in srcs):
        width, height, transform, ref_crs = _compute_vrt_grid(
            srcs=srcs,
            resolution=resolution,
            vrt_extent=vrt_extent,
            vrt_out_res_x=vrt_out_res_x,
            vrt_out_res_y=vrt_out_res_y,
            align_out_pxls=align_out_pxls,
            allow_proj_diff=allow_proj_diff,
        )
    else:
        regrid = (
            vrt_extent is not None
            or vrt_out_res_x is not None
            or vrt_out_res_y is not None
            or align_out_pxls
        )
        width, height, transform, ref_crs = _ungeoref_vrt_grid(srcs, regrid)

    out_crs = _parse_epsg_crs(out_epsg) if out_epsg is not None else ref_crs
    vrt_root = _new_vrt_root(width, height, transform, out_crs)

    out_band_idx = 1
    for src in srcs:
        src_path, rel_attr = _format_vrt_source_path(
            src.gdal_path, out_vrt_file, write_abs_path
        )
        for b_idx in range(1, src.count + 1):
            desc = (
                band_names[out_band_idx - 1]
                if band_names and len(band_names) >= out_band_idx
                else src.descriptions[b_idx - 1]
            )
            eff_src_nd = (
                src_nodata if src_nodata is not None else src.nodatavals[b_idx - 1]
            )
            eff_vrt_nd = vrt_nodata if vrt_nodata is not None else eff_src_nd
            band_elem = _append_vrt_band(
                vrt_root,
                out_band_idx,
                src.dtypes[b_idx - 1],
                creation_opts,
                desc=desc,
                nodata=eff_vrt_nd,
                hide_nodata=hide_nodata,
            )
            _append_band_scaling(band_elem, [(src, b_idx)])
            _append_band_colour(band_elem, src, b_idx, palette_only=True)
            _append_complex_source(
                band_elem=band_elem,
                src=src,
                src_band=b_idx,
                src_path=src_path,
                rel_attr=rel_attr,
                vrt_transform=transform,
                resampling_str=resampling_str,
                src_nodata=eff_src_nd,
            )
            out_band_idx += 1

    _write_vrt_xml(vrt_root, out_vrt_file)


def create_mosaic_images_vrt(
    input_imgs: Sequence[str],
    out_vrt_file: str,
    vrt_extent: Optional[Tuple[float, float, float, float]] = None,
    vrt_out_res_x: Optional[float] = None,
    vrt_out_res_y: Optional[float] = None,
    interp_method: Union[int, str, Resampling] = rsgispy.INTERP_NEAREST_NEIGHBOUR,
    align_out_pxls: bool = False,
    resolution: str = "average",
    src_nodata: Optional[float] = None,
    vrt_nodata: Optional[float] = None,
    hide_nodata: bool = False,
    add_alpha: bool = False,
    band_list: Optional[Sequence[int]] = None,
    allow_proj_diff: bool = False,
    out_epsg: Optional[int] = None,
    write_abs_path: bool = False,
    pixel_function: Optional[str] = None,
    pixel_function_args: Optional[Mapping[str, Any]] = None,
    options: Optional[Union[Sequence[str], Mapping[str, Any]]] = None,
) -> None:
    """
    Create a GDAL VRT file by mosaicking a sequence of input images using ``rasterio``
    to inspect image metadata.

    The images must be north-up and georeferenced, as for ``gdalbuildvrt``.
    Where they overlap, later images are drawn over earlier ones (unless
    ``pixel_function`` combines them). Each output band has the smallest data
    type that holds that band of every image (e.g., ``uint8`` and ``float32``
    give ``float32``), and the colour interpretation and any colour table of
    the first image. It has the images' scale and offset if they all have the
    same pair, as with ``gdalbuildvrt``, and their unit if they all have the
    same. If the scales or offsets differ, it has neither, and every image is
    still drawn (``gdalbuildvrt`` leaves out the images that differ from the
    first).

    :param input_imgs: Sequence of input image paths: local files, GDAL virtual
                       file system paths (e.g., ``/vsis3/bucket/key.tif``) or
                       URLs rasterio accepts (e.g., ``s3://bucket/key.tif``).
    :param out_vrt_file: Output file path for the generated VRT.
    :param vrt_extent: Optional extent ``(minX, minY, maxX, maxY)`` for the VRT image.
    :param vrt_out_res_x: Optional X resolution of the output VRT.
    :param vrt_out_res_y: Optional Y resolution of the output VRT.
    :param interp_method: Interpolation method ``rsgispy.INTERP_*`` or
                          ``rasterio.enums.Resampling`` used when a source is
                          resampled: nearest neighbour, bilinear, cubic, cubic
                          spline, Lanczos, average, mode, RMS or Gauss
                          (Default = INTERP_NEAREST_NEIGHBOUR).
    :param align_out_pxls: Whether to align output bounds to multiples of the output
                           pixel resolution (Default = False).
    :param resolution: Resolution strategy when ``vrt_out_res_x``/``y`` are not set:
                       ``'average'``, ``'highest'``, ``'lowest'``, or ``'user'``
                       (Default = ``'average'``).
    :param src_nodata: Optional override for source image no-data values.
    :param vrt_nodata: Optional override for VRT band-level no-data values.
    :param hide_nodata: Whether to hide the no-data value on VRT bands (Default = False).
    :param add_alpha: Whether to add an alpha mask band to the output VRT (Default = False).
    :param band_list: Optional 1-based band numbers from the input images to include
                      in the mosaic.
    :param allow_proj_diff: Whether to allow input images with differing projections
                            without raising an error (Default = False).
    :param out_epsg: Optional EPSG code to assign as the output VRT projection.
    :param write_abs_path: Whether to write absolute paths to source images in the VRT
                           rather than relative paths (Default = False). GDAL
                           virtual file system paths are always written as given.
    :param pixel_function: Optional GDAL built-in pixel function name (e.g., ``'max'``,
                           ``'min'``, ``'mean'``, ``'median'``, ``'mode'``, ``'sum'``)
                           for combining overlapping pixels.
    :param pixel_function_args: Optional dictionary of arguments for ``pixel_function``.
    :param options: Optional VRT creation options
                    (e.g., ``{'BLOCKXSIZE': 256, 'BLOCKYSIZE': 256}``).

    .. code:: python

        import rsgispy.imageutils.vrt
        rsgispy.imageutils.vrt.create_mosaic_images_vrt(
            ["tile1.tif", "tile2.tif"], "mosaic.vrt"
        )
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    # pylint: disable=too-many-locals,too-many-branches
    resampling_str = _vrt_source_resampling(interp_method)
    creation_opts = _normalise_creation_options(options)
    srcs = _read_vrt_src_infos(input_imgs)
    width, height, transform, ref_crs = _compute_vrt_grid(
        srcs=srcs,
        resolution=resolution,
        vrt_extent=vrt_extent,
        vrt_out_res_x=vrt_out_res_x,
        vrt_out_res_y=vrt_out_res_y,
        align_out_pxls=align_out_pxls,
        allow_proj_diff=allow_proj_diff,
    )

    ref_src = srcs[0]
    if band_list is not None:
        selected_bands = [int(b) for b in band_list]
        if not selected_bands:
            raise rsgispy.RSGISPyException(
                "band_list must contain at least one 1-based band index."
            )
    else:
        selected_bands = list(range(1, ref_src.count + 1))

    for src in srcs:
        for b_idx in selected_bands:
            if b_idx < 1 or b_idx > src.count:
                raise rsgispy.RSGISPyException(
                    f"Band {b_idx} is out of range for image '{src.name}' "
                    f"with {src.count} band(s)."
                )

    out_crs = _parse_epsg_crs(out_epsg) if out_epsg is not None else ref_crs
    vrt_root = _new_vrt_root(width, height, transform, out_crs)
    src_paths = [
        _format_vrt_source_path(src.gdal_path, out_vrt_file, write_abs_path)
        for src in srcs
    ]

    for out_band_idx, src_b_idx in enumerate(selected_bands, start=1):
        eff_ref_nd = (
            src_nodata
            if src_nodata is not None
            else ref_src.nodatavals[src_b_idx - 1]
        )
        band_elem = _append_vrt_band(
            vrt_root,
            out_band_idx,
            np.result_type(*(src.dtypes[src_b_idx - 1] for src in srcs)).name,
            creation_opts,
            desc=ref_src.descriptions[src_b_idx - 1],
            nodata=vrt_nodata if vrt_nodata is not None else eff_ref_nd,
            hide_nodata=hide_nodata,
            derived=bool(pixel_function),
        )
        _append_band_scaling(band_elem, [(src, src_b_idx) for src in srcs])
        _append_band_colour(band_elem, ref_src, src_b_idx)

        for src, (src_path, rel_attr) in zip(srcs, src_paths):
            _append_complex_source(
                band_elem=band_elem,
                src=src,
                src_band=src_b_idx,
                src_path=src_path,
                rel_attr=rel_attr,
                vrt_transform=transform,
                resampling_str=resampling_str,
                src_nodata=(
                    src_nodata
                    if src_nodata is not None
                    else src.nodatavals[src_b_idx - 1]
                ),
            )

        if pixel_function:
            pf_elem = ET.SubElement(band_elem, "PixelFunctionType")
            pf_elem.text = str(pixel_function)
            if pixel_function_args:
                pfa_elem = ET.SubElement(band_elem, "PixelFunctionArguments")
                for arg_k, arg_v in pixel_function_args.items():
                    pfa_elem.attrib[str(arg_k)] = str(arg_v)
            skip_elem = ET.SubElement(band_elem, "SkipNonContributingSources")
            skip_elem.text = "true"

    if add_alpha:
        alpha_elem = _append_vrt_band(
            vrt_root, len(selected_bands) + 1, "uint8", creation_opts
        )
        ET.SubElement(alpha_elem, "ColorInterp").text = "Alpha"
        for src, (src_path, rel_attr) in zip(srcs, src_paths):
            _append_complex_source(
                band_elem=alpha_elem,
                src=src,
                src_band=1,
                src_path=src_path,
                rel_attr=rel_attr,
                vrt_transform=transform,
                resampling_str=resampling_str,
                scale_offset=255.0,
                scale_ratio=0.0,
            )

    _write_vrt_xml(vrt_root, out_vrt_file)


def create_vrt_band_subset(
    input_img: str,
    out_vrt_img: str,
    img_bands: Sequence[int],
    vrt_extent: Optional[Tuple[float, float, float, float]] = None,
    vrt_out_res_x: Optional[float] = None,
    vrt_out_res_y: Optional[float] = None,
    interp_method: Union[int, str, Resampling] = rsgispy.INTERP_NEAREST_NEIGHBOUR,
    align_out_pxls: bool = False,
    src_nodata: Optional[float] = None,
    vrt_nodata: Optional[float] = None,
    hide_nodata: bool = False,
    out_epsg: Optional[int] = None,
    write_abs_path: bool = True,
    band_names: Optional[Sequence[str]] = None,
    options: Optional[Union[Sequence[str], Mapping[str, Any]]] = None,
) -> None:
    """
    Create a GDAL VRT for ``input_img`` containing only the bands specified in
    ``img_bands`` (in the order provided), using ``rasterio`` to inspect image metadata.

    Unless ``vrt_extent``, ``vrt_out_res_x``/``vrt_out_res_y`` or
    ``align_out_pxls`` is given, the VRT keeps the image's own grid, so rotated
    and ungeoreferenced images can be subset too.

    Each VRT band keeps the scale, offset and units of its source band, as
    ``gdal_translate -of VRT`` does.

    :param input_img: Path to the input image: a local file, a GDAL virtual
                      file system path (e.g., ``/vsis3/bucket/key.tif``) or a
                      URL rasterio accepts (e.g., ``s3://bucket/key.tif``).
    :param out_vrt_img: Path to the output VRT file.
    :param img_bands: Sequence of 1-based band numbers in the order they should appear
                      in the output VRT.
    :param vrt_extent: Optional extent ``(minX, minY, maxX, maxY)`` for the VRT image.
    :param vrt_out_res_x: Optional X resolution of the output VRT.
    :param vrt_out_res_y: Optional Y resolution of the output VRT.
    :param interp_method: Interpolation method ``rsgispy.INTERP_*`` or
                          ``rasterio.enums.Resampling`` used when the image is
                          resampled: nearest neighbour, bilinear, cubic, cubic
                          spline, Lanczos, average, mode, RMS or Gauss
                          (Default = INTERP_NEAREST_NEIGHBOUR).
    :param align_out_pxls: Whether to align output bounds to multiples of the output
                           pixel resolution (Default = False).
    :param src_nodata: Optional override for source image no-data values.
    :param vrt_nodata: Optional override for VRT band-level no-data values.
    :param hide_nodata: Whether to hide the no-data value on VRT bands (Default = False).
    :param out_epsg: Optional EPSG code to assign as the output VRT projection.
    :param write_abs_path: Whether to write the absolute path to ``input_img`` in the VRT
                           (Default = True, matching ``rsgislib``).
    :param band_names: Optional sequence of band descriptions for the output VRT bands.
    :param options: Optional VRT creation options
                    (e.g., ``{'BLOCKXSIZE': 256, 'BLOCKYSIZE': 256}``).

    .. code:: python

        import rsgispy.imageutils.vrt
        rsgispy.imageutils.vrt.create_vrt_band_subset(
            "multi_band.tif", "rgb_subset.vrt", [3, 2, 1]
        )
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    if not img_bands:
        raise rsgispy.RSGISPyException(
            "img_bands must contain at least one 1-based band index."
        )
    resampling_str = _vrt_source_resampling(interp_method)
    creation_opts = _normalise_creation_options(options)
    src = _read_vrt_src_info(input_img)

    for b_idx in img_bands:
        if b_idx < 1 or b_idx > src.count:
            raise rsgispy.RSGISPyException(
                f"Band {b_idx} is out of range for image '{src.name}' "
                f"with {src.count} band(s)."
            )

    if (
        vrt_extent is not None
        or vrt_out_res_x is not None
        or vrt_out_res_y is not None
        or align_out_pxls
    ):
        width, height, transform, ref_crs = _compute_vrt_grid(
            srcs=[src],
            resolution="average",
            vrt_extent=vrt_extent,
            vrt_out_res_x=vrt_out_res_x,
            vrt_out_res_y=vrt_out_res_y,
            align_out_pxls=align_out_pxls,
            allow_proj_diff=True,
        )
    else:
        width, height, transform, ref_crs = (
            src.width,
            src.height,
            src.transform,
            src.crs,
        )

    out_crs = _parse_epsg_crs(out_epsg) if out_epsg is not None else ref_crs
    vrt_root = _new_vrt_root(width, height, transform, out_crs)
    src_path, rel_attr = _format_vrt_source_path(
        src.gdal_path, out_vrt_img, write_abs_path
    )

    for out_band_idx, src_b_idx in enumerate(img_bands, start=1):
        desc = (
            band_names[out_band_idx - 1]
            if band_names and len(band_names) >= out_band_idx
            else src.descriptions[src_b_idx - 1]
        )
        eff_src_nd = (
            src_nodata if src_nodata is not None else src.nodatavals[src_b_idx - 1]
        )
        band_elem = _append_vrt_band(
            vrt_root,
            out_band_idx,
            src.dtypes[src_b_idx - 1],
            creation_opts,
            desc=desc,
            nodata=vrt_nodata if vrt_nodata is not None else eff_src_nd,
            hide_nodata=hide_nodata,
        )
        _append_band_scaling(band_elem, [(src, src_b_idx)])
        _append_band_colour(band_elem, src, src_b_idx)
        _append_complex_source(
            band_elem=band_elem,
            src=src,
            src_band=src_b_idx,
            src_path=src_path,
            rel_attr=rel_attr,
            vrt_transform=transform,
            resampling_str=resampling_str,
            src_nodata=eff_src_nd,
        )

    _write_vrt_xml(vrt_root, out_vrt_img)
