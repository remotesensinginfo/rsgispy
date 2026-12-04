"""
Tests for the VRT functions in ``rsgispy.imageutils.vrt``
(``create_mosaic_images_vrt``, ``create_stack_images_vrt`` and
``create_vrt_band_subset``). The basic options are covered in
``test_imageutils.py``.
"""

import os
import zipfile

import numpy as np
import pytest
import rasterio
from rasterio.enums import ColorInterp, Resampling
from rasterio.transform import Affine, from_origin
from rasterio.warp import reproject

import rsgispy
import rsgispy.imageutils.vrt as iu_vrt

from conftest import write_raster


def _read(path, band=None):
    """Read one band (or all bands) of a raster."""
    with rasterio.open(path) as src:
        return src.read(band) if band else src.read()


def test_vrts_with_lat_lon_crs_warp_to_correct_location(tmp_path):
    """
    VRTs in a CRS with latitude/longitude axis order (EPSG:4326) must keep
    x = longitude, so warping them returns the source data, not only fill values.
    """
    res = 0.01
    # 10x10 tiles at 6.0-6.1E: tile_n covers 0.0-0.1N (value 1),
    # tile_s covers 0.1S-0.0 (value 2)
    tile_n = write_raster(
        tmp_path / "tile_n.tif",
        np.full((10, 10), 1.0, dtype="float32"),
        crs="EPSG:4326",
        transform=from_origin(6.0, 0.1, res, res),
    )
    tile_s = write_raster(
        tmp_path / "tile_s.tif",
        np.full((10, 10), 2.0, dtype="float32"),
        crs="EPSG:4326",
        transform=from_origin(6.0, 0.0, res, res),
    )

    mosaic_vrt = tmp_path / "mosaic.vrt"
    stack_vrt = tmp_path / "stack.vrt"
    subset_vrt = tmp_path / "subset.vrt"
    iu_vrt.create_mosaic_images_vrt([tile_n, tile_s], str(mosaic_vrt))
    iu_vrt.create_stack_images_vrt([tile_n, tile_s], str(stack_vrt))
    iu_vrt.create_vrt_band_subset(tile_n, str(subset_vrt), [1])

    # Warp band 1 of each VRT onto tile_n's grid. The source CRS, and so its
    # axis mapping, is taken from the VRT itself.
    for vrt_path in (mosaic_vrt, stack_vrt, subset_vrt):
        warped = np.zeros((10, 10), dtype="float32")
        with rasterio.open(vrt_path) as src:
            reproject(
                rasterio.band(src, 1),
                warped,
                dst_transform=from_origin(6.0, 0.1, res, res),
                dst_crs="EPSG:4326",
                resampling=Resampling.nearest,
            )
        assert np.all(warped == 1.0), vrt_path.name


@pytest.mark.parametrize(
    "dtype, nodata",
    [
        ("int32", -2147483648.0),
        ("uint32", 4294967295.0),
        ("int64", -9223372036854775808.0),
        ("float32", -3.4028234663852886e38),
    ],
)
def test_vrt_nodata_value_is_written_exactly(tmp_path, dtype, nodata):
    """
    VRT ``NoDataValue`` must keep every digit of the no-data value, so pixels
    holding it are masked (rounding to 6 significant digits broke these values).
    """
    data = np.zeros((4, 4), dtype=dtype)
    data[0, :] = nodata
    img = write_raster(tmp_path / "img.tif", data)

    mosaic_vrt = tmp_path / "mosaic.vrt"
    stack_vrt = tmp_path / "stack.vrt"
    subset_vrt = tmp_path / "subset.vrt"
    iu_vrt.create_mosaic_images_vrt([img], str(mosaic_vrt), vrt_nodata=nodata)
    iu_vrt.create_stack_images_vrt([img], str(stack_vrt), vrt_nodata=nodata)
    iu_vrt.create_vrt_band_subset(img, str(subset_vrt), [1], vrt_nodata=nodata)

    for vrt_path in (mosaic_vrt, stack_vrt, subset_vrt):
        with rasterio.open(vrt_path) as src:
            assert src.nodata == nodata, vrt_path.name
            mask = src.read(1, masked=True).mask
        np.testing.assert_array_equal(mask, data == nodata, err_msg=vrt_path.name)


def test_mosaic_vrt_reads_inputs_one_at_a_time(tmp_path):
    """
    Each input image is closed once its metadata has been read, so a mosaic
    can have more images than the open-file limit allows open at once.
    """
    resource = pytest.importorskip("resource")
    if not os.path.isdir("/dev/fd"):
        pytest.skip("Needs /dev/fd to count the open files.")
    n_tiles = 60
    tiles = [
        write_raster(
            tmp_path / f"t{idx:02d}.tif",
            np.full((4, 4), idx + 1, dtype="uint8"),
            origin=(500000.0 + 40.0 * idx, 5200000.0),
        )
        for idx in range(n_tiles)
    ]
    mosaic_vrt = tmp_path / "mosaic.vrt"

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    n_open = len(os.listdir("/dev/fd"))
    resource.setrlimit(resource.RLIMIT_NOFILE, (n_open + n_tiles // 2, hard))
    try:
        iu_vrt.create_mosaic_images_vrt(tiles, str(mosaic_vrt))
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))

    data = _read(mosaic_vrt, 1)
    assert data.shape == (4, 4 * n_tiles)
    np.testing.assert_array_equal(data[0, ::4], np.arange(1, n_tiles + 1))


def test_vrts_accept_gdal_virtual_file_paths(tmp_path):
    """
    GDAL virtual file system paths and rasterio's URL form of them are written
    to the VRT as the ``/vsi`` path GDAL opens, not checked as local files.
    """
    tile = write_raster(tmp_path / "tile.tif", np.full((4, 4), 7, dtype="uint8"))
    zip_path = tmp_path / "tiles.zip"
    with zipfile.ZipFile(zip_path, "w") as zip_file:
        zip_file.write(tile, "tile.tif")
    vsi_path = f"/vsizip/{zip_path}/tile.tif"
    zip_url = f"zip://{zip_path}!tile.tif"

    mosaic_vrt = tmp_path / "mosaic.vrt"
    stack_vrt = tmp_path / "stack.vrt"
    subset_vrt = tmp_path / "subset.vrt"
    iu_vrt.create_mosaic_images_vrt([vsi_path, zip_url], str(mosaic_vrt))
    iu_vrt.create_stack_images_vrt([vsi_path, zip_url], str(stack_vrt))
    iu_vrt.create_vrt_band_subset(zip_url, str(subset_vrt), [1])

    for vrt_path in (mosaic_vrt, stack_vrt, subset_vrt):
        xml = vrt_path.read_text()
        assert f'<SourceFilename relativeToVRT="0">{vsi_path}</SourceFilename>' in xml
        assert np.all(_read(vrt_path) == 7), vrt_path.name


@pytest.mark.parametrize(
    "transform",
    [
        Affine(10.0, 2.0, 500000.0, 2.0, -10.0, 5200000.0),
        Affine(10.0, 0.0, 500000.0, 0.0, 10.0, 5199960.0),
    ],
    ids=["rotated", "south_up"],
)
def test_vrts_need_north_up_images_except_band_subsets(tmp_path, transform):
    """
    Mosaics and stacks refuse rotated and south-up images (as gdalbuildvrt)
    rather than placing them wrongly; a band subset keeps the image's grid.
    """
    data = np.arange(16, dtype="uint8").reshape(4, 4)
    img = write_raster(tmp_path / "img.tif", data, transform=transform)

    for vrt_func in (iu_vrt.create_mosaic_images_vrt, iu_vrt.create_stack_images_vrt):
        with pytest.raises(rsgispy.RSGISPyException, match="north-up"):
            vrt_func([img], str(tmp_path / "out.vrt"))

    subset_vrt = tmp_path / "subset.vrt"
    iu_vrt.create_vrt_band_subset(img, str(subset_vrt), [1])
    with rasterio.open(subset_vrt) as src:
        assert src.transform == transform
        np.testing.assert_array_equal(src.read(1), data)


def test_vrts_of_ungeoreferenced_images(tmp_path):
    """
    Ungeoreferenced images can be band subset, and stacked when they are the
    same size; mosaics, and stacks needing a grid, raise an error.
    """
    data = np.arange(60, dtype="uint8").reshape(2, 5, 6)
    img = write_raster(tmp_path / "img.tif", data, crs=None, origin=None)
    small = write_raster(tmp_path / "small.tif", data[:, :4, :4], crs=None, origin=None)

    subset_vrt = tmp_path / "subset.vrt"
    iu_vrt.create_vrt_band_subset(img, str(subset_vrt), [2])
    assert "<GeoTransform>" not in subset_vrt.read_text()
    np.testing.assert_array_equal(_read(subset_vrt, 1), data[1])

    stack_vrt = tmp_path / "stack.vrt"
    iu_vrt.create_stack_images_vrt([img, img], str(stack_vrt))
    np.testing.assert_array_equal(_read(stack_vrt), np.concatenate([data, data]))

    with pytest.raises(rsgispy.RSGISPyException, match="same size"):
        iu_vrt.create_stack_images_vrt([img, small], str(stack_vrt))
    with pytest.raises(rsgispy.RSGISPyException, match="need georeferenced"):
        iu_vrt.create_stack_images_vrt(
            [img], str(stack_vrt), vrt_out_res_x=2.0, vrt_out_res_y=2.0
        )
    with pytest.raises(rsgispy.RSGISPyException, match="no geotransform"):
        iu_vrt.create_mosaic_images_vrt([img], str(tmp_path / "mosaic.vrt"))


@pytest.mark.parametrize(
    "dtype_a, val_a, dtype_b, val_b, out_dtype",
    [
        ("uint8", 200, "float32", 1234.5, "float32"),
        ("int16", -5, "uint16", 60000, "int32"),
    ],
)
def test_mosaic_vrt_band_type_holds_every_input(
    tmp_path, dtype_a, val_a, dtype_b, val_b, out_dtype
):
    """
    A mosaic band takes the smallest data type that holds every input,
    rather than the first image's type (which clipped the other values).
    """
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    img_a = write_raster(tmp_path / "a.tif", np.full((4, 4), val_a, dtype=dtype_a))
    img_b = write_raster(
        tmp_path / "b.tif",
        np.full((4, 4), val_b, dtype=dtype_b),
        origin=(500040.0, 5200000.0),
    )
    mosaic_vrt = tmp_path / "mosaic.vrt"
    iu_vrt.create_mosaic_images_vrt([img_a, img_b], str(mosaic_vrt))

    with rasterio.open(mosaic_vrt) as src:
        assert src.dtypes[0] == out_dtype
        data = src.read(1)
    assert np.all(data[:, :4] == val_a)
    assert np.all(data[:, 4:] == val_b)


def test_vrts_copy_colour_tables(tmp_path):
    """Mosaics, stacks and band subsets keep the colour table of a thematic band."""
    cmap = {0: (0, 0, 0, 0), 1: (255, 0, 0, 255), 2: (0, 255, 0, 255)}
    img = write_raster(
        tmp_path / "classes.tif", np.ones((4, 4), dtype="uint8"), colormap=cmap
    )
    mosaic_vrt = tmp_path / "mosaic.vrt"
    stack_vrt = tmp_path / "stack.vrt"
    subset_vrt = tmp_path / "subset.vrt"
    iu_vrt.create_mosaic_images_vrt([img], str(mosaic_vrt))
    iu_vrt.create_stack_images_vrt([img], str(stack_vrt))
    iu_vrt.create_vrt_band_subset(img, str(subset_vrt), [1])
    with rasterio.open(img) as src:
        img_cmap = src.colormap(1)  # GeoTIFF colour tables have no alpha (all 255)

    for vrt_path in (mosaic_vrt, stack_vrt, subset_vrt):
        with rasterio.open(vrt_path) as src:
            assert src.colorinterp[0] == ColorInterp.palette, vrt_path.name
            assert src.colormap(1) == img_cmap, vrt_path.name
    assert img_cmap[1] == (255, 0, 0, 255)


def test_vrt_band_subset_keeps_colour_interpretations(tmp_path):
    """
    Colour interpretations whose GDAL names are not the capitalised rasterio
    names (YCbCr_Y, OtherIR, ...) are kept.
    """
    names = ["Y", "Cb", "Cr"]
    if hasattr(ColorInterp, "other_ir"):
        names.append("other_ir")
    gdal_names = {
        "Y": "YCbCr_Y",
        "Cb": "YCbCr_Cb",
        "Cr": "YCbCr_Cr",
        "other_ir": "OtherIR",
    }
    img = write_raster(
        tmp_path / "img.tif",
        np.ones((len(names), 4, 4), dtype="uint8"),
        crs=None,
        origin=None,
    )
    # A GeoTIFF cannot hold these colour interpretations, so a VRT input sets them.
    bands_xml = "".join(
        f'<VRTRasterBand dataType="Byte" band="{b_idx}">'
        f"<ColorInterp>{gdal_names[name]}</ColorInterp>"
        f'<SimpleSource><SourceFilename relativeToVRT="0">{img}</SourceFilename>'
        f"<SourceBand>{b_idx}</SourceBand></SimpleSource></VRTRasterBand>"
        for b_idx, name in enumerate(names, start=1)
    )
    in_vrt = tmp_path / "in.vrt"
    in_vrt.write_text(
        f'<VRTDataset rasterXSize="4" rasterYSize="4">{bands_xml}</VRTDataset>'
    )
    out_vrt = tmp_path / "subset.vrt"
    iu_vrt.create_vrt_band_subset(
        str(in_vrt), str(out_vrt), list(range(1, len(names) + 1))
    )

    with rasterio.open(out_vrt) as src:
        assert [ci.name for ci in src.colorinterp] == names


@pytest.mark.parametrize(
    "grid_kwargs", [{}, {"vrt_out_res_x": 20.0, "vrt_out_res_y": 20.0}]
)
def test_vrt_band_subset_keeps_scale_offset_units(tmp_path, grid_kwargs):
    """
    A band subset keeps each band's scale, offset and units, in the subset's
    band order, as ``gdal_translate -of VRT`` does, also when it resamples.
    As GDAL does, it writes no scale of 1, offset of 0 or empty unit.
    """
    data = np.arange(48, dtype="int16").reshape(3, 4, 4)
    img = write_raster(tmp_path / "img.tif", data, nodata=-9999)
    with rasterio.open(img, "r+") as dst:
        dst.scales = (0.0001, 0.001, 1.0)
        dst.offsets = (-0.1, 0.0, 0.0)
        dst.set_band_unit(1, "reflectance")
        dst.set_band_unit(2, "K")

    out_vrt = tmp_path / "subset.vrt"
    iu_vrt.create_vrt_band_subset(img, str(out_vrt), [3, 1, 2], **grid_kwargs)

    with rasterio.open(out_vrt) as src:
        assert src.scales == (1.0, 0.0001, 0.001)
        assert src.offsets == (0.0, -0.1, 0.0)
        assert src.units == (None, "reflectance", "K")
        if not grid_kwargs:
            np.testing.assert_array_equal(src.read(), data[[2, 0, 1]])
    vrt_xml = out_vrt.read_text()
    assert vrt_xml.count("<Scale>") == 2
    assert vrt_xml.count("<Offset>") == 1
    assert vrt_xml.count("<UnitType>") == 2


def _set_band_scaling(path, scales, offsets, units):
    """Set the band scales, offsets and units (None: no unit) of a raster."""
    with rasterio.open(path, "r+") as dst:
        dst.scales = scales
        dst.offsets = offsets
        for b_idx, unit in enumerate(units, start=1):
            if unit:
                dst.set_band_unit(b_idx, unit)
    return path


def _band_scaling(path):
    with rasterio.open(path) as src:
        return src.scales, src.offsets, src.units


def test_stack_vrt_keeps_scale_offset_units(tmp_path):
    """
    A stack keeps each band's scale, offset and units, as ``gdalbuildvrt
    -separate`` keeps the scale and offset.
    """
    img_a = write_raster(
        tmp_path / "a.tif", np.ones((3, 4, 4), dtype="int16"), nodata=-9999
    )
    img_b = write_raster(tmp_path / "b.tif", np.ones((4, 4), dtype="int16"))
    _set_band_scaling(
        img_a, (0.0001, 0.001, 1.0), (-0.1, 0.0, 0.0), ("reflectance", "K", None)
    )
    _set_band_scaling(img_b, (0.01,), (5.0,), ("m",))

    stack_vrt = tmp_path / "stack.vrt"
    iu_vrt.create_stack_images_vrt([img_a, img_b], str(stack_vrt))
    assert _band_scaling(stack_vrt) == (
        (0.0001, 0.001, 1.0, 0.01),
        (-0.1, 0.0, 0.0, 5.0),
        ("reflectance", "K", None, "m"),
    )
    vrt_xml = stack_vrt.read_text()
    counts = [vrt_xml.count(tag) for tag in ("<Scale>", "<Offset>", "<UnitType>")]
    assert counts == [3, 2, 3]


def test_mosaic_vrt_keeps_shared_scale_offset_units(tmp_path):
    """
    A mosaic band keeps the scale and offset if every image has the same
    pair, as with ``gdalbuildvrt``, and the unit if every image has the same.
    Images whose scale or offset differ are still drawn (``gdalbuildvrt``
    leaves them out), and that band gets no scale or offset.
    """
    data = np.ones((3, 4, 4), dtype="int16")
    img_a = write_raster(tmp_path / "a.tif", data, nodata=-9999)
    img_b = write_raster(
        tmp_path / "b.tif", data * 2, nodata=-9999, origin=(500040.0, 5200000.0)
    )
    # Band 1: the same; band 2: the same scale and unit, different offsets;
    # band 3: no scaling, and a unit only in b.
    _set_band_scaling(
        img_a, (0.0001, 0.001, 1.0), (-0.1, 0.0, 0.0), ("reflectance", "K", None)
    )
    _set_band_scaling(
        img_b, (0.0001, 0.001, 1.0), (-0.1, 5.0, 0.0), ("reflectance", "K", "m")
    )

    mosaic_vrt = tmp_path / "mosaic.vrt"
    iu_vrt.create_mosaic_images_vrt([img_a, img_b], str(mosaic_vrt), add_alpha=True)
    assert _band_scaling(mosaic_vrt) == (
        (0.0001, 1.0, 1.0, 1.0),
        (-0.1, 0.0, 0.0, 0.0),
        ("reflectance", "K", None, None),
    )
    np.testing.assert_array_equal(
        _read(mosaic_vrt, 2), np.hstack([data[1], data[1] * 2])
    )

    iu_vrt.create_mosaic_images_vrt([img_a, img_b], str(mosaic_vrt), band_list=[2, 1])
    assert _band_scaling(mosaic_vrt) == (
        (1.0, 0.0001),
        (0.0, -0.1),
        ("K", "reflectance"),
    )

    iu_vrt.create_mosaic_images_vrt([img_a], str(mosaic_vrt))
    assert _band_scaling(mosaic_vrt) == _band_scaling(img_a)


@pytest.mark.parametrize(
    "interp_method, vrt_name",
    [
        (rsgispy.INTERP_AVERAGE, "average"),
        (rsgispy.INTERP_CUBICSPLINE, "cubicspline"),
        (Resampling.lanczos, "lanczos"),
        ("Bilinear", "bilinear"),
    ],
)
def test_vrt_writes_supported_resampling(tmp_path, interp_method, vrt_name):
    """Interpolation methods GDAL supports for VRT sources are written to them."""
    img = write_raster(tmp_path / "img.tif", np.ones((4, 4), dtype="uint8"))
    mosaic_vrt = tmp_path / "mosaic.vrt"
    iu_vrt.create_mosaic_images_vrt(
        [img],
        str(mosaic_vrt),
        interp_method=interp_method,
        vrt_out_res_x=20.0,
        vrt_out_res_y=20.0,
    )
    assert f'<ComplexSource resampling="{vrt_name}">' in mosaic_vrt.read_text()
    assert np.all(_read(mosaic_vrt, 1) == 1)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"vrt_extent": (500040.0, 5199960.0, 500000.0, 5200000.0)}, "min < max"),
        ({"vrt_out_res_x": 0.0, "vrt_out_res_y": 0.0}, "not zero"),
        ({"vrt_out_res_x": float("nan"), "vrt_out_res_y": 10.0}, "finite"),
        ({"interp_method": "max"}, "cannot be used for a VRT"),
        ({"interp_method": rsgispy.INTERP_MEDIAN}, "cannot be used for a VRT"),
        ({"interp_method": "bilnear"}, "cannot be used for a VRT"),
        ({"band_list": []}, "at least one"),
    ],
)
def test_mosaic_vrt_rejects_invalid_options(tmp_path, kwargs, match):
    """
    Invalid extents, resolutions, band lists and interpolation methods raise an
    error, rather than giving a 1-pixel VRT, a ZeroDivisionError, or a method
    GDAL ignores (with only a warning) when the VRT is read.
    """
    img = write_raster(tmp_path / "img.tif", np.ones((4, 4), dtype="uint8"))
    with pytest.raises(rsgispy.RSGISPyException, match=match):
        iu_vrt.create_mosaic_images_vrt([img], str(tmp_path / "out.vrt"), **kwargs)


def test_vrt_input_paths_are_checked(tmp_path):
    """A single path string or a missing file gives a clear error."""
    img = write_raster(tmp_path / "img.tif", np.ones((4, 4), dtype="uint8"))
    out_vrt = str(tmp_path / "out.vrt")
    with pytest.raises(rsgispy.RSGISPyException, match="sequence of image paths"):
        iu_vrt.create_mosaic_images_vrt(img, out_vrt)
    with pytest.raises(rsgispy.RSGISPyException, match="does not exist"):
        iu_vrt.create_stack_images_vrt([img, str(tmp_path / "missing.tif")], out_vrt)
    with pytest.raises(rsgispy.RSGISPyException, match="does not exist"):
        iu_vrt.create_vrt_band_subset(str(tmp_path / "missing.tif"), out_vrt, [1])


def test_vrt_output_directory_is_created(tmp_path):
    """
    The VRT's directory is created if needed, with sources relative to it.
    Relative paths use '/' on every platform (Windows included), so the VRT
    can be moved between systems.
    """
    img = write_raster(tmp_path / "img.tif", np.full((4, 4), 3, dtype="uint8"))
    mosaic_vrt = tmp_path / "new" / "sub" / "mosaic.vrt"
    iu_vrt.create_mosaic_images_vrt([img], str(mosaic_vrt))
    assert '<SourceFilename relativeToVRT="1">../../img.tif</SourceFilename>' in (
        mosaic_vrt.read_text()
    )
    assert np.all(_read(mosaic_vrt, 1) == 3)
