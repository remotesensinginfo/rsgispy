"""
Tests for :mod:`rsgispy.imagecalc.fill`: KNN region filling and region
growing fill (global and tiled).
"""


import numpy as np
import pytest
import rasterio

import rsgispy
import rsgispy.imagecalc.fill as ic_fill

from conftest import write_raster


def _write_raster(
    path,
    data,
    origin=(0.0, 100.0),
    pixel_size=(10.0, 10.0),
    crs="EPSG:32630",
    dtype="float32",
    nodata=None,
):
    """Write a 3D ``(bands, height, width)`` NumPy array to a GeoTIFF."""
    return write_raster(
        path,
        data,
        dtype=dtype,
        nodata=nodata,
        crs=crs,
        origin=origin,
        pixel_size=pixel_size,
    )


def _split_raster_into_tiles(
    tmp_path,
    prefix,
    reg_arr,
    mask_arr,
    row_ranges,
    col_ranges,
    *,
    origin=(0.0, 250.0),
    pixel_size=(10.0, 10.0),
    dtype="uint8",
    reg_nodata=0,
):
    """Split 3D arrays into non-overlapping tile GeoTIFFs along (row_ranges, col_ranges)."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    reg_tiles = []
    mask_tiles = []
    out_tiles = []
    slices = []
    ox, oy = origin
    px, py = pixel_size

    for t_idx, (r0, r1) in enumerate(row_ranges):
        for c_idx, (c0, c1) in enumerate(col_ranges):
            tile_orig = (ox + c0 * px, oy - r0 * py)
            rp = tmp_path / f"{prefix}_reg_{t_idx}_{c_idx}.tif"
            mp = tmp_path / f"{prefix}_msk_{t_idx}_{c_idx}.tif"
            op = tmp_path / f"{prefix}_out_{t_idx}_{c_idx}.tif"
            _write_raster(
                rp,
                reg_arr[:, r0:r1, c0:c1],
                origin=tile_orig,
                pixel_size=pixel_size,
                dtype=dtype,
                nodata=reg_nodata,
            )
            _write_raster(
                mp,
                mask_arr[:, r0:r1, c0:c1],
                origin=tile_orig,
                pixel_size=pixel_size,
                dtype="uint8",
                nodata=0,
            )
            reg_tiles.append(rp)
            mask_tiles.append(mp)
            out_tiles.append(op)
            slices.append((r0, r1, c0, c1))

    return reg_tiles, mask_tiles, out_tiles, slices


def _mosaic_tile_outputs(out_tiles, slices, shape, dtype):
    """Assemble output tile GeoTIFFs back into a 2D NumPy array."""
    mosaic = np.zeros(shape, dtype=dtype)
    for op, (r0, r1, c0, c1) in zip(out_tiles, slices):
        with rasterio.open(op) as src:
            mosaic[r0:r1, c0:c1] = src.read(1)
    return mosaic


def test_calc_fill_regions_knn(tmp_path):
    """Test KNN spatial region fill across summary metrics."""
    ref_p = tmp_path / "knn_ref.tif"
    mask_p = tmp_path / "knn_mask.tif"
    out_p = tmp_path / "knn_out.tif"

    ref_arr = np.array(
        [
            [
                [10, 10, -99, -99],
                [10, -99, -99, 30],
                [-99, -99, 30, 30],
                [-99, 30, 30, 30],
            ]
        ],
        dtype=np.int32,
    )
    fill_mask = np.array(
        [
            [
                [0, 0, 1, 1],
                [0, 1, 1, 0],
                [1, 1, 0, 0],
                [1, 0, 0, 0],
            ]
        ],
        dtype=np.int32,
    )
    _write_raster(ref_p, ref_arr, dtype="int32", nodata=-99)
    _write_raster(mask_p, fill_mask, dtype="int32")

    ic_fill.calc_fill_regions_knn(
        str(ref_p),
        str(mask_p),
        str(out_p),
        -99,
        1,
        k=3,
        summary=rsgispy.SUMTYPE_MODE,
        use_pbar=False,
    )
    with rasterio.open(out_p) as src:
        out = src.read(1)
        # Non-fill pixels remain 0; (1, 1) nearest 3 valid neighbours are all 10
        assert out[0, 0] == 0
        assert out[1, 1] == 10
        assert out[2, 1] == 30


def test_region_growing_fill_balanced_voronoi(tmp_path):
    """Test balanced nearest-boundary region growing on diagonal and cardinal seeds."""
    reg_p = tmp_path / "rg_reg_diag.tif"
    mask_p = tmp_path / "rg_mask_diag.tif"
    out_p = tmp_path / "rg_out_diag.tif"

    reg_arr = np.zeros((1, 9, 9), dtype=np.uint8)
    reg_arr[0, 0, 0] = 4
    reg_arr[0, 8, 8] = 34
    mask_arr = np.ones((1, 9, 9), dtype=np.uint8)

    _write_raster(reg_p, reg_arr, dtype="uint8", nodata=0)
    _write_raster(mask_p, mask_arr, dtype="uint8", nodata=0)

    ic_fill.region_growing_fill(
        reg_p,
        mask_p,
        out_p,
        calc_stats=True,
        use_pbar=False,
    )
    with rasterio.open(out_p) as src:
        out = src.read(1)
        assert out.dtype == np.uint8
        assert src.nodata == 0
        tags = src.tags(1)
        assert float(tags["STATISTICS_MINIMUM"]) == 4.0
        assert float(tags["STATISTICS_MAXIMUM"]) == 34.0

    rows, cols = np.indices((9, 9))
    assert np.all(out[rows + cols < 8] == 4)
    assert np.all(out[rows + cols > 8] == 34)
    assert out[0, 0] == 4
    assert out[8, 8] == 34
    assert np.all(np.isin(out, [4, 34]))

    # Non-axis-aligned triangle check: (0,0)=1, (0,8)=2, (8,4)=3 -> central pixel (3,4)
    # Nearest to (8,4) is dist 5; to (0,0)/(0,8) is dist sqrt(9+16)=5 -> closer to (0,x) at row 2
    reg_tri = np.zeros((1, 9, 9), dtype=np.uint8)
    reg_tri[0, 0, 0] = 1
    reg_tri[0, 0, 8] = 2
    reg_tri[0, 8, 4] = 3
    reg_tri_p = tmp_path / "rg_tri.tif"
    out_tri_p = tmp_path / "rg_tri_out.tif"
    _write_raster(reg_tri_p, reg_tri, dtype="uint8", nodata=0)
    ic_fill.region_growing_fill(
        reg_tri_p, mask_p, out_tri_p, calc_stats=False, use_pbar=False
    )
    with rasterio.open(out_tri_p) as src:
        tri = src.read(1)
    assert tri[1, 1] == 1
    assert tri[1, 7] == 2
    assert tri[6, 4] == 3


def test_region_growing_fill_barriers_and_disconnected(tmp_path):
    """Test geodesic barrier routing and disconnected component isolation."""
    reg_p = tmp_path / "rg_reg_barrier.tif"
    mask_p = tmp_path / "rg_mask_barrier.tif"
    out8_p = tmp_path / "rg_out_barrier8.tif"
    out4_p = tmp_path / "rg_out_barrier4.tif"

    # Left block is connected except separated by a wall with an opening only at bottom,
    # plus a completely disconnected island on cols 6..7.
    mask = np.array(
        [
            [
                [1, 1, 0, 1, 1, 0, 1, 1],
                [1, 1, 0, 1, 1, 0, 1, 1],
                [1, 1, 0, 1, 1, 0, 1, 1],
                [1, 1, 0, 1, 1, 0, 0, 0],
                [1, 1, 1, 1, 1, 0, 1, 1],
            ]
        ],
        dtype=np.uint8,
    )
    # Seed 4 at (0, 0), Seed 34 at (3, 4) — 34 must dominate upper pocket (0, 3) around wall
    reg = np.full((1, 5, 8), -99, dtype=np.int32)
    reg[0, 0, 0] = 4
    reg[0, 3, 4] = 34

    _write_raster(reg_p, reg, dtype="int32", nodata=-99)
    _write_raster(mask_p, mask, dtype="uint8", nodata=0)

    ic_fill.region_growing_fill(
        reg_p,
        mask_p,
        out8_p,
        ref_no_data=-99,
        fill_region_val=1,
        connectivity=8,
        calc_stats=False,
        use_pbar=False,
    )
    with rasterio.open(out8_p) as src:
        out8 = src.read(1)
        assert out8.dtype == np.int32
        assert src.nodata == -99

    # Wall and non-mask pixels remain -99
    assert np.all(out8[:, 2][:4] == -99)
    assert np.all(out8[:, 5] == -99)
    # Disconnected unseeded islands (cols 6..7) remain unfilled (-99)
    assert np.all(out8[:, 6:] == -99)
    # Upper pocket behind the barrier is claimed by 34 (geodesically much closer than 4)
    assert out8[0, 3] == 34
    assert out8[0, 4] == 34
    # Left side claimed by 4 above the opening; 34 reaches (4, 1) first (17 vs 22)
    assert np.all(out8[:4, :2] == 4)
    assert out8[4, 0] == 4
    assert out8[4, 1] == 34

    # 4-connectivity check with diagonal-only gap across barrier
    mask_diag = np.array(
        [
            [
                [1, 1, 0, 1],
                [1, 0, 1, 1],
                [1, 1, 0, 1],
            ]
        ],
        dtype=np.uint8,
    )
    reg_diag = np.zeros((1, 3, 4), dtype=np.uint8)
    reg_diag[0, 0, 0] = 7
    reg_diag_p = tmp_path / "rg_reg_4c.tif"
    mask_diag_p = tmp_path / "rg_mask_4c.tif"
    _write_raster(reg_diag_p, reg_diag, dtype="uint8", nodata=0)
    _write_raster(mask_diag_p, mask_diag, dtype="uint8", nodata=0)

    ic_fill.region_growing_fill(
        reg_diag_p,
        mask_diag_p,
        out4_p,
        connectivity=4,
        calc_stats=False,
        use_pbar=False,
    )
    with rasterio.open(out4_p) as src:
        out4 = src.read(1)
    # Under 4-connectivity, (0,1)->(1,2) cannot cross diagonal-only choke point
    assert out4[0, 1] == 7
    assert out4[2, 1] == 7
    assert out4[1, 2] == 0
    assert out4[0, 3] == 0


def test_region_growing_fill_adjacent_overlap_max_iters_and_nodata(tmp_path):
    """Test adjacent masks, spatial intersection offsets, max_iters, and float/NaN handling."""
    # 1) Adjacent seed outside fill_mask == 2 + max_iters
    reg = np.zeros((1, 7, 7), dtype=np.uint8)
    reg[0, 3, 3] = 5
    mask = np.full((1, 7, 7), 2, dtype=np.uint8)
    mask[0, 3, 3] = 0  # seed sits just outside fill_mask==2

    reg_p = tmp_path / "rg_adj_reg.tif"
    mask_p = tmp_path / "rg_adj_mask.tif"
    out_p = tmp_path / "rg_adj_out.tif"
    _write_raster(reg_p, reg, dtype="uint8", nodata=0)
    _write_raster(mask_p, mask, dtype="uint8", nodata=0)

    ic_fill.region_growing_fill(
        reg_p,
        mask_p,
        out_p,
        fill_region_val=2,
        max_iters=1,
        no_data_val=99,
        calc_stats=False,
        use_pbar=False,
    )
    with rasterio.open(out_p) as src:
        out = src.read(1)
        assert src.nodata == 99
    # Centre (outside fill_mask==2) stays nodata=99; 3x3 ring around it gets 5; rest stays 99
    assert out[3, 3] == 99
    assert out[2, 2] == 5 and out[3, 4] == 5 and out[4, 4] == 5
    assert out[1, 3] == 99 and out[0, 0] == 99

    # max_iters=0 does not expand beyond initial seed pixels inside fill_mask
    out_zero_p = tmp_path / "rg_zero_out.tif"
    mask_full = np.full((1, 7, 7), 2, dtype=np.uint8)
    mask_full_p = tmp_path / "rg_full_mask.tif"
    _write_raster(mask_full_p, mask_full, dtype="uint8", nodata=0)
    ic_fill.region_growing_fill(
        reg_p,
        mask_full_p,
        out_zero_p,
        fill_region_val=2,
        max_iters=0,
        calc_stats=False,
        use_pbar=False,
    )
    with rasterio.open(out_zero_p) as src:
        out_zero = src.read(1)
    assert out_zero[3, 3] == 5
    assert int(np.count_nonzero(out_zero == 5)) == 1

    # 2) Partial spatial overlap with pixel offsets
    reg_big = np.zeros((1, 6, 6), dtype=np.uint8)
    reg_big[0, 1, 1] = 11
    reg_big[0, 4, 4] = 22
    mask_shifted = np.ones((1, 4, 4), dtype=np.uint8)
    reg_big_p = tmp_path / "rg_big.tif"
    mask_shifted_p = tmp_path / "rg_shifted.tif"
    out_overlap_p = tmp_path / "rg_overlap.tif"
    _write_raster(
        reg_big_p,
        reg_big,
        origin=(0.0, 60.0),
        pixel_size=(10.0, 10.0),
        dtype="uint8",
        nodata=0,
    )
    _write_raster(
        mask_shifted_p,
        mask_shifted,
        origin=(10.0, 50.0),
        pixel_size=(10.0, 10.0),
        dtype="uint8",
        nodata=0,
    )
    ic_fill.region_growing_fill(
        reg_big_p,
        mask_shifted_p,
        out_overlap_p,
        calc_stats=False,
        use_pbar=False,
    )
    with rasterio.open(out_overlap_p) as src:
        ov = src.read(1)
        assert ov.shape == (4, 4)
        assert ov[0, 0] == 11
        assert ov[3, 3] == 22

    # 3) Float raster with NaN nodata + works without scipy
    flt_reg = np.full((1, 4, 4), np.nan, dtype=np.float32)
    flt_reg[0, 0, 0] = 1.5
    flt_reg[0, 3, 3] = 2.5
    flt_mask = np.ones((1, 4, 4), dtype=np.uint8)
    flt_reg_p = tmp_path / "rg_flt_reg.tif"
    flt_mask_p = tmp_path / "rg_flt_mask.tif"
    flt_out_p = tmp_path / "rg_flt_out.tif"
    _write_raster(flt_reg_p, flt_reg, dtype="float32", nodata=np.nan)
    _write_raster(flt_mask_p, flt_mask, dtype="uint8", nodata=0)

    ic_fill.region_growing_fill(
        flt_reg_p, flt_mask_p, flt_out_p, calc_stats=False, use_pbar=False
    )
    with rasterio.open(flt_out_p) as src:
        fout = src.read(1)
        assert fout.dtype == np.float32
        assert fout[0, 0] == pytest.approx(1.5)
        assert fout[3, 3] == pytest.approx(2.5)
        assert np.all(np.isin(fout, [1.5, 2.5]))

    # Casting NaN-nodata float seed raster to uint8 falls back out nodata to 0
    uint_out_p = tmp_path / "rg_flt_to_uint.tif"
    ic_fill.region_growing_fill(
        flt_reg_p,
        flt_mask_p,
        uint_out_p,
        datatype=rsgispy.TYPE_8UINT,
        calc_stats=False,
        use_pbar=False,
    )
    with rasterio.open(uint_out_p) as src:
        assert src.dtypes[0] == "uint8"
        assert src.nodata == 0


def test_region_growing_fill_errors(tmp_path):
    """Test input validation errors in region_growing_fill."""
    reg_p = tmp_path / "rg_err_reg.tif"
    mask_p = tmp_path / "rg_err_mask.tif"
    mask_crs_p = tmp_path / "rg_err_crs.tif"
    empty_reg_p = tmp_path / "rg_err_empty.tif"
    out_p = tmp_path / "rg_err_out.tif"

    reg = np.array([[[0, 1], [0, 0]]], dtype=np.uint8)
    mask = np.ones((1, 2, 2), dtype=np.uint8)
    empty_reg = np.zeros((1, 2, 2), dtype=np.uint8)

    _write_raster(reg_p, reg, dtype="uint8", nodata=0)
    _write_raster(mask_p, mask, dtype="uint8", nodata=0)
    _write_raster(mask_crs_p, mask, crs="EPSG:4326", dtype="uint8", nodata=0)
    _write_raster(empty_reg_p, empty_reg, dtype="uint8", nodata=0)

    with pytest.raises(rsgispy.RSGISPyException):
        ic_fill.region_growing_fill(tmp_path / "missing.tif", mask_p, out_p)

    with pytest.raises(rsgispy.RSGISPyException):
        ic_fill.region_growing_fill(reg_p, tmp_path / "missing_mask.tif", out_p)

    with pytest.raises(rsgispy.RSGISPyException, match="connectivity"):
        ic_fill.region_growing_fill(reg_p, mask_p, out_p, connectivity=6)

    with pytest.raises(rsgispy.RSGISPyException, match="max_iters"):
        ic_fill.region_growing_fill(reg_p, mask_p, out_p, max_iters=-1)

    with pytest.raises(rsgispy.RSGISPyException, match="projection"):
        ic_fill.region_growing_fill(reg_p, mask_crs_p, out_p)

    with pytest.raises(rsgispy.RSGISPyException, match="No valid seed"):
        ic_fill.region_growing_fill(empty_reg_p, mask_p, out_p)


@pytest.fixture
def irreg_tiled_scene(tmp_path):
    """A 15 x 15 seed / mask scene, its global 8-connected fill and its split into
    irregular tiles (in raster order and shuffled)."""
    reg_p = tmp_path / "rgt_reg.tif"
    mask_p = tmp_path / "rgt_mask.tif"
    global_p = tmp_path / "rgt_global.tif"

    # 15x15 grid split into irregular 4x4 tiles (widths/heights mixing 4 and 3)
    # Seed 4 at (1, 1) and seed 34 at (13, 12), separated by a serpentine wall that forces
    # waves to travel right, down, left, AND up across multiple empty-seed tiles.
    # Also includes a completely empty-mask region (rows 0..2, cols 12..14) and an
    # unreachable island at (0, 14).
    mask = np.ones((1, 15, 15), dtype=np.uint8)
    mask[0, :11, 5] = 0
    mask[0, 4:, 10] = 0
    mask[0, :3, 12:] = 0
    mask[0, 0, 14] = 1

    reg = np.zeros((1, 15, 15), dtype=np.uint8)
    reg[0, 1, 1] = 4
    reg[0, 13, 12] = 34

    origin = (0.0, 250.0)
    _write_raster(reg_p, reg, origin=origin, dtype="uint8", nodata=0)
    _write_raster(mask_p, mask, origin=origin, dtype="uint8", nodata=0)

    ic_fill.region_growing_fill(
        reg_p, mask_p, global_p, connectivity=8, calc_stats=False, use_pbar=False
    )
    with rasterio.open(global_p) as s_glob:
        g_arr = s_glob.read(1)

    row_ranges = [(0, 4), (4, 7), (7, 12), (12, 15)]
    col_ranges = [(0, 3), (3, 7), (7, 11), (11, 15)]
    reg_tiles, msk_tiles, out1_tiles, slices = _split_raster_into_tiles(
        tmp_path,
        "irreg",
        reg,
        mask,
        row_ranges,
        col_ranges,
        origin=origin,
        dtype="uint8",
        reg_nodata=0,
    )

    # Shuffle tile order to verify order-independence
    perm = list(reversed(range(len(reg_tiles))))
    reg_shuf = [reg_tiles[i] for i in perm]
    msk_shuf = [msk_tiles[i] for i in perm]
    out1_shuf = [out1_tiles[i] for i in perm]
    slices_shuf = [slices[i] for i in perm]
    return {
        "reg_p": reg_p,
        "mask_p": mask_p,
        "origin": origin,
        "g_arr": g_arr,
        "reg_tiles": reg_tiles,
        "msk_tiles": msk_tiles,
        "slices": slices,
        "reg_shuf": reg_shuf,
        "msk_shuf": msk_shuf,
        "out1_shuf": out1_shuf,
        "slices_shuf": slices_shuf,
    }


@pytest.mark.slow
def test_region_growing_fill_tiled_matches_global_one_core(irreg_tiled_scene):
    """Tile-list region_growing_fill_tiled (shuffled tiles, 1 core) matches the
    global output, leaves the unreachable island empty and writes statistics."""
    scn = irreg_tiled_scene
    g_arr = scn["g_arr"]
    out1_shuf = scn["out1_shuf"]
    slices_shuf = scn["slices_shuf"]
    ic_fill.region_growing_fill_tiled(
        scn["reg_shuf"],
        scn["msk_shuf"],
        out1_shuf,
        connectivity=8,
        n_cores=1,
        calc_stats=True,
        use_pbar=False,
    )
    t1_arr = _mosaic_tile_outputs(out1_shuf, slices_shuf, (15, 15), np.uint8)
    np.testing.assert_array_equal(t1_arr, g_arr)
    assert t1_arr[0, 14] == 0

    with rasterio.open(out1_shuf[-1]) as s_tile:
        assert s_tile.dtypes[0] == "uint8"
        assert s_tile.nodata == 0
        tags = s_tile.tags(1)
        assert float(tags["STATISTICS_MINIMUM"]) == 4.0


@pytest.mark.slow
def test_region_growing_fill_tiled_matches_global_two_cores(tmp_path, irreg_tiled_scene):
    """Tile-list region_growing_fill_tiled (shuffled tiles, 2 cores) matches the global output."""
    scn = irreg_tiled_scene
    g_arr = scn["g_arr"]
    reg_shuf = scn["reg_shuf"]
    slices_shuf = scn["slices_shuf"]
    # Parallel execution with n_cores=2
    out2_shuf = [tmp_path / f"irreg_out2_{i}.tif" for i in range(len(reg_shuf))]
    ic_fill.region_growing_fill_tiled(
        reg_shuf,
        scn["msk_shuf"],
        out2_shuf,
        connectivity=8,
        n_cores=2,
        calc_stats=False,
        use_pbar=False,
    )
    t2_arr = _mosaic_tile_outputs(out2_shuf, slices_shuf, (15, 15), np.uint8)
    np.testing.assert_array_equal(t2_arr, g_arr)


@pytest.mark.slow
def test_region_growing_fill_tiled_4_connectivity_max_iters_matches_global(
    tmp_path, irreg_tiled_scene
):
    """4-connectivity with max_iters=3 on 2 cores matches the global output identically."""
    scn = irreg_tiled_scene
    reg_tiles = scn["reg_tiles"]
    msk_tiles = scn["msk_tiles"]
    slices = scn["slices"]
    # Test 4-connectivity + max_iters=3 + n_cores=2 matches global identically
    glob4_p = tmp_path / "rgt_glob4.tif"
    ic_fill.region_growing_fill(
        scn["reg_p"],
        scn["mask_p"],
        glob4_p,
        connectivity=4,
        max_iters=3,
        calc_stats=False,
        use_pbar=False,
    )
    out4_tiles = [tmp_path / f"irreg_out4_{i}.tif" for i in range(len(reg_tiles))]
    ic_fill.region_growing_fill_tiled(
        reg_tiles,
        msk_tiles,
        out4_tiles,
        connectivity=4,
        max_iters=3,
        n_cores=2,
        calc_stats=False,
        use_pbar=False,
    )
    t4_arr = _mosaic_tile_outputs(out4_tiles, slices, (15, 15), np.uint8)
    with rasterio.open(glob4_p) as s_g4:
        np.testing.assert_array_equal(t4_arr, s_g4.read(1))


@pytest.mark.slow
def test_region_growing_fill_tiled_one_pixel_tiles_int32_nodata(tmp_path):
    """1 x 1 pixel tiles of an int32 grid with nodata -99 match the global output."""
    origin = (0.0, 250.0)
    # Extreme 1x1 tile files on a 5x5 int32 grid with non-zero nodata (-99)
    small_reg_p = tmp_path / "rgt_small_reg.tif"
    small_msk_p = tmp_path / "rgt_small_msk.tif"
    small_g_p = tmp_path / "rgt_small_g.tif"
    s_reg = np.zeros((1, 5, 5), dtype=np.int32)
    s_reg[0, 0, 0] = 10
    s_reg[0, 4, 4] = 20
    s_msk = np.ones((1, 5, 5), dtype=np.uint8)
    _write_raster(small_reg_p, s_reg, origin=origin, dtype="int32", nodata=-99)
    _write_raster(small_msk_p, s_msk, origin=origin, dtype="uint8", nodata=0)

    ic_fill.region_growing_fill(
        small_reg_p,
        small_msk_p,
        small_g_p,
        ref_no_data=-99,
        calc_stats=False,
        use_pbar=False,
    )
    one_by_one = [(i, i + 1) for i in range(5)]
    s_reg_t, s_msk_t, s_out_t, s_slices = _split_raster_into_tiles(
        tmp_path,
        "px1",
        s_reg,
        s_msk,
        one_by_one,
        one_by_one,
        origin=origin,
        dtype="int32",
        reg_nodata=-99,
    )
    ic_fill.region_growing_fill_tiled(
        s_reg_t,
        s_msk_t,
        s_out_t,
        ref_no_data=-99,
        n_cores=2,
        calc_stats=True,
        use_pbar=False,
    )
    small_mosaic = _mosaic_tile_outputs(s_out_t, s_slices, (5, 5), np.int32)
    with rasterio.open(small_g_p) as sg, rasterio.open(s_out_t[0]) as st0:
        assert st0.nodata == -99
        np.testing.assert_array_equal(small_mosaic, sg.read(1))


@pytest.fixture
def eez_tiles(tmp_path):
    """A 2 x 2 layout of 6 x 6 seed / mask tiles, two of them without seeds."""
    # Build a 2x2 layout of 6x6 tiles:
    # Tile 0 (TL): seed 4 at (1, 1) outside fill_mask
    # Tile 1 (TR) & Tile 2 (BL): EEZ tiles with NO seeds
    # Tile 3 (BR): seed 34 at (4, 3) (asymmetric to avoid exact equidistant ties)
    reg_tiles = []
    msk_tiles = []
    origins = [(0.0, 120.0), (60.0, 120.0), (0.0, 60.0), (60.0, 60.0)]
    for idx, orig in enumerate(origins):
        r_arr = np.zeros((1, 6, 6), dtype=np.uint8)
        m_arr = np.ones((1, 6, 6), dtype=np.uint8)
        if idx == 0:
            r_arr[0, 1, 1] = 4
            m_arr[0, 1, 1] = 0  # seed outside fill_mask
        elif idx == 3:
            r_arr[0, 4, 3] = 34

        rp = tmp_path / f"eez_reg_{idx}.tif"
        mp = tmp_path / f"eez_msk_{idx}.tif"
        _write_raster(
            rp, r_arr, origin=orig, pixel_size=(10.0, 10.0), dtype="uint8", nodata=0
        )
        _write_raster(
            mp, m_arr, origin=orig, pixel_size=(10.0, 10.0), dtype="uint8", nodata=0
        )
        reg_tiles.append(rp)
        msk_tiles.append(mp)
    return reg_tiles, msk_tiles


def test_region_growing_fill_tiled_unseeded_eez_and_outside_seeds(tmp_path, eez_tiles):
    """Unseeded EEZ tiles are filled, seeds outside the fill mask are cleared, the
    result matches the global fill and the tmp_dir workspace is cleaned up."""
    reg_tiles, msk_tiles = eez_tiles
    # Reference global 12x12 arrays
    full_reg = np.zeros((1, 12, 12), dtype=np.uint8)
    full_reg[0, 1, 1] = 4
    full_reg[0, 10, 9] = 34
    full_msk = np.ones((1, 12, 12), dtype=np.uint8)
    full_msk[0, 1, 1] = 0
    full_reg_p = tmp_path / "eez_full_reg.tif"
    full_msk_p = tmp_path / "eez_full_msk.tif"
    glob_out = tmp_path / "eez_global.tif"
    _write_raster(
        full_reg_p,
        full_reg,
        origin=(0.0, 120.0),
        pixel_size=(10.0, 10.0),
        dtype="uint8",
        nodata=0,
    )
    _write_raster(
        full_msk_p,
        full_msk,
        origin=(0.0, 120.0),
        pixel_size=(10.0, 10.0),
        dtype="uint8",
        nodata=0,
    )
    ic_fill.region_growing_fill(
        full_reg_p, full_msk_p, glob_out, calc_stats=False, use_pbar=False
    )
    with rasterio.open(glob_out) as sg:
        g_arr = sg.read(1)

    work_parent = tmp_path / "custom_tmp"
    out_tiles = [tmp_path / "nested_out" / f"eez_out_{idx}.tif" for idx in range(4)]
    ic_fill.region_growing_fill_tiled(
        reg_tiles,
        msk_tiles,
        out_tiles,
        n_cores=2,
        tmp_dir=work_parent,
        calc_stats=False,
        use_pbar=False,
    )

    tile_slices = [(0, 6, 0, 6), (0, 6, 6, 12), (6, 12, 0, 6), (6, 12, 6, 12)]
    t_arr = _mosaic_tile_outputs(out_tiles, tile_slices, (12, 12), np.uint8)
    np.testing.assert_array_equal(t_arr, g_arr)
    assert t_arr[1, 1] == 0  # outside fill_mask cleared to nodata
    assert t_arr[0, 11] == 4 or t_arr[11, 0] == 34  # unseeded EEZ tiles filled

    # Temporary workspace inside work_parent was cleaned up automatically
    assert work_parent.exists()
    assert list(work_parent.iterdir()) == []


def test_region_growing_fill_tiled_sparse_tile_subset(tmp_path, eez_tiles):
    """A sparse L-shaped subset of the tiles (one omitted) fills with n_cores=-1."""
    reg_tiles, msk_tiles = eez_tiles
    # Sparse L-shaped subset (3 of 4 tiles, omitting tile 2) with n_cores=-1
    sparse_out = [tmp_path / f"sparse_out_{i}.tif" for i in (0, 1, 3)]
    ic_fill.region_growing_fill_tiled(
        [reg_tiles[0], reg_tiles[1], reg_tiles[3]],
        [msk_tiles[0], msk_tiles[1], msk_tiles[3]],
        sparse_out,
        n_cores=-1,
        calc_stats=False,
        use_pbar=False,
    )
    with rasterio.open(sparse_out[1]) as s_tr:
        tr_arr = s_tr.read(1)
        assert np.all(np.isin(tr_arr, [4, 34]))


def test_region_growing_fill_tiled_argument_errors(tmp_path, eez_tiles):
    """Empty or mismatched tile lists and invalid parameters raise."""
    reg_tiles, msk_tiles = eez_tiles
    # Validation errors
    err_outs = [tmp_path / f"rgt_err_{i}.tif" for i in range(4)]
    with pytest.raises(rsgispy.RSGISPyException, match="empty"):
        ic_fill.region_growing_fill_tiled([], [], [])
    with pytest.raises(rsgispy.RSGISPyException, match="same length"):
        ic_fill.region_growing_fill_tiled(reg_tiles, msk_tiles[:2], err_outs)
    with pytest.raises(rsgispy.RSGISPyException, match="max_sweeps"):
        ic_fill.region_growing_fill_tiled(
            reg_tiles, msk_tiles, err_outs, max_sweeps=-1
        )
    with pytest.raises(rsgispy.RSGISPyException, match="connectivity"):
        ic_fill.region_growing_fill_tiled(
            reg_tiles, msk_tiles, err_outs, connectivity=6
        )
    with pytest.raises(rsgispy.RSGISPyException, match="max_iters"):
        ic_fill.region_growing_fill_tiled(
            reg_tiles, msk_tiles, err_outs, max_iters=-2
        )


def test_region_growing_fill_tiled_tile_grid_errors(tmp_path, eez_tiles):
    """Overlapping, unaligned, mixed-CRS and seedless tile sets raise."""
    reg_tiles, msk_tiles = eez_tiles
    err_outs = [tmp_path / f"rgt_err_{i}.tif" for i in range(4)]
    # Overlapping tile check
    ov_reg = tmp_path / "ov_reg.tif"
    ov_msk = tmp_path / "ov_msk.tif"
    _write_raster(
        ov_reg,
        np.zeros((1, 6, 6), dtype=np.uint8),
        origin=(30.0, 120.0),
        pixel_size=(10.0, 10.0),
        dtype="uint8",
        nodata=0,
    )
    _write_raster(
        ov_msk,
        np.ones((1, 6, 6), dtype=np.uint8),
        origin=(30.0, 120.0),
        pixel_size=(10.0, 10.0),
        dtype="uint8",
        nodata=0,
    )
    with pytest.raises(rsgispy.RSGISPyException, match="overlap"):
        ic_fill.region_growing_fill_tiled(
            [reg_tiles[0], ov_reg],
            [msk_tiles[0], ov_msk],
            err_outs[:2],
        )

    # Unaligned pixel grid origin
    unaligned_reg = tmp_path / "unaligned_reg.tif"
    unaligned_msk = tmp_path / "unaligned_msk.tif"
    _write_raster(
        unaligned_reg,
        np.zeros((1, 6, 6), dtype=np.uint8),
        origin=(63.0, 120.0),
        pixel_size=(10.0, 10.0),
        dtype="uint8",
        nodata=0,
    )
    _write_raster(
        unaligned_msk,
        np.ones((1, 6, 6), dtype=np.uint8),
        origin=(63.0, 120.0),
        pixel_size=(10.0, 10.0),
        dtype="uint8",
        nodata=0,
    )
    with pytest.raises(rsgispy.RSGISPyException, match="aligned"):
        ic_fill.region_growing_fill_tiled(
            [reg_tiles[0], unaligned_reg],
            [msk_tiles[0], unaligned_msk],
            err_outs[:2],
        )

    # Different CRS between tiles
    crs_reg = tmp_path / "crs_reg.tif"
    crs_msk = tmp_path / "crs_msk.tif"
    _write_raster(
        crs_reg,
        np.zeros((1, 6, 6), dtype=np.uint8),
        origin=(60.0, 120.0),
        pixel_size=(10.0, 10.0),
        crs="EPSG:32631",
        dtype="uint8",
        nodata=0,
    )
    _write_raster(
        crs_msk,
        np.ones((1, 6, 6), dtype=np.uint8),
        origin=(60.0, 120.0),
        pixel_size=(10.0, 10.0),
        crs="EPSG:32631",
        dtype="uint8",
        nodata=0,
    )
    with pytest.raises(rsgispy.RSGISPyException, match="CRS"):
        ic_fill.region_growing_fill_tiled(
            [reg_tiles[0], crs_reg],
            [msk_tiles[0], crs_msk],
            err_outs[:2],
        )

    # No valid seeds across all tiles
    with pytest.raises(rsgispy.RSGISPyException, match="No valid seed"):
        ic_fill.region_growing_fill_tiled(
            [reg_tiles[1], reg_tiles[2]],
            [msk_tiles[1], msk_tiles[2]],
            err_outs[:2],
            use_pbar=False,
        )


def test_calc_fill_regions_knn_nan_fill_val_and_int_clamp(tmp_path):
    ref_arr = np.full((8, 8), 300.0, dtype=np.float32)  # exceeds uint8 max 255
    ref_arr[0, 0] = -1.0
    mask_arr = np.ones((8, 8), dtype=np.float32)
    mask_arr[3:5, 3:5] = np.nan

    ref_img = write_raster(tmp_path / "knn_ref.tif", ref_arr, nodata=-1.0, origin=(500000.0, 5800000.0))
    msk_img = write_raster(tmp_path / "knn_msk.tif", mask_arr, origin=(500000.0, 5800000.0))
    out_img = str(tmp_path / "knn_out.tif")

    ic_fill.calc_fill_regions_knn(
        in_ref_img=ref_img,
        in_fill_regions_img=msk_img,
        output_img=out_img,
        ref_no_data=-1.0,
        fill_region_val=float("nan"),
        k=3,
        summary=rsgispy.SUMTYPE_MEAN,
        datatype=rsgispy.TYPE_8UINT,
        use_pbar=False,
    )
    with rasterio.open(out_img) as dst:
        out_arr = dst.read(1)
        assert out_arr.dtype == np.uint8
        # Filled NaN region clamped safely to 255 rather than wrapping mod 256
        assert np.all(out_arr[3:5, 3:5] == 255)
        assert out_arr[0, 0] == 0


def test_calc_fill_regions_external_knn_multiband_and_subset(tmp_path):
    """Test multi-band external DataFrame KNN fill and partial band targeting."""
    import pandas as pd

    # Predictor raster: 2 bands (f1, f2), 6x6
    vals_arr = np.zeros((2, 6, 6), dtype=np.float32)
    vals_arr[0, :, :3] = 10.0
    vals_arr[1, :, :3] = 20.0
    vals_arr[0, :, 3:] = 100.0
    vals_arr[1, :, 3:] = 200.0
    vals_img = write_raster(
        tmp_path / "values.tif",
        vals_arr,
        nodata=-9999.0,
        band_names=["f1", "f2"],
    )

    # Target raster: 3 bands; middle rows are masked to be filled
    in_arr = np.full((3, 6, 6), 5.0, dtype=np.float32)
    in_arr[0, :, :] = 7.0
    in_arr[1, 2:4, :] = -9999.0
    in_arr[2, 2:4, :] = -9999.0
    in_img = write_raster(
        tmp_path / "target_in.tif",
        in_arr,
        nodata=-9999.0,
        band_names=["keep_b1", "t_a", "t_b"],
    )

    msk_arr = np.zeros((1, 6, 6), dtype=np.uint8)
    msk_arr[0, 2:4, :] = 1
    msk_img = write_raster(tmp_path / "fill_msk.tif", msk_arr, dtype="uint8", nodata=0)

    ref_df = pd.DataFrame(
        {
            "f1": [10.0, 11.0, 10.0, 100.0, 101.0, 99.0, np.nan],
            "f2": [20.0, 20.0, 21.0, 200.0, 199.0, 200.0, 50.0],
            "t_a": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 999.0],
            "t_b": [4.0, 5.0, 6.0, 40.0, 50.0, 60.0, 999.0],
        }
    )

    # 1) Partial band subset: fill bands [2, 3], preserve band 1 verbatim
    out_sub = str(tmp_path / "filled_subset.tif")
    with pytest.warns(UserWarning, match="non-finite"):
        ic_fill.calc_fill_regions_external_knn(
            input_img=in_img,
            in_values_img=vals_img,
            output_img=out_sub,
            ref_df=ref_df,
            fill_cols=["t_a", "t_b"],
            dist_cols=["f1", "f2"],
            in_fill_regions_img=msk_img,
            fill_region_val=1,
            fill_bands=[2, 3],
            k=3,
            summary=rsgispy.SUMTYPE_MEAN,
            calc_stats=True,
            use_pbar=False,
        )

    with rasterio.open(out_sub) as dst:
        out = dst.read()
        assert dst.count == 3
        assert list(dst.descriptions) == ["keep_b1", "t_a", "t_b"]
        # Band 1 untouched even inside fill mask
        assert np.allclose(out[0], 7.0)
        # Outside fill mask untouched
        assert np.allclose(out[1, :2, :], 5.0)
        assert np.allclose(out[2, 4:, :], 5.0)
        # Inside fill mask left cols -> mean([1,2,3])=2, mean([4,5,6])=5
        assert np.allclose(out[1, 2:4, :3], 2.0)
        assert np.allclose(out[2, 2:4, :3], 5.0)
        # Inside fill mask right cols -> mean([10,20,30])=20, mean([40,50,60])=50
        assert np.allclose(out[1, 2:4, 3:], 20.0)
        assert np.allclose(out[2, 2:4, 3:], 50.0)

    # 2) in_fill_regions_img=None fills nodata gaps directly
    out_nd = str(tmp_path / "filled_nodata.tif")
    df_valid = ref_df.dropna().copy()
    ic_fill.calc_fill_regions_external_knn(
        input_img=in_img,
        in_values_img=vals_img,
        output_img=out_nd,
        ref_df=df_valid,
        fill_cols=["t_a", "t_b"],
        dist_cols=["f1", "f2"],
        in_fill_regions_img=None,
        fill_bands=[2, 3],
        k=3,
        summary=rsgispy.SUMTYPE_MEDIAN,
        use_pbar=False,
    )
    with rasterio.open(out_nd) as dst:
        out2 = dst.read()
        assert np.allclose(out2[0], 7.0)
        assert np.allclose(out2[1, 2:4, :3], 2.0)
        assert np.allclose(out2[2, 2:4, 3:], 50.0)


def test_calc_fill_regions_external_knn_weights_norm_missing_and_parquet(tmp_path):
    """Test distance weighting, normalisation, missing predictors, and file input."""
    import pandas as pd

    # Feature 1 in [0, 1], feature 2 in [0, 10000]
    vals_arr = np.array(
        [
            [[0.0, 0.0], [0.9, 1.0]],
            [[5000.0, 5000.0], [5000.0, 5000.0]],
        ],
        dtype=np.float32,
    )
    # Mark bottom-right predictor pixel nodata
    vals_arr[0, 1, 1] = -9999.0
    vals_img = write_raster(tmp_path / "vals.tif", vals_arr, nodata=-9999.0)

    in_arr = np.full((1, 2, 2), -9999.0, dtype=np.float32)
    in_img = write_raster(tmp_path / "in.tif", in_arr, nodata=-9999.0)

    # Reference samples:
    # Exact match at (0.0, 5000.0) -> 100
    # Close in f1 (0.1, 5000.0) vs close in unnormalised f2 (0.9, 5000.001)
    ref_df = pd.DataFrame(
        {
            "f1": [0.0, 0.1, 0.9, 0.95],
            "f2": [5000.0, 5000.0, 5000.001, 6000.0],
            "y": [100.0, 20.0, 10.0, 40.0],
        }
    )
    ref_csv = tmp_path / "ref.csv"
    ref_df.to_csv(ref_csv, index=False)

    # Distance weighted with k=2: exact distance-0 match at (0,0) must give 100.0
    out_dw = str(tmp_path / "out_dw.tif")
    ic_fill.calc_fill_regions_external_knn(
        input_img=in_img,
        in_values_img=vals_img,
        output_img=out_dw,
        ref_df=ref_csv,
        fill_cols=["y"],
        dist_cols=["f1", "f2"],
        k=2,
        summary=rsgispy.SUMTYPE_MEAN,
        distance_weighted=True,
        normalise_dist=True,
        use_pbar=False,
    )
    with rasterio.open(out_dw) as dst:
        arr = dst.read(1)
        assert np.isclose(arr[0, 0], 100.0)
        # Pixel (1,0) at (0.9, 5000) matches (0.9, 5000.001) closest -> dominated by 10.0
        assert arr[1, 0] < 25.0
        # Missing predictor at (1,1) receives nodata
        assert np.isclose(arr[1, 1], -9999.0)

    # Categorical mode weighting test
    ref_cls = pd.DataFrame(
        {
            "f1": [0.0, 0.8, 0.9],
            "f2": [5000.0, 5000.0, 5000.0],
            "cls": [2, 1, 1],
        }
    )
    out_mode = str(tmp_path / "out_mode.tif")
    ic_fill.calc_fill_regions_external_knn(
        input_img=in_img,
        in_values_img=vals_img,
        output_img=out_mode,
        ref_df=ref_cls,
        fill_cols=["cls"],
        dist_cols=["f1", "f2"],
        k=3,
        summary=rsgispy.SUMTYPE_MODE,
        distance_weighted=True,
        datatype=rsgispy.TYPE_8UINT,
        no_data_val=0,
        use_pbar=False,
    )
    with rasterio.open(out_mode) as dst:
        carr = dst.read(1)
        assert carr.dtype == np.uint8
        assert carr[0, 0] == 2
        assert carr[1, 0] == 1
        assert carr[1, 1] == 0


def test_calc_fill_regions_external_knn_errors_and_offset(tmp_path):
    """Test error validation and overlapping extent intersection."""
    import pandas as pd

    vals_arr = np.ones((2, 6, 6), dtype=np.float32)
    in_arr = np.full((2, 4, 4), -99.0, dtype=np.float32)
    vals_img = write_raster(
        tmp_path / "vals_big.tif",
        vals_arr,
        origin=(0.0, 60.0),
        pixel_size=(10.0, 10.0),
        nodata=-99.0,
    )
    in_img = write_raster(
        tmp_path / "in_sub.tif",
        in_arr,
        origin=(10.0, 50.0),
        pixel_size=(10.0, 10.0),
        nodata=-99.0,
    )
    ref_df = pd.DataFrame({"d1": [1.0, 1.0], "d2": [1.0, 1.0], "f1": [4.0, 6.0], "f2": [8.0, 10.0]})
    out_p = str(tmp_path / "sub_out.tif")

    ic_fill.calc_fill_regions_external_knn(
        input_img=in_img,
        in_values_img=vals_img,
        output_img=out_p,
        ref_df=ref_df,
        fill_cols=["f1", "f2"],
        dist_cols=["d1", "d2"],
        k=2,
        summary=rsgispy.SUMTYPE_MEAN,
        use_pbar=False,
    )
    with rasterio.open(out_p) as dst:
        assert dst.shape == (4, 4)
        assert np.allclose(dst.read(1), 5.0)
        assert np.allclose(dst.read(2), 9.0)

    # Validation errors
    with pytest.raises(rsgispy.RSGISPyException, match="k must be >= 1"):
        ic_fill.calc_fill_regions_external_knn(
            in_img, vals_img, out_p, ref_df, ["f1", "f2"], ["d1", "d2"], k=0, use_pbar=False
        )
    with pytest.raises(rsgispy.RSGISPyException, match="missing"):
        ic_fill.calc_fill_regions_external_knn(
            in_img, vals_img, out_p, ref_df, ["f1", "nope"], ["d1", "d2"], use_pbar=False
        )
    with pytest.raises(rsgispy.RSGISPyException, match="match"):
        ic_fill.calc_fill_regions_external_knn(
            in_img, vals_img, out_p, ref_df, ["f1"], ["d1", "d2"], use_pbar=False
        )
    with pytest.raises(rsgispy.RSGISPyException, match="distance_weighted"):
        ic_fill.calc_fill_regions_external_knn(
            in_img,
            vals_img,
            out_p,
            ref_df,
            ["f1", "f2"],
            ["d1", "d2"],
            summary=rsgispy.SUMTYPE_MIN,
            distance_weighted=True,
            use_pbar=False,
        )


def test_sample_knn_external_pixels_methods_and_block_invariance(tmp_path):
    """Test histogram (equal/proportional/integer), random, systematic, grid, all, and block invariance."""
    # Skewed continuous target: 90% values in [0, 10), 10% values in [90, 100]
    rng = np.random.default_rng(7)
    fill_band = rng.uniform(0.0, 10.0, size=(1, 40, 40)).astype(np.float32)
    fill_band[0, :4, :] = rng.uniform(90.0, 100.0, size=(4, 40)).astype(np.float32)
    # Mark some nodata only in fill image and some only in values image
    fill_band[0, 39, 39] = -9999.0

    val_arr = np.zeros((2, 40, 40), dtype=np.float32)
    val_arr[0] = fill_band[0] * 2.0
    val_arr[1] = fill_band[0] + 5.0
    val_arr[0, 39, 38] = -9999.0

    fill_img = write_raster(
        tmp_path / "fill.tif", fill_band, nodata=-9999.0, band_names=["target"]
    )
    vals_img = write_raster(
        tmp_path / "vals.tif", val_arr, nodata=-9999.0, band_names=["pred1", "pred2"]
    )
    msk_arr = np.ones((1, 40, 40), dtype=np.uint8)
    msk_arr[0, 38, :] = 0
    msk_img = write_raster(tmp_path / "msk.tif", msk_arr, dtype="uint8", nodata=0)

    # Equal histogram sampling should represent >= 90 values much more than 10%
    df_hist_eq = ic_fill.sample_knn_external_pixels(
        in_fill_img=fill_img,
        in_values_img=vals_img,
        sample_method="histogram",
        n_samples=100,
        n_bins=10,
        hist_weighting="equal",
        rnd_seed=123,
        use_pbar=False,
    )
    assert len(df_hist_eq) == 100
    assert list(df_hist_eq.columns) == ["target", "pred1", "pred2"]
    assert np.all(np.isfinite(df_hist_eq.to_numpy()))
    assert np.all(df_hist_eq["target"] != -9999.0)
    assert np.all(df_hist_eq["pred1"] != -9999.0)
    high_frac_hist = float((df_hist_eq["target"] >= 90.0).mean())
    assert high_frac_hist >= 0.35

    # Compare against uniform random
    df_rand = ic_fill.sample_knn_external_pixels(
        in_fill_img=fill_img,
        in_values_img=vals_img,
        sample_method="random",
        n_samples=100,
        rnd_seed=123,
        use_pbar=False,
    )
    assert len(df_rand) == 100
    assert high_frac_hist > float((df_rand["target"] >= 90.0).mean())

    # Block-size invariance for histogram & random sampling
    prev_bs = rsgispy.imageprocess.get_default_block_size()
    try:
        rsgispy.imageprocess.set_default_block_size(16)
        df_bs16 = ic_fill.sample_knn_external_pixels(
            fill_img, vals_img, sample_method="histogram", n_samples=80, n_bins=10, rnd_seed=99, use_pbar=False
        )
        rsgispy.imageprocess.set_default_block_size(64)
        df_bs64 = ic_fill.sample_knn_external_pixels(
            fill_img, vals_img, sample_method="histogram", n_samples=80, n_bins=10, rnd_seed=99, use_pbar=False
        )
        assert df_bs16.equals(df_bs64)
    finally:
        rsgispy.imageprocess.set_default_block_size(prev_bs)

    # Proportional histogram + val_range + include_xy + mask + parquet output
    out_pq = tmp_path / "samples.csv"
    df_prop = ic_fill.sample_knn_external_pixels(
        fill_img,
        vals_img,
        sample_method="histogram",
        n_samples=60,
        bin_size=10.0,
        val_range=(0.0, 100.0),
        hist_weighting="proportional",
        in_msk_img=msk_img,
        img_msk_val=1,
        include_xy=True,
        rnd_seed=42,
        out_file=out_pq,
        use_pbar=False,
    )
    assert out_pq.exists()
    assert len(df_prop) == 60
    assert list(df_prop.columns) == ["target", "pred1", "pred2", "x", "y"]

    # Categorical integer_bins + samples_per_bin
    cat_arr = np.ones((1, 20, 20), dtype=np.int32)
    cat_arr[0, :5, :] = 2
    cat_img = write_raster(tmp_path / "cat.tif", cat_arr, dtype="int32", nodata=0)
    val_cat_img = write_raster(
        tmp_path / "val_cat.tif", np.ones((1, 20, 20), dtype=np.float32), nodata=-9999.0
    )
    df_int = ic_fill.sample_knn_external_pixels(
        cat_img,
        val_cat_img,
        fill_cols=["cls"],
        dist_cols=["v1"],
        sample_method="histogram",
        integer_bins=True,
        samples_per_bin=15,
        rnd_seed=42,
        use_pbar=False,
    )
    assert len(df_int) == 30
    assert (df_int["cls"] == 1).sum() == 15
    assert (df_int["cls"] == 2).sum() == 15

    # Systematic, grid, and all modes
    df_sys = ic_fill.sample_knn_external_pixels(
        cat_img, val_cat_img, fill_cols=["cls"], dist_cols=["v1"], sample_method="systematic", pxl_n_sample=20, use_pbar=False
    )
    assert len(df_sys) == 20
    df_grid = ic_fill.sample_knn_external_pixels(
        cat_img, val_cat_img, fill_cols=["cls"], dist_cols=["v1"], sample_method="grid", grid_step=(5, 4), use_pbar=False
    )
    assert len(df_grid) == (20 // 5) * (20 // 4)
    df_all = ic_fill.sample_knn_external_pixels(
        cat_img, val_cat_img, fill_cols=["cls"], dist_cols=["v1"], sample_method="all", use_pbar=False
    )
    assert len(df_all) == 400


def test_sample_and_external_knn_roundtrip(tmp_path):
    """End-to-end test: sample reference DataFrame from valid areas and fill masked gap."""
    yy, xx = np.mgrid[0:24, 0:24].astype(np.float32)
    pred = np.stack([xx / 23.0, yy / 23.0], axis=0)
    truth = np.stack([10.0 * pred[0] + 20.0 * pred[1], 50.0 - 15.0 * pred[0]], axis=0)

    gap_mask = np.zeros((1, 24, 24), dtype=np.uint8)
    gap_mask[0, 8:14, 8:14] = 1
    valid_sample_mask = (1 - gap_mask).astype(np.uint8)

    corrupted = truth.copy()
    corrupted[:, 8:14, 8:14] = -9999.0

    pred_img = write_raster(tmp_path / "rt_pred.tif", pred, nodata=-9999.0, band_names=["px", "py"])
    truth_img = write_raster(
        tmp_path / "rt_in.tif", corrupted, nodata=-9999.0, band_names=["b_a", "b_b"]
    )
    gap_img = write_raster(tmp_path / "rt_gap.tif", gap_mask, dtype="uint8", nodata=255)
    smpl_msk_img = write_raster(
        tmp_path / "rt_smpl_msk.tif", valid_sample_mask, dtype="uint8", nodata=0
    )

    ref_df = ic_fill.sample_knn_external_pixels(
        in_fill_img=truth_img,
        in_values_img=pred_img,
        sample_method="histogram",
        n_samples=300,
        n_bins=12,
        in_msk_img=smpl_msk_img,
        img_msk_val=1,
        rnd_seed=42,
        use_pbar=False,
    )

    out_img = str(tmp_path / "rt_filled.tif")
    ic_fill.calc_fill_regions_external_knn(
        input_img=truth_img,
        in_values_img=pred_img,
        output_img=out_img,
        ref_df=ref_df,
        fill_cols=["b_a", "b_b"],
        dist_cols=["px", "py"],
        in_fill_regions_img=gap_img,
        fill_region_val=1,
        k=3,
        summary=rsgispy.SUMTYPE_MEAN,
        distance_weighted=True,
        use_pbar=False,
    )

    with rasterio.open(out_img) as dst:
        filled = dst.read()
        # Non-gap pixels must be bit-exact with input
        outside = gap_mask[0] == 0
        assert np.array_equal(filled[:, outside], corrupted[:, outside])
        # Inside gap must closely approximate smooth ground truth
        inside = gap_mask[0] == 1
        mae = np.mean(np.abs(filled[:, inside] - truth[:, inside]))
        assert mae < 2.5


def test_calc_fill_regions_external_knn_node_parity_and_subset(tmp_path):
    """Node output matches calc_fill_regions_external_knn (subset fill/dist bands, weights, norm)."""
    import pandas as pd
    from rsgispy.imageprocess import DiskSink, RasterSource, TileGraph, infer_node_meta

    rng = np.random.default_rng(11)
    # 3-band predictor raster: dist_bands=[3, 1] maps to f_a, f_b
    vals_arr = rng.uniform(0.0, 50.0, size=(3, 12, 12)).astype(np.float32)
    vals_arr[2, :, :6] = 10.0
    vals_arr[0, :, :6] = 2000.0
    vals_arr[2, :, 6:] = 40.0
    vals_arr[0, :, 6:] = 8000.0
    vals_arr[0, 11, 11] = -9999.0  # missing predictor pixel

    in_arr = np.full((3, 12, 12), 7.0, dtype=np.float32)
    in_arr[1, 4:8, :] = -9999.0
    in_arr[2, 4:8, :] = -9999.0

    vals_img = write_raster(
        tmp_path / "node_vals.tif", vals_arr, nodata=-9999.0, band_names=["f_b", "unused", "f_a"]
    )
    in_img = write_raster(
        tmp_path / "node_in.tif", in_arr, nodata=-9999.0, band_names=["keep", "", ""]
    )
    msk_arr = np.zeros((1, 12, 12), dtype=np.uint8)
    msk_arr[0, 4:8, :] = 1
    msk_img = write_raster(tmp_path / "node_msk.tif", msk_arr, dtype="uint8", nodata=0)

    ref_df = pd.DataFrame(
        {
            "f_a": [10.0, 11.0, 9.5, 40.0, 41.0, 39.0],
            "f_b": [2000.0, 2100.0, 1950.0, 8000.0, 7900.0, 8100.0],
            "t1": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
            "t2": [100.0, 105.0, 110.0, 200.0, 210.0, 220.0],
        }
    )

    ref_out = str(tmp_path / "ref_out.tif")
    ic_fill.calc_fill_regions_external_knn(
        input_img=in_img,
        in_values_img=vals_img,
        output_img=ref_out,
        ref_df=ref_df,
        fill_cols=["t1", "t2"],
        dist_cols=["f_a", "f_b"],
        in_fill_regions_img=msk_img,
        fill_region_val=1,
        fill_bands=[2, 3],
        dist_bands=[3, 1],
        k=3,
        summary=rsgispy.SUMTYPE_MEAN,
        distance_weighted=True,
        normalise_dist=True,
        datatype=rsgispy.TYPE_32FLOAT,
        calc_stats=False,
        use_pbar=False,
    )

    src_node = RasterSource(in_img, dtype=np.float32)
    val_node = RasterSource(vals_img, dtype=np.float32)
    reg_node = RasterSource(msk_img, dtype=np.uint8)
    fill_node = ic_fill.calc_fill_regions_external_knn_node(
        source=src_node,
        values_source=val_node,
        ref_df=ref_df,
        fill_cols=["t1", "t2"],
        dist_cols=["f_a", "f_b"],
        fill_regions_source=reg_node,
        fill_region_val=1,
        fill_bands=[2, 3],
        dist_bands=[3, 1],
        k=3,
        summary=rsgispy.SUMTYPE_MEAN,
        distance_weighted=True,
        normalise_dist=True,
        out_dtype=rsgispy.TYPE_32FLOAT,
    )

    meta = infer_node_meta(fill_node)
    assert meta.n_bands == 3
    assert meta.band_names == ("keep", "t1", "t2")
    assert meta.dtype == np.dtype(np.float32)
    assert meta.nodata == -9999.0

    node_out = str(tmp_path / "node_out.tif")
    TileGraph(
        DiskSink(
            fill_node,
            node_out,
            datatype=rsgispy.TYPE_32FLOAT,
            calc_stats=False,
        ),
        block_size=5,
    ).run(use_pbar=False)

    with rasterio.open(ref_out) as d_ref, rasterio.open(node_out) as d_node:
        assert np.allclose(d_ref.read(), d_node.read(), equal_nan=True)
        assert d_ref.descriptions == d_node.descriptions


def test_calc_fill_regions_external_knn_node_in_memory_pipeline_and_halo(tmp_path):
    """Chain ArraySource + BandMathOp + StackBands -> external KNN node -> median_filter_node -> MemorySink."""
    import pandas as pd
    from rsgispy.imagefilter.stats import median_filter_node
    from rsgispy.imageprocess import (
        ArraySource,
        BandMathOp,
        MemorySink,
        SelectBands,
        StackBands,
        TileGraph,
        infer_node_meta,
    )

    yy, xx = np.mgrid[0:16, 0:16].astype(np.float32)
    b1 = xx + 1.0
    b2 = yy + 1.0
    target = 2.0 * b1 + 3.0 * b2
    corrupted = target.copy()
    corrupted[5:10, 5:10] = -9999.0

    # Sample reference points from known region outside the gap
    valid = corrupted != -9999.0
    ref_df = pd.DataFrame(
        {
            "target": target[valid].ravel(),
            "b1": b1[valid].ravel(),
            "feat_sum": (b1 + b2)[valid].ravel(),
        }
    )

    raw_src = ArraySource(corrupted, nodata=-9999.0, dtype=np.float32)
    pred_base = ArraySource(np.stack([b1, b2], axis=0), nodata=-9999.0, dtype=np.float32)
    # Derive predictor bands via SelectBands + BandMathOp without touching disk
    b1_node = SelectBands(pred_base, [1])
    b2_node = SelectBands(pred_base, [2])
    feat_sum = BandMathOp({"x": b1_node, "y": b2_node}, "x + y", nodata=-9999.0)
    predictors = StackBands([b1_node, feat_sum])

    # fill_regions_source=None detects nodata (-9999.0) directly in raw_src
    filled = ic_fill.calc_fill_regions_external_knn_node(
        source=raw_src,
        values_source=predictors,
        ref_df=ref_df,
        fill_cols=["target"],
        dist_cols=["b1", "feat_sum"],
        fill_regions_source=None,
        k=3,
        summary=rsgispy.SUMTYPE_MEAN,
        distance_weighted=True,
        normalise_dist=True,
    )
    meta_filled = infer_node_meta(filled)
    assert meta_filled.band_names == ("target",)
    assert meta_filled.dtype == np.dtype(np.float32)

    # Downstream halo operation verifies halo_y / halo_x alignment and multi-core thread safety
    smoothed = median_filter_node(filled, filter_size=3, no_data_val=-9999.0)

    sink_filled = MemorySink(filled, name="filled")
    sink_smoothed = MemorySink(smoothed, name="smoothed")
    results = TileGraph(
        [sink_filled, sink_smoothed],
        block_size=6,
    ).run(use_pbar=False, n_jobs=2)

    filled_arr = results["filled"][0]
    smoothed_arr = results["smoothed"][0]
    # Non-gap pixels untouched
    assert np.allclose(filled_arr[valid], target[valid])
    # Gap pixels closely approximate the planar target surface
    assert np.mean(np.abs(filled_arr[~valid] - target[~valid])) < 3.5
    # Smoothed output has no nodata gaps left inside
    assert np.all(smoothed_arr != -9999.0)
    assert np.all(np.isfinite(smoothed_arr))

    # Parallel n_jobs=2 must match single-threaded n_jobs=1 bit-for-bit
    single_res = TileGraph(
        [MemorySink(filled, name="filled"), MemorySink(smoothed, name="smoothed")],
        block_size=6,
    ).run(use_pbar=False, n_jobs=1)
    assert np.array_equal(single_res["filled"][0], filled_arr)
    assert np.array_equal(single_res["smoothed"][0], smoothed_arr)

    # Also test reading ref_df from a CSV path on disk
    csv_path = tmp_path / "node_ref.csv"
    ref_df.to_csv(csv_path, index=False)
    filled_csv = ic_fill.calc_fill_regions_external_knn_node(
        source=raw_src,
        values_source=predictors,
        ref_df=csv_path,
        fill_cols=["target"],
        dist_cols=["b1", "feat_sum"],
        k=3,
        distance_weighted=True,
        normalise_dist=True,
    )
    csv_res = TileGraph(
        MemorySink(filled_csv, name="csv_filled"), block_size=8
    ).run(use_pbar=False)
    assert np.allclose(csv_res["csv_filled"][0], filled_arr)


def test_calc_fill_regions_external_knn_node_validation_errors():
    """Node builder and infer_node_meta raise RSGISPyException on invalid arguments."""
    import pandas as pd
    from rsgispy.imageprocess import ArraySource, infer_node_meta

    ref_df = pd.DataFrame({"d1": [1.0, 2.0], "d2": [3.0, 4.0], "y": [10.0, 20.0]})
    arr_f = ArraySource(np.ones((1, 4, 4), dtype=np.float32), nodata=-9999.0)
    arr_v = ArraySource(np.ones((2, 4, 4), dtype=np.float32), nodata=-9999.0)
    arr_int_no_nd = ArraySource(np.ones((1, 4, 4), dtype=np.uint8), nodata=None)

    with pytest.raises(rsgispy.RSGISPyException, match="source must be a TileNode"):
        ic_fill.calc_fill_regions_external_knn_node("not_a_node", arr_v, ref_df, ["y"], ["d1", "d2"])  # type: ignore[arg-type]

    with pytest.raises(rsgispy.RSGISPyException, match="values_source must be a TileNode"):
        ic_fill.calc_fill_regions_external_knn_node(arr_f, "not_a_node", ref_df, ["y"], ["d1", "d2"])  # type: ignore[arg-type]

    with pytest.raises(rsgispy.RSGISPyException, match="fill_regions_source must be a TileNode"):
        ic_fill.calc_fill_regions_external_knn_node(
            arr_f, arr_v, ref_df, ["y"], ["d1", "d2"], fill_regions_source="bad"  # type: ignore[arg-type]
        )

    with pytest.raises(rsgispy.RSGISPyException, match="match"):
        ic_fill.calc_fill_regions_external_knn_node(
            arr_f, arr_v, ref_df, ["y"], ["d1", "d2"], dist_bands=[1]
        )

    # Integer source without nodata and without fill_regions_source fails infer_meta
    bad_int_node = ic_fill.calc_fill_regions_external_knn_node(
        arr_int_no_nd, arr_v, ref_df, ["y"], ["d1", "d2"]
    )
    with pytest.raises(rsgispy.RSGISPyException, match="in_no_data"):
        infer_node_meta(bad_int_node)

    # Mismatched dist_cols vs values_source bands fails infer_meta
    bad_val_bands = ic_fill.calc_fill_regions_external_knn_node(
        arr_f, arr_f, ref_df, ["y"], ["d1", "d2"]
    )
    with pytest.raises(rsgispy.RSGISPyException, match="dist_cols"):
        infer_node_meta(bad_val_bands)


