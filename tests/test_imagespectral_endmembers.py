"""
Tests for :mod:`rsgispy.imagespectral.endmember_extract`: estimating the
number of endmembers (HySime, HFC), extracting endmembers (ATGP, VCA,
N-FINDR) and selecting endmembers after the Pixel Purity Index.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio

import rsgispy
import rsgispy.imageprocess as img_proc
import rsgispy.imagespectral.endmember_extract as ee
import rsgispy.imagespectral.endmembers as em
import rsgispy.imagespectral.unmixing as su

from conftest import make_mixture_scene, spectral_angles, write_raster

MAX_ANGLE = 0.03  # radians (~1.7 degrees)

EXTRACTORS = [
    ee.extract_endmembers_atgp,
    ee.extract_endmembers_vca,
    ee.extract_endmembers_nfindr,
]


@pytest.fixture(name="scene")
def _scene(tmp_path):
    return make_mixture_scene(tmp_path / "mix.tif", shape=(40, 40), noise_sd=0.0005)


@pytest.mark.parametrize("extract_fn", EXTRACTORS)
def test_extraction_recovers_endmembers(scene, extract_fn):
    """Each method recovers the true endmembers within a small spectral angle."""
    out = extract_fn(scene["img"], n_endmembers=4, rnd_seed=1, use_pbar=False)
    assert isinstance(out, pd.DataFrame)
    assert out.shape == (20, 4)
    assert list(out.index) == list(scene["endmembers"].index)
    assert list(out.columns) == [f"endmember_{i}" for i in range(1, 5)]
    angles = spectral_angles(scene["endmembers"], out)
    assert angles.max() < MAX_ANGLE


@pytest.mark.parametrize("extract_fn", EXTRACTORS)
def test_extraction_coords_names_and_no_data(scene, extract_fn):
    """Coordinates point at the selected pixels; no data is never selected."""
    names = ["a", "b", "c", "d"]
    out, coords = extract_fn(
        scene["img"], n_endmembers=4, endmember_names=names, return_coords=True,
        rnd_seed=1, use_pbar=False,
    )
    assert list(out.columns) == names
    assert list(coords.columns) == ["endmember", "row", "col", "x", "y"]
    with rasterio.open(scene["img"]) as src:
        cube = src.read()
        for _, rec in coords.iterrows():
            row, col = int(rec["row"]), int(rec["col"])
            assert not scene["nodata_mask"][row, col]
            np.testing.assert_allclose(out[rec["endmember"]].to_numpy(),
                                       cube[:, row, col], rtol=1e-6)
            x_c, y_c = src.xy(row, col)
            assert (rec["x"], rec["y"]) == pytest.approx((x_c, y_c))


@pytest.mark.parametrize("extract_fn", EXTRACTORS)
def test_extraction_reproducible_across_block_sizes(scene, extract_fn, monkeypatch):
    """A fixed seed gives the same result for any block size and sample size."""
    ref = extract_fn(scene["img"], n_endmembers=4, rnd_seed=5, max_pxls=900,
                     use_pbar=False)
    again = extract_fn(scene["img"], n_endmembers=4, rnd_seed=5, max_pxls=900,
                       use_pbar=False)
    pd.testing.assert_frame_equal(ref, again)
    monkeypatch.setenv(img_proc.ENV_VAR_BLOCK_SIZE, "7")
    small_blocks = extract_fn(scene["img"], n_endmembers=4, rnd_seed=5, max_pxls=900,
                              use_pbar=False)
    pd.testing.assert_frame_equal(ref, small_blocks)


def test_extraction_gain_mask_and_n_endmembers_none(tmp_path, scene):
    """gain divides the spectra; the valid mask is honoured; None uses HySime."""
    out = ee.extract_endmembers_vca(scene["img"], n_endmembers=4, gain=2.0, rnd_seed=1,
                                    use_pbar=False)
    ref = ee.extract_endmembers_vca(scene["img"], n_endmembers=4, rnd_seed=1,
                                    use_pbar=False)
    np.testing.assert_allclose(out.to_numpy() * 2.0, ref.to_numpy(), rtol=1e-6)

    # Mask out every pure pixel of the first endmember: it can no longer be
    # selected as a pure pixel.
    msk = np.ones((40, 40), dtype=np.uint8)
    for row, col in scene["pure"]["em1"]:
        msk[row, col] = 0
    msk_img = write_raster(tmp_path / "msk.tif", msk)
    _, coords = ee.extract_endmembers_atgp(
        scene["img"], n_endmembers=4, valid_msk_img=msk_img, return_coords=True,
        use_pbar=False,
    )
    for _, rec in coords.iterrows():
        assert msk[int(rec["row"]), int(rec["col"])] == 1

    auto = ee.extract_endmembers_nfindr(scene["img"], n_endmembers=None, rnd_seed=1,
                                        use_pbar=False)
    assert auto.shape[1] == 4
    with pytest.raises(rsgispy.RSGISPyException, match="n_endmembers"):
        ee.extract_endmembers_vca(scene["img"], n_endmembers=1, use_pbar=False)
    with pytest.raises(rsgispy.RSGISPyException, match="gain"):
        ee.extract_endmembers_vca(scene["img"], n_endmembers=4, gain=0.0, use_pbar=False)


def test_extracted_endmembers_work_with_existing_tools(tmp_path, scene):
    """The output is a normal endmember table: write, read, plot and unmix it."""
    ems = ee.extract_endmembers_nfindr(scene["img"], n_endmembers=4, rnd_seed=1,
                                       use_pbar=False)
    csv = str(tmp_path / "ems.csv")
    em.write_endmembers_df(ems, csv)
    assert em.are_endmembers_equal(ems, em.read_endmembers_df(csv))
    fig, _ = em.plot_endmembers(ems)
    assert fig is not None
    out = str(tmp_path / "fcls.tif")
    su.spec_unmix_fcls(scene["img"], out, ems, calc_stats=False, use_pbar=False)
    with rasterio.open(out) as src:
        assert src.count == 4 and src.descriptions == tuple(ems.columns)


def test_nfindr_init_options(scene):
    """N-FINDR can start from ATGP (default) or a random selection."""
    atgp = ee.extract_endmembers_nfindr(scene["img"], n_endmembers=4, rnd_seed=2,
                                        use_pbar=False)
    rnd = ee.extract_endmembers_nfindr(scene["img"], n_endmembers=4, init="random",
                                       rnd_seed=2, use_pbar=False)
    assert spectral_angles(scene["endmembers"], atgp).max() < MAX_ANGLE
    assert spectral_angles(scene["endmembers"], rnd).max() < MAX_ANGLE
    with pytest.raises(rsgispy.RSGISPyException, match="init"):
        ee.extract_endmembers_nfindr(scene["img"], n_endmembers=4, init="kmeans",
                                     use_pbar=False)


@pytest.mark.parametrize("n_em", [3, 4, 5])
def test_estimate_n_endmembers(tmp_path, n_em):
    """HySime and HFC estimate the true number on a low-noise scene."""
    from conftest import synthetic_endmembers  # pylint: disable=import-outside-toplevel

    scene = make_mixture_scene(
        tmp_path / f"mix{n_em}.tif", synthetic_endmembers(n_em, 30), shape=(50, 50),
        noise_sd=0.001, rnd_seed=n_em,
    )
    n_hysime, diag_h = ee.estimate_n_endmembers_hysime(scene["img"], rnd_seed=1,
                                                      use_pbar=False)
    assert n_hysime == n_em
    assert {"component", "signal_power", "noise_power", "cost"} <= set(diag_h.columns)
    assert len(diag_h) == 30
    n_hfc, diag_v = ee.estimate_n_endmembers_hfc(scene["img"], rnd_seed=1,
                                                use_pbar=False)
    assert n_hfc == n_em
    assert {"component", "eig_corr", "eig_cov", "threshold", "signal"} <= set(
        diag_v.columns
    )
    with pytest.raises(rsgispy.RSGISPyException, match="false_alarm"):
        ee.estimate_n_endmembers_hfc(scene["img"], false_alarm=1.5, use_pbar=False)


def test_select_ppi_endmembers(tmp_path, scene):
    """PPI workflow: PPI counts, then cluster the purest pixels into endmembers."""
    ppi_img = str(tmp_path / "ppi.tif")
    em.calc_ppi(scene["img"], ppi_img, n_skewers=3000, rnd_seed=3, calc_stats=False,
                use_pbar=False)
    out_vec = str(tmp_path / "ppi_pts.gpkg")
    ems = ee.select_ppi_endmembers(
        scene["img"], ppi_img, 4, min_ppi=20, rnd_seed=3, out_vec_file=out_vec,
        out_vec_lyr="pts", use_pbar=False,
    )
    assert ems.shape == (20, 4)
    assert spectral_angles(scene["endmembers"], ems).max() < 0.05
    pts = gpd.read_file(out_vec, layer="pts")
    assert {"endmember", "ppi", "row", "col"} <= set(pts.columns)
    assert pts["ppi"].min() >= 20
    assert set(pts["endmember"]) == set(ems.columns)
    with pytest.raises(rsgispy.RSGISPyException, match="min_ppi"):
        ee.select_ppi_endmembers(scene["img"], ppi_img, 4, min_ppi=60000,
                                 use_pbar=False)


def test_vca_low_snr_branch(tmp_path, monkeypatch):
    """At low SNR VCA projects onto the (p - 1)-dimensional affine subspace."""
    noisy = make_mixture_scene(tmp_path / "noisy.tif", shape=(40, 40), noise_sd=0.1,
                               n_pure_per_em=10)
    calls = []
    real_svd = np.linalg.svd

    def _svd(mat, *args, **kwargs):
        calls.append(mat.shape)
        return real_svd(mat, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "svd", _svd)
    out = ee.extract_endmembers_vca(noisy["img"], n_endmembers=4, rnd_seed=1,
                                    use_pbar=False)
    # The high-SNR branch would compute a second (uncentred) SVD.
    assert len(calls) == 1
    # Single noisy pixels (noise_sd=0.1): only a loose match is possible.
    assert spectral_angles(noisy["endmembers"], out).max() < 0.35
    with pytest.raises(rsgispy.RSGISPyException, match="max_pxls"):
        ee.extract_endmembers_vca(noisy["img"], n_endmembers=4, max_pxls=0,
                                  use_pbar=False)


@pytest.mark.parametrize("noise_sd", [0.0005, 0.1])  # high- and low-SNR branch
def test_vca_independent_of_svd_signs(tmp_path, monkeypatch, noise_sd):
    """
    Singular vectors are only defined up to sign, and BLAS libraries differ
    (macOS CI with Apple Accelerate gave different pixels): VCA fixes the
    signs, so flipping them gives the same endmembers.
    """
    scene = make_mixture_scene(tmp_path / "s.tif", shape=(40, 40), noise_sd=noise_sd,
                               n_pure_per_em=10)
    ref = ee.extract_endmembers_vca(scene["img"], n_endmembers=4, rnd_seed=1,
                                    use_pbar=False)
    real_svd = np.linalg.svd
    for flips in ([-1, 1, 1, 1], [1, 1, -1, 1], [-1, -1, -1, -1]):

        def _flipped_svd(mat, *args, _flips=flips, **kwargs):
            u_mat, s_vals, vt_mat = real_svd(mat, *args, **kwargs)
            signs = np.ones(u_mat.shape[1])
            signs[: len(_flips)] = _flips
            return u_mat * signs, s_vals, (vt_mat.T * signs).T

        monkeypatch.setattr(np.linalg, "svd", _flipped_svd)
        out = ee.extract_endmembers_vca(scene["img"], n_endmembers=4, rnd_seed=1,
                                        use_pbar=False)
        pd.testing.assert_frame_equal(out, ref)
        monkeypatch.setattr(np.linalg, "svd", real_svd)
