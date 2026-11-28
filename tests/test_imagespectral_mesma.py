"""
Tests for spectral libraries (:mod:`rsgispy.imagespectral.endmembers`) and
the multi-endmember and endmember-variability unmixing of
:mod:`rsgispy.imagespectral.mesma`: MESMA, library pruning (EAR, MASA, CoB,
IES), AutoMCU, SUnSAL and ELMM.
"""

import importlib.util
import itertools

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from shapely.geometry import box

import rsgispy
import rsgispy.imageprocess as img_proc
import rsgispy.imagespectral.endmembers as em
import rsgispy.imagespectral.mesma as ms
import rsgispy.imagespectral.unmixing as su
from rsgispy.imageprocess import MemorySink, RasterSource, TileGraph

from conftest import make_mixture_scene, synthetic_endmembers, write_raster

N_BANDS = 20


def _library(n_per_class=3, seed=0):
    """A library of 3 classes, each a bundle of scaled/tilted base spectra."""
    base = synthetic_endmembers(3, N_BANDS, names=["veg", "soil", "water"])
    rng = np.random.default_rng(seed)
    cols, classes = {}, []
    for cls in base.columns:
        for k in range(n_per_class):
            tilt = 1.0 + rng.uniform(-0.15, 0.15) * np.linspace(-1, 1, N_BANDS)
            cols[f"{cls}_{k}"] = base[cls].to_numpy() * rng.uniform(0.85, 1.15) * tilt
            classes.append(cls)
    spectra = pd.DataFrame(cols, index=base.index)
    return em.make_spectral_library(spectra, classes)


def _mixed_image(tmp_path, lib, models, shape=(6, 8), seed=1, noise=0.0005):
    """Pixels mixed from given (spectrum names, fractions) models, cycled over the image."""
    rng = np.random.default_rng(seed)
    flat = lib.droplevel("class", axis=1)
    rows, cols = shape
    cube = np.zeros((N_BANDS, rows * cols))
    truth = []
    for idx in range(rows * cols):
        names, fracs = models[idx % len(models)]
        cube[:, idx] = flat[list(names)].to_numpy() @ np.asarray(fracs)
        truth.append((names, fracs))
    cube += rng.normal(0.0, noise, size=cube.shape)
    img = write_raster(tmp_path / "mix.tif", cube.reshape(N_BANDS, rows, cols).astype(
        np.float32), nodata=-9999.0, band_names=list(lib.index))
    return img, truth


# ---------------------------------------------------------------- libraries


def test_spectral_library_roundtrip_and_validation(tmp_path):
    lib = _library()
    assert lib.columns.names == ["class", "spectrum"]
    classes = em.library_classes(lib)
    assert list(classes.unique()) == ["veg", "soil", "water"]
    exts = (".csv", ".parquet") if importlib.util.find_spec("pyarrow") else (".csv",)
    for ext in exts:
        path = str(tmp_path / f"lib{ext}")
        em.write_spectral_library(lib, path)
        back = em.read_spectral_library(path)
        pd.testing.assert_frame_equal(back, lib, check_exact=False)
    halved = em.coerce_spectral_library(lib, gain=2.0)
    np.testing.assert_allclose(halved.to_numpy() * 2.0, lib.to_numpy())
    with pytest.raises(rsgispy.RSGISPyException, match="unique"):
        em.make_spectral_library(lib.droplevel("class", axis=1).iloc[:, [0, 0]],
                                 ["veg", "veg"])
    with pytest.raises(rsgispy.RSGISPyException, match="classes"):
        em.make_spectral_library(lib.droplevel("class", axis=1), ["veg"])


def test_extract_avg_endmembers_library_levels(tmp_path):
    arr = np.zeros((2, 4, 4), dtype=np.float32)
    arr[:, :2, :2] = np.array([0.2, 0.4])[:, None, None]
    arr[:, :2, 2:] = np.array([0.3, 0.5])[:, None, None]
    arr[:, 2:, :] = np.array([0.6, 0.1])[:, None, None]
    img = write_raster(tmp_path / "img.tif", arr, origin=(0.0, 40.0), band_names=["b1", "b2"])
    gdf = gpd.GeoDataFrame(
        {"cls": ["soil", "soil", "water"]},
        geometry=[box(0, 20, 20, 40), box(20, 20, 40, 40), box(0, 0, 40, 20)],
        crs="EPSG:32630",
    )
    per_class = em.extract_avg_endmembers(img, gdf, class_col="cls")
    assert list(per_class.columns) == ["soil", "water"]
    per_poly = em.extract_avg_endmembers(img, gdf, class_col="cls", per="polygon")
    assert list(per_poly.columns) == [("soil", "soil_0"), ("soil", "soil_1"),
                                      ("water", "water_2")]
    np.testing.assert_allclose(per_poly[("soil", "soil_1")].to_numpy(), [0.3, 0.5])
    per_pxl = em.extract_avg_endmembers(img, gdf, class_col="cls", per="pixel")
    assert per_pxl.shape == (2, 16)
    assert set(em.library_classes(per_pxl)) == {"soil", "water"}
    with pytest.raises(rsgispy.RSGISPyException, match="per"):
        em.extract_avg_endmembers(img, gdf, class_col="cls", per="segment")


# ---------------------------------------------------------------- MESMA


def test_mesma_models_table():
    lib = _library(n_per_class=2)
    models = ms.mesma_models(lib, levels=(1, 2))
    # level 1: 6 single spectra; level 2: 3 class pairs x 2 x 2 spectra
    assert len(models) == 6 + 12
    assert list(models.columns) == ["model", "level", "classes", "spectra"]
    assert models["model"].tolist() == list(range(1, 19))
    with pytest.raises(rsgispy.RSGISPyException, match="levels"):
        ms.mesma_models(lib, levels=(4,))


def test_mesma_selects_true_model(tmp_path):
    lib = _library()
    models = [
        (("veg_1", "soil_2"), (0.6, 0.4)),
        (("soil_0", "water_1"), (0.3, 0.7)),
        (("veg_2", "water_0"), (0.8, 0.2)),
        (("veg_0", "soil_1", "water_2"), (0.5, 0.3, 0.2)),
    ]
    img, truth = _mixed_image(tmp_path, lib, models)
    out = str(tmp_path / "mesma.tif")
    # A 3-endmember model is kept only if it lowers the RMSE by 0.002: the noise
    # alone would otherwise always favour 3-endmember models.
    model_tab = ms.mesma(img, out, lib, levels=(2, 3), min_rmse_gain=0.002,
                         calc_stats=False, use_pbar=False)
    with rasterio.open(out) as src:
        assert src.descriptions == ("veg", "soil", "water", "model", "RMSE")
        res = src.read()
    spectra = model_tab.set_index("model")["spectra"]
    n_right = 0
    for idx, (names, fracs) in enumerate(truth):
        row, col = divmod(idx, res.shape[2])
        chosen = spectra[int(res[3, row, col])]
        n_right += set(chosen.split("+")) == set(names)
        frac_by_cls = dict(zip([n.split("_")[0] for n in names], fracs, strict=True))
        for b_idx, cls in enumerate(("veg", "soil", "water")):
            assert res[b_idx, row, col] == pytest.approx(frac_by_cls.get(cls, 0.0), abs=0.05)
    assert n_right / len(truth) > 0.9


def test_mesma_constraints_reject(tmp_path):
    lib = _library()
    img, _ = _mixed_image(tmp_path, lib, [(("veg_0", "soil_0"), (0.5, 0.5))],
                          shape=(2, 2))
    out = str(tmp_path / "m.tif")
    # An impossible RMSE threshold: no model passes, so every pixel is no data.
    ms.mesma(img, out, lib, levels=(2,), max_rmse=1e-9, calc_stats=False, use_pbar=False)
    with rasterio.open(out) as src:
        assert np.all(src.read() == src.nodata)
    # Fractions outside [0.55, 1]: the 50/50 pixels cannot pass.
    ms.mesma(img, out, lib, levels=(2,), min_frac=0.55, max_frac=1.0, calc_stats=False,
             use_pbar=False)
    with rasterio.open(out) as src:
        assert np.all(src.read() == src.nodata)
    # Consecutive residuals: a spike over 3 bands is rejected only with the rule on.
    with rasterio.open(img) as src:
        cube = src.read()
        profile = src.profile
    cube[5:8] += 0.2
    spiky = str(tmp_path / "spiky.tif")
    with rasterio.open(spiky, "w", **profile) as dst:
        dst.write(cube)
    ms.mesma(spiky, out, lib, levels=(2,), max_rmse=None, max_resid=0.1,
             n_consec_bands=3, calc_stats=False, use_pbar=False)
    with rasterio.open(out) as src:
        assert np.all(src.read() == src.nodata)
    ms.mesma(spiky, out, lib, levels=(2,), max_rmse=None, max_resid=None,
             calc_stats=False, use_pbar=False)
    with rasterio.open(out) as src:
        assert not np.any(src.read() == src.nodata)


def test_mesma_two_endmember_equals_brute_force(tmp_path):
    lib = _library(n_per_class=2)
    img, _ = _mixed_image(tmp_path, lib, [(("veg_0", "soil_1"), (0.7, 0.3)),
                                          (("soil_0", "water_1"), (0.4, 0.6))],
                          shape=(3, 4), noise=0.003)
    out = str(tmp_path / "m2.tif")
    ms.mesma(img, out, lib, levels=(2,), solver="sum_to_one", min_frac=None,
             max_frac=None, max_rmse=None, max_resid=None, calc_stats=False,
             use_pbar=False)
    with rasterio.open(out) as src:
        res = src.read()
    with rasterio.open(img) as src:
        cube = src.read().astype(np.float64)
    flat = lib.droplevel("class", axis=1)
    classes = em.library_classes(lib)
    cls_names = list(classes.unique())
    for row, col in itertools.product(range(3), range(4)):
        y_vec = cube[:, row, col]
        best = (np.inf, None, None)
        for c_a, c_b in itertools.combinations(cls_names, 2):
            for s_a in classes.index[classes == c_a]:
                for s_b in classes.index[classes == c_b]:
                    a_mat = np.vstack([flat[s_a], flat[s_b]]).T
                    aug = np.vstack([a_mat, 1e6 * np.ones(2)])
                    frac = np.linalg.lstsq(aug, np.r_[y_vec, 1e6], rcond=None)[0]
                    rmse = np.sqrt(np.mean((y_vec - a_mat @ frac) ** 2))
                    if rmse < best[0]:
                        best = (rmse, (c_a, c_b), frac)
        assert res[4, row, col] == pytest.approx(best[0], abs=1e-5)
        for cls, frac in zip(best[1], best[2], strict=True):
            assert res[cls_names.index(cls), row, col] == pytest.approx(frac, abs=1e-4)


def test_mesma_shade_node_and_block_size(tmp_path, monkeypatch):
    lib = _library()
    img, _ = _mixed_image(tmp_path, lib, [(("veg_0", "soil_0"), (0.45, 0.35))],
                          shape=(9, 9))  # 20 % shade (zero reflectance)
    node = ms.mesma_node(RasterSource(img), lib, levels=(2,), shade="zero")
    ref = TileGraph(MemorySink(node, name="m")).run(use_pbar=False)["m"]
    assert ref.shape[0] == 6  # veg, soil, water, shade, model, RMSE
    np.testing.assert_allclose(ref[3], 0.2, atol=0.02)
    monkeypatch.setenv(img_proc.ENV_VAR_BLOCK_SIZE, "4")
    small = TileGraph(MemorySink(ms.mesma_node(RasterSource(img), lib, levels=(2,),
                                               shade="zero"), name="m")).run(
        use_pbar=False)["m"]
    np.testing.assert_allclose(ref, small, atol=1e-6)
    norm = TileGraph(MemorySink(ms.mesma_node(RasterSource(img), lib, levels=(2,),
                                              shade="zero", shade_normalise=True),
                                name="m")).run(use_pbar=False)["m"]
    np.testing.assert_allclose(norm[0] + norm[1] + norm[2], 1.0, atol=1e-5)
    with pytest.warns(UserWarning, match="models"):
        ms.mesma_node(RasterSource(img), _library(n_per_class=25), levels=(3,),
                      max_models_warn=1000)


# ---------------------------------------------------------------- pruning


def test_ear_masa_cob_and_prune():
    lib = _library(n_per_class=4, seed=3)
    scores = ms.calc_library_ear_masa_cob(lib)
    assert {"class", "ear", "masa", "in_cob", "out_cob", "cobi", "out_ear",
            "out_masa"} <= set(scores.columns)
    assert list(scores.index) == list(lib.columns.get_level_values("spectrum"))
    # In-class spectra are closer than out-of-class ones.
    assert np.all(scores["ear"] < scores["out_ear"])
    assert np.all(scores["masa"] < scores["out_masa"])
    for method in ("ear", "masa", "cob", "cobi"):
        pruned = ms.prune_library(lib, method=method, n_per_class=2)
        assert pruned.shape[1] == 6
        assert sorted(em.library_classes(pruned).value_counts().tolist()) == [2, 2, 2]
    best_ear = ms.prune_library(lib, method="ear", n_per_class=1)
    for cls in ("veg", "soil", "water"):
        cls_scores = scores[scores["class"] == cls]
        assert best_ear[cls].columns[0] == cls_scores["ear"].idxmin()
    # gain scales the thresholds only: the returned spectra keep their units.
    scaled = lib * 10000.0
    pruned_scaled = ms.prune_library(scaled, method="ear", n_per_class=1, gain=10000.0)
    pd.testing.assert_frame_equal(pruned_scaled, best_ear * 10000.0)
    ies_scaled, _ = ms.select_library_ies(scaled, gain=10000.0)
    assert ies_scaled.to_numpy().max() > 100.0
    with pytest.raises(rsgispy.RSGISPyException, match="method"):
        ms.prune_library(lib, method="pca")


def test_select_library_ies():
    lib = _library(n_per_class=5, seed=4)
    pruned, history = ms.select_library_ies(lib)
    assert 3 <= pruned.shape[1] < lib.shape[1]
    assert set(em.library_classes(pruned)) == {"veg", "soil", "water"}
    assert {"iteration", "action", "spectrum", "score"} <= set(history.columns)
    # The greedy additions never lower the score, and the result is as good as
    # classifying with the whole library (two spectra are unclassifiable within
    # the RMSE limit, so the kappa is below 1).
    adds = history[history["action"] == "add"]["score"].to_numpy()
    assert np.all(np.diff(adds) > 0)
    assert history["score"].iloc[-1] == pytest.approx(0.8125)
    rmse_lib, rmse_hist = ms.select_library_ies(lib, criterion="rmse")
    assert rmse_lib.shape[1] >= 3 and len(rmse_hist) >= 3
    with pytest.raises(rsgispy.RSGISPyException, match="criterion"):
        ms.select_library_ies(lib, criterion="f1")


# ---------------------------------------------------------------- AutoMCU


def test_automcu_mean_and_std(tmp_path, monkeypatch):
    lib = _library()
    img, _ = _mixed_image(tmp_path, lib, [(("veg_0", "soil_0", "water_0"), (0.5, 0.3, 0.2))],
                          shape=(7, 7))
    out = str(tmp_path / "mcu.tif")
    ms.automcu(img, out, lib, n_iter=30, rnd_seed=7, calc_stats=False, use_pbar=False)
    with rasterio.open(out) as src:
        assert src.descriptions == ("veg_mean", "soil_mean", "water_mean", "veg_std",
                                    "soil_std", "water_std", "RMSE")
        res = src.read()
    np.testing.assert_allclose(res[0] + res[1] + res[2], 1.0, atol=1e-5)
    np.testing.assert_allclose(res[0], 0.5, atol=0.1)
    assert np.all(res[3:6] > 0.0)  # the bundles vary, so the fractions vary
    monkeypatch.setenv(img_proc.ENV_VAR_BLOCK_SIZE, "3")
    ms.automcu(img, out, lib, n_iter=30, rnd_seed=7, calc_stats=False, use_pbar=False)
    with rasterio.open(out) as src:
        np.testing.assert_allclose(src.read(), res, atol=1e-6)


# ---------------------------------------------------------------- SUnSAL


def test_sunsal_recovers_support(tmp_path):
    base = synthetic_endmembers(6, N_BANDS)
    lib = em.make_spectral_library(base, ["a", "a", "b", "b", "c", "c"])
    rng = np.random.default_rng(2)
    n_pxl = 30
    true = np.zeros((6, n_pxl))
    for idx in range(n_pxl):
        active = rng.choice(6, 2, replace=False)
        true[active, idx] = rng.dirichlet([1.0, 1.0])
    cube = (base.to_numpy() @ true).reshape(N_BANDS, 5, 6)
    img = write_raster(tmp_path / "sp.tif", cube.astype(np.float32))
    node = ms.sunsal_node(RasterSource(img), lib, lambda_=1e-5, sum_to_one=True,
                          max_iter=3000, tol=1e-7)
    res = TileGraph(MemorySink(node, name="s")).run(use_pbar=False)["s"]
    est = res[:6].reshape(6, -1)
    np.testing.assert_allclose(est, true, atol=0.03)
    out = str(tmp_path / "sun.tif")
    ms.sunsal(img, out, lib, lambda_=1e-5, sum_to_one=True, sum_classes=True,
              max_iter=3000, tol=1e-7, calc_stats=False, use_pbar=False)
    with rasterio.open(out) as src:
        assert src.descriptions[:3] == ("a", "b", "c")
        summed = src.read()
    np.testing.assert_allclose(summed[0].ravel(), true[0] + true[1], atol=0.04)


# ---------------------------------------------------------------- ELMM


def test_elmm_matches_fcls_without_variability(tmp_path):
    scene = make_mixture_scene(tmp_path / "e.tif", shape=(6, 6), noise_sd=0.001)
    ems = scene["endmembers"]
    fcls = str(tmp_path / "fcls.tif")
    su.spec_unmix_fcls(scene["img"], fcls, ems, calc_stats=False, use_pbar=False)
    out = str(tmp_path / "elmm.tif")
    ms.elmm(scene["img"], out, ems, lambda_psi=1e8, calc_stats=False, use_pbar=False)
    with rasterio.open(fcls) as s_f, rasterio.open(out) as s_e:
        assert s_e.descriptions[:4] == tuple(ems.columns)
        assert s_e.descriptions[4:8] == tuple(f"{c}_scale" for c in ems.columns)
        f_arr, e_arr = s_f.read(), s_e.read()
    vld = f_arr[0] != -9999.0
    np.testing.assert_allclose(e_arr[:4][:, vld], f_arr[:, vld], atol=1e-3)
    np.testing.assert_allclose(e_arr[4:8][:, vld], 1.0, atol=1e-3)


def test_elmm_recovers_scaling(tmp_path):
    rng = np.random.default_rng(5)
    scaling = rng.uniform(0.7, 1.3, size=(12, 12))
    scene = make_mixture_scene(tmp_path / "es.tif", shape=(12, 12), noise_sd=0.0005,
                               scaling=scaling, n_nodata=0)
    ems = scene["endmembers"]
    fcls = str(tmp_path / "fcls.tif")
    su.spec_unmix_fcls(scene["img"], fcls, ems, calc_stats=False, use_pbar=False)
    out = str(tmp_path / "elmm.tif")
    ms.elmm(scene["img"], out, ems, calc_stats=False, use_pbar=False)
    with rasterio.open(fcls) as s_f, rasterio.open(out) as s_e:
        f_arr, e_arr = s_f.read(), s_e.read()
    truth = scene["abund"]
    fcls_err = np.mean(np.abs(f_arr - truth))
    elmm_err = np.mean(np.abs(e_arr[:4] - truth))
    assert elmm_err < 0.5 * fcls_err
    # The scaling of the dominant endmember follows the true per-pixel scaling.
    dom = np.argmax(truth, axis=0)
    est_scale = np.take_along_axis(e_arr[4:8], dom[None], axis=0)[0]
    assert np.corrcoef(est_scale.ravel(), scaling.ravel())[0, 1] > 0.9
