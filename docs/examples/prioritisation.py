"""
Worked example: systematic conservation prioritisation, choosing where to
protect coastal habitats at least cost.

This script is included step by step in the documentation guide
``docs/guides/prioritisation.rst`` and is run end-to-end by the test suite
(``tests/test_prioritisation_example.py``), so the documented code is always
tested.

The coast, costs, targets and zones are INVENTED. A real study must justify
its targets, costs and settings with the people it affects.

Run it on the demonstration data with::

    python prioritisation.py --out-dir outputs

or on your own planning units (with the columns listed in the guide) with::

    python prioritisation.py --units planning_units.gpkg --out-dir outputs
"""

import argparse
import os
from typing import Any, Dict, Optional, Sequence


def make_demo_units(out_file: str, n_cols: int = 20, n_rows: int = 12) -> str:
    """Make 1 km planning units for an invented coast running west to east."""
    import numpy as np
    import rsgispy.vector.create

    x_min, y_min, size = 500000.0, 9100000.0, 1000.0
    bbox = (x_min, x_min + n_cols * size, y_min, y_min + n_rows * size)
    units = rsgispy.vector.create.define_grid(bbox, size, size, 32737)
    centre = units.geometry.centroid
    # Position from 0 to 1, east and north; the sea is to the south.
    east = ((centre.x - bbox[0]) / (bbox[1] - bbox[0])).to_numpy()
    north = ((centre.y - bbox[2]) / (bbox[3] - bbox[2])).to_numpy()
    rng = np.random.default_rng(7)
    offshore = 0.55 + 0.12 * np.sin(7 * east) - north  # > 0 is sea

    def habitat(peak, width, patches):
        amount = np.exp(-(((offshore - peak) / width) ** 2)) * patches
        return np.round(np.where(amount > 0.15, 100 * np.clip(amount, 0, 1), 0), 1)

    noise = rng.uniform(0.6, 1.2, len(units))
    units = units[["geometry"]].copy()
    units["pu"] = np.arange(1, len(units) + 1)
    units["mangrove_ha"] = habitat(-0.02, 0.07, noise * (0.6 + 0.5 * np.sin(9 * east)))
    units["seagrass_ha"] = habitat(0.12, 0.08, noise * (0.5 + 0.5 * np.cos(11 * east)))
    units["reef_ha"] = habitat(0.33, 0.06, noise * (0.5 + 0.5 * np.sin(14 * east + 1)))
    units["nests"] = np.where(
        (np.abs(offshore) < 0.06) & (east > 0.6), rng.integers(0, 6, len(units)), 0
    )
    # Protection costs more near the town in the west.
    town = np.hypot(east - 0.25, north - 0.6)
    units["cost"] = np.round(1 + 9 * np.exp(-((town / 0.25) ** 2)) + rng.random(len(units)), 2)
    units["fishing"] = np.round(np.where(offshore > 0, 10 * np.exp(-3 * town), 0), 2)
    units["protected"] = ((np.abs(east - 0.8) < 0.06) & (np.abs(offshore) < 0.08)).astype(int)
    units["developed"] = (town < 0.09).astype(int)
    units.to_file(out_file, layer="units", driver="GPKG")
    return out_file


def make_planning_units(cover_img: str, class_vals: Dict[str, int], out_file: str) -> str:
    """Make planning units with the area of each class of a land cover map."""
    # [step-0-units]
    import rsgispy.imageutils.metadata as img_meta
    import rsgispy.vector.create
    from rsgispy.zonalstats.polygon import calc_zonal_band_stats

    # A 1 km grid over the image, in its projection.
    units = rsgispy.vector.create.define_grid(
        img_meta.get_img_bbox(cover_img), 1000, 1000,
        img_meta.get_epsg_proj_from_img(cover_img),
    )
    units["pu"] = range(1, len(units) + 1)
    # Count the pixels of each class and convert them to hectares.
    x_res, y_res = img_meta.get_img_res(cover_img)
    pixel_ha = abs(x_res * y_res) / 10000
    for name, val in class_vals.items():
        units = calc_zonal_band_stats(
            units, cover_img, 1, val, val, 0, count_field=f"{name}_ha",
            use_pbar=False,
        )
        units[f"{name}_ha"] *= pixel_ha
    units.to_file(out_file, layer="units", driver="GPKG")
    # [end-step-0-units]
    return out_file


def run_workflow(
    units_vec: str,
    out_dir: str,
    vec_lyr: Optional[str] = "units",
    n_runs: int = 100,
    n_iters: int = 200_000,
    n_jobs: int = 4,
) -> Dict[str, Any]:
    """Run the whole workflow and return its main results."""
    # pylint: disable=too-many-locals,too-many-statements
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    def opath(name: str) -> str:
        return os.path.join(out_dir, name)

    # [step-1-problem]
    import rsgispy.modelling.prioritisation as prio

    targets = {
        "mangrove_ha": 0.3,  # 30 % of all the mangrove
        "seagrass_ha": 0.3,
        "reef_ha": prio.FeatureTarget(0.2, weight=2),
        "nests": prio.FeatureTarget(20, "absolute", min_occurrences=5),
    }
    prob = prio.create_problem(
        units_vec, vec_lyr, targets,
        cost_col="cost",
        lock_in_col="protected",
        lock_out_col="developed",
        pu_id_col="pu",
    )
    print(prio.check_problem(prob))
    # [end-step-1-problem]

    # [step-2-gaps]
    gaps = prio.calc_target_coverage(prob, "protected")
    print(gaps[["target_label", "held_percent", "met"]])
    # [end-step-2-gaps]

    # [step-3-solve]
    sol = prio.solve_problem(prob, gap=0.01)
    print(sol.cost, sol.n_selected, sol.all_targets_met)
    # [end-step-3-solve]

    # [step-4-blm]
    blm_df = prio.calibrate_blm(
        prob,
        n_vals=8,
        solver_kwargs={"gap": 0.02, "time_limit": 60},
        out_table_file=opath("blm.csv"),
        out_plot_file=opath("blm.png"),
        out_vec_file=opath("blm.gpkg"),
        out_vec_lyr="blm",
    )
    print(blm_df[["blm", "cost", "boundary", "n_patches", "knee"]])
    blm = float(blm_df.loc[blm_df["knee"], "blm"].item())
    # [end-step-4-blm]

    # [step-5-solution]
    best = prio.solve_problem(prob, blm, gap=0.02)
    prio.write_solution(
        prob, best, opath("solution.gpkg"), "solution",
        out_settings_file=opath("solution.json"),  # to repeat the run
    )
    coverage = prio.calc_target_coverage(prob, best)
    summary = prio.calc_solution_summary(prob, best)

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    prio.plot_solution(prob, sol, title="Lowest cost", legend_loc="lower left",
                       ax=axs[0])
    prio.plot_solution(prob, best, title="With a boundary penalty",
                       legend_loc="lower left", ax=axs[1])
    fig.savefig(opath("solutions.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    prio.plot_target_coverage(prob, best, out_plot_file=opath("coverage.png"))
    # [end-step-5-solution]

    # [step-6-annealing]
    options = {"n_iters": n_iters, "n_jobs": n_jobs, "rnd_seed": 42}
    spf_df, spf = prio.calibrate_spf(prob, blm, n_runs=n_runs, solver_kwargs=options)
    runs = prio.solve_problem_annealing(
        prio.with_targets(prob, spf=spf), blm, n_runs=n_runs, **options
    )
    freq = prio.calc_selection_frequency(
        prob, runs, opath("frequency.gpkg"), "frequency"
    )
    prio.plot_unit_values(prob, freq, out_plot_file=opath("frequency.png"))
    # [end-step-6-annealing]

    # [step-7-importance]
    important = freq.loc[(freq["sel_freq"] > 0.8) & best.selected, "pu_id"]
    replace = prio.calc_replacement_cost(
        prob, best, pu_ids=important[:10], gap=0.01, use_pbar=False
    )
    rank, steps = prio.calc_priority_rank(prob, best, n_steps=5)
    print(steps[["cost", "n_units", "mean_shortfall"]])
    # [end-step-7-importance]

    # [step-8-robust]
    scenarios, units = prio.run_sensitivity(
        prob, blm,
        n_runs=10,
        cost_error=0.2,
        amount_error={"mangrove_ha": 0.1, "seagrass_ha": 0.3},
        feature_groups={"marine": ["seagrass_ha", "reef_ha"]},
        rnd_seed=42,
        use_pbar=False,
    )
    print(scenarios[["scenario", "cost", "jaccard", "base_targets_met"]])
    locks = prio.calc_lock_cost(prob, blm, solver_kwargs={"gap": 0.01})
    # [end-step-8-robust]

    # [step-9-budget]
    fixed = prio.create_problem(
        units_vec, vec_lyr, targets,
        cost_col="cost", lock_in_col="protected", lock_out_col="developed",
        objective="min_shortfall",
        budget=0.6 * best.cost,
    )
    within = prio.solve_problem(fixed, gap=0.01)
    shortfall = prio.calc_target_coverage(fixed, within)
    print(shortfall[["target_label", "held_percent", "shortfall_prop"]])
    # [end-step-9-budget]

    # [step-10-zones]
    zoned = prio.create_problem(
        units_vec, vec_lyr,
        {
            "mangrove_ha": [0.5, prio.FeatureTarget(0.15, zones=["no_take"])],
            "seagrass_ha": 0.3,
            "reef_ha": prio.FeatureTarget(0.2, zones=["no_take"]),
        },
        zones={
            "no_take": prio.Zone(cost_col="cost", lock_in_col="protected"),
            # 70 % of the benefit, but only some fishing is given up.
            "sustainable_use": prio.Zone(cost_col="fishing", contribution=0.7),
        },
        zone_compat={("no_take", "sustainable_use"): 0.75},
        lock_out_col="developed",
    )
    zone_sol = prio.solve_problem(zoned, blm / 2, gap=0.05, time_limit=60)
    prio.plot_solution(zoned, zone_sol, legend_loc="lower left",
                       out_plot_file=opath("zones.png"))
    adjacency = prio.calc_zone_adjacency(zoned, zone_sol)
    # [end-step-10-zones]
    plt.close("all")
    return {
        "problem": prob, "gaps": gaps, "cheapest": sol, "blm": blm, "blm_df": blm_df,
        "solution": best, "coverage": coverage, "summary": summary, "spf_df": spf_df,
        "runs": runs, "frequency": freq, "replace": replace, "rank": rank,
        "steps": steps, "scenarios": scenarios, "sens_units": units, "locks": locks,
        "within": within, "budget": fixed.budget, "zoned": zoned,
        "zone_solution": zone_sol, "adjacency": adjacency,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Command line interface for the worked example."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    parser.add_argument("--units", default=None, help="Planning units (Default: demo)")
    parser.add_argument("--layer", default="units", help="Layer of the planning units")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    args = parser.parse_args(argv)
    units = args.units
    if units is None:
        os.makedirs(args.out_dir, exist_ok=True)
        units = make_demo_units(os.path.join(args.out_dir, "demo_units.gpkg"))
    run_workflow(units, args.out_dir, args.layer)


if __name__ == "__main__":
    main()
