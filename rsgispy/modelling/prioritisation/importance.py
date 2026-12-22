"""
Measures of how important each planning unit is.
"""

import os
from typing import Any, Dict, Optional, Union
import warnings

import numpy as np
import pandas as pd

import rsgispy
from rsgispy.modelling.prioritisation.problem import (
    PrioritisationProblem,
    PrioritisationSolution,
    write_unit_columns,
)


def _unit_frame(
    prob: PrioritisationProblem,
    columns: Dict[str, Any],
    out_vec_file: Optional[Union[str, os.PathLike]],
    out_vec_lyr: Optional[str],
    out_format: Optional[str],
    out_compress: Optional[Union[str, bool]],
) -> pd.DataFrame:
    """Return a table by unit, also writing it with the planning units."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    if out_vec_file is not None:
        write_unit_columns(
            prob, columns, out_vec_file, out_vec_lyr, out_format, out_compress
        )
    df = pd.DataFrame(columns)
    df.insert(0, "pu_id", prob.pu_ids)
    return df


def get_runs(
    sol: PrioritisationSolution,
    feasible_only: bool = True,
    top_prop: Optional[float] = None,
) -> np.ndarray:
    """Positions of the runs to count in a selection frequency."""
    if sol.run_zones is None or sol.run_table is None:
        raise rsgispy.RSGISPyException(
            "A selection frequency needs a solution with several runs, from "
            "solve_problem_annealing or gen_solution_portfolio."
        )
    use = np.ones(len(sol.run_table), dtype=bool)
    if feasible_only:
        use = sol.run_table["all_targets_met"].to_numpy(dtype=bool)
        if not np.any(use):
            raise rsgispy.RSGISPyException(
                "No run meets every target, so there is no selection frequency. "
                "Raise the spf of the missed targets, or use feasible_only=False."
            )
    pos = np.nonzero(use)[0]
    if top_prop is not None:
        if not 0 < top_prop <= 1:
            raise rsgispy.RSGISPyException("top_prop must be above 0, up to 1.")
        score = sol.run_table["score"].to_numpy()[pos]
        number = max(int(np.ceil(top_prop * len(pos))), 1)
        pos = np.sort(pos[np.argsort(score, kind="stable")[:number]])
    return pos


def calc_selection_frequency(
    prob: PrioritisationProblem,
    sol: PrioritisationSolution,
    out_vec_file: Optional[Union[str, os.PathLike]] = None,
    out_vec_lyr: Optional[str] = None,
    *,
    feasible_only: bool = True,
    top_prop: Optional[float] = None,
    out_format: Optional[str] = None,
    out_compress: Optional[Union[str, bool]] = None,
) -> pd.DataFrame:
    """
    Calculate the share of runs that select each planning unit, and with
    management zones that put it in each zone.

    The result shows how useful a unit is for efficient solutions of this
    problem. It is not a reserve network, and a high value does not prove
    that a unit is irreplaceable: its features may also occur elsewhere.

    :param prob: The problem.
    :param sol: A solution with several runs.
    :param out_vec_file: Optional output vector file: the planning units with
                         the extra columns.
    :param out_vec_lyr: Output layer name.
    :param feasible_only: Count only the runs that meet every target
                          (Default = ``True``). ``False`` gives the summed
                          solution as Marxan calculates it.
    :param top_prop: Optional share (0-1) of those runs to count, taking the
                     lowest scores.
    :param out_format: Optional vector driver name.
    :param out_compress: Optional GeoParquet compression.
    :return: DataFrame with one row per unit: ``pu_id``, ``sel_freq`` (0-1)
             and with zones ``freq_<zone>``. Its ``attrs`` hold ``n_runs``
             (the number counted) and ``prop_high`` (the share of units
             selected in over 80 % of them; a high share means there are few
             alternatives).

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        freq = prioritisation.calc_selection_frequency(
            prob, sol, "freq.gpkg", "freq", top_prop=0.5
        )
        print(freq.attrs["n_runs"])
    """
    pos = get_runs(sol, feasible_only, top_prop)
    if len(pos) < min(10, len(sol.run_table)):
        warnings.warn(
            f"The selection frequency is from only {len(pos)} of "
            f"{len(sol.run_table)} runs.",
            UserWarning,
            stacklevel=2,
        )
    runs = sol.run_zones[pos]
    columns: Dict[str, Any] = {"sel_freq": np.mean(runs > 0, axis=0)}
    if prob.has_zones:
        for i, name in enumerate(prob.zone_names):
            columns[f"freq_{name}"] = np.mean(runs == i + 1, axis=0)
    df = _unit_frame(
        prob, columns, out_vec_file, out_vec_lyr, out_format, out_compress
    )
    df.attrs["n_runs"] = int(len(pos))
    df.attrs["prop_high"] = float(np.mean(df["sel_freq"] > 0.8))
    return df
