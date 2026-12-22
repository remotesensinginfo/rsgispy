"""
Reading and writing the input files of Marxan (``input.dat``, ``pu.dat``,
``spec.dat``, ``puvspr.dat`` and ``bound.dat``).
"""

import csv
import os
import re
from typing import Any, Dict, List, Optional, Tuple, Union
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

import rsgispy
from rsgispy.modelling.prioritisation._calc import can_calc_boundary
from rsgispy.modelling.prioritisation.problem import (
    PrioritisationProblem,
    create_problem,
)
from rsgispy.modelling.prioritisation.spatial import BoundaryData
from rsgispy.modelling.prioritisation.targets import FeatureTarget
from rsgispy.vectorprocess import VectorInput, read_vec_gdf

PathInput = Union[str, os.PathLike]

_READ_KEYS = (
    "BLM", "PROP", "NUMREPS", "NUMITNS", "NUMTEMP", "STARTTEMP", "COOLFAC",
    "COSTTHRESH", "THRESHPEN1", "THRESHPEN2", "MISSLEVEL", "RANDSEED",
    "INPUTDIR", "PUNAME", "SPECNAME", "PUVSPRNAME", "BOUNDNAME",
)  # fmt: skip


# --- reading -------------------------------------------------------------------


def _read_input_dat(input_file: str) -> Dict[str, str]:
    """Read ``NAME value`` lines."""
    out: Dict[str, str] = {}
    with open(input_file, encoding="utf-8-sig", errors="replace") as fid:
        for line in fid:
            parts = line.strip().split(None, 1)
            # Headings and notes have no upper-case name in front of a value.
            if len(parts) == 2 and re.fullmatch(r"[A-Z][A-Z0-9_]+", parts[0]):
                out[parts[0]] = parts[1].strip().strip('"')
    return out


def _read_table(path: str) -> pd.DataFrame:
    """Read a Marxan table separated by commas, tabs, semicolons or spaces."""
    if not os.path.exists(path):
        raise rsgispy.RSGISPyException(f"The Marxan file does not exist: {path}")
    with open(path, encoding="utf-8-sig", errors="replace") as fid:
        header = fid.readline()
    sep = next((val for val in (",", "\t", ";") if val in header), r"\s+")
    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig", skipinitialspace=True)
    df.columns = [str(col).strip().strip('"').lower() for col in df.columns]
    return df


def _numbers(df: pd.DataFrame, col: Any, path: str, default: float) -> np.ndarray:
    """A numeric column, or the default if it is absent."""
    if col not in df.columns:
        return np.full(len(df), default)
    vals = pd.to_numeric(df[col], errors="coerce")
    if vals.isna().any():
        raise rsgispy.RSGISPyException(
            f"Column '{col}' of {os.path.basename(path)} has missing or non-numeric "
            "values."
        )
    return vals.to_numpy(dtype=np.float64)


def _read_ids(df: pd.DataFrame, path: str) -> np.ndarray:
    """The unique whole-number ``id`` column."""
    if "id" not in df.columns:
        raise rsgispy.RSGISPyException(f"{os.path.basename(path)} has no column 'id'.")
    ids = _numbers(df, "id", path, 0.0).astype(np.int64)
    if len(np.unique(ids)) != len(ids):
        raise rsgispy.RSGISPyException(
            f"{os.path.basename(path)} lists an id more than once."
        )
    return ids


def _positions(ids: np.ndarray, values: np.ndarray, label: str) -> np.ndarray:
    """Positions of identifiers, all of which must be known."""
    pos = pd.Index(ids).get_indexer(values.astype(np.int64))
    if np.any(pos < 0):
        raise rsgispy.RSGISPyException(
            f"{label} names {len(np.unique(values[pos < 0]))} unknown identifiers, "
            f"e.g. {values[pos < 0][0]:g}."
        )
    return pos


def _read_species(path: str) -> Tuple[np.ndarray, List[str], List[FeatureTarget]]:
    """Read ``spec.dat``: identifiers, feature names and targets."""
    df = _read_table(path)
    ids = _read_ids(df, path)
    for col in ("target2", "sepnum", "sepdistance"):
        if np.any(_numbers(df, col, path, 0.0) > 0):
            raise rsgispy.RSGISPyException(
                f"{os.path.basename(path)} uses '{col}', which is not supported."
            )
    prop = _numbers(df, "prop", path, 0.0)
    target = _numbers(df, "target", path, 0.0)
    occur = _numbers(df, "targetocc", path, 0.0)
    # Early versions called the factor fpf.
    spf_col = "spf" if "spf" in df.columns or "fpf" not in df.columns else "fpf"
    spf = _numbers(df, spf_col, path, 0.0)
    if np.any(spf == 0):
        warnings.warn(
            f"{int(np.sum(spf == 0))} features have no species penalty factor, which "
            "Marxan reads as 0: missing their targets costs nothing in annealing. Set "
            "them with with_targets.",
            UserWarning,
            stacklevel=4,
        )
    names: List[str] = []
    for i, spec in enumerate(ids):
        name = f"spec_{spec}"
        if "name" in df.columns and pd.notna(df["name"].iloc[i]):
            name = str(df["name"].iloc[i]).strip() or name
        if name in names or name in _COLUMNS:
            name = f"{name}_{spec}"
        names.append(name)
    rows = [
        FeatureTarget(
            float(prop[i]) if prop[i] > 0 else float(max(target[i], 0.0)),
            "relative" if prop[i] > 0 else "absolute",
            spf=float(spf[i]),
            min_occurrences=int(occur[i]) if occur[i] > 0 else None,
        )
        for i in range(len(ids))
    ]
    return ids, names, rows


#: Columns of the planning units made by :func:`read_marxan_inputs`.
_COLUMNS = ("pu_id", "cost", "lock_in", "lock_out", "start", "geometry")


def _read_amounts(path: str, pu_ids: np.ndarray, spec_ids: np.ndarray) -> np.ndarray:
    """Read ``puvspr.dat`` as units by features."""
    df = _read_table(path)
    if df.shape[1] != 3:
        raise rsgispy.RSGISPyException(
            f"{os.path.basename(path)} must have the columns species, pu and amount."
        )
    if df.columns[0] == "pu":
        warnings.warn(
            f"The first column of {os.path.basename(path)} is called 'pu', but Marxan "
            "takes the columns by position, as species, pu and amount. They are read "
            "in that order.",
            UserWarning,
            stacklevel=3,
        )
    spec, unit, amount = (_numbers(df, col, path, 0.0) for col in df.columns)
    out = np.zeros((len(pu_ids), len(spec_ids)))
    label = os.path.basename(path)
    np.add.at(
        out, (_positions(pu_ids, unit, label), _positions(spec_ids, spec, label)), amount
    )
    return out


def _read_bound(path: str, pu_ids: np.ndarray) -> BoundaryData:
    """Read ``bound.dat``, adding pairs that are listed more than once."""
    df = _read_table(path)
    if df.shape[1] != 3:
        raise rsgispy.RSGISPyException(
            f"{os.path.basename(path)} must have the columns id1, id2 and boundary."
        )
    one, two, length = (_numbers(df, col, path, 0.0) for col in df.columns)
    if np.any(length < 0):
        raise rsgispy.RSGISPyException("bound.dat has negative boundary lengths.")
    label = os.path.basename(path)
    one, two = _positions(pu_ids, one, label), _positions(pu_ids, two, label)
    n_units = len(pu_ids)
    same = one == two
    exposed = np.bincount(one[same], weights=length[same], minlength=n_units)
    key = np.minimum(one, two) * n_units + np.maximum(one, two)
    pair, index = np.unique(key[~same], return_inverse=True)
    shared = np.bincount(index, weights=length[~same], minlength=len(pair))
    id1, id2 = pair // n_units, pair % n_units
    perimeter = (
        exposed
        + np.bincount(id1, weights=shared, minlength=n_units)
        + np.bincount(id2, weights=shared, minlength=n_units)
    )
    return BoundaryData(
        perimeter=perimeter, exposed=exposed, id1=id1, id2=id2, length=shared
    )


def _read_settings(keys: Dict[str, str]) -> Tuple[float, Dict[str, Any]]:
    """Boundary length modifier and annealing options of ``input.dat``."""

    def value(name: str, default: float) -> float:
        try:
            return float(keys.get(name, default))
        except ValueError as err:
            raise rsgispy.RSGISPyException(
                f"{name} in input.dat is not a number: '{keys[name]}'."
            ) from err

    kwargs: Dict[str, Any] = {
        "n_runs": max(int(value("NUMREPS", 100)), 1),
        "n_iters": max(int(value("NUMITNS", 1_000_000)), 0),
        "n_temps": max(int(value("NUMTEMP", 10_000)), 1),
        "init_prop": value("PROP", 0.0),
    }
    start, cool = value("STARTTEMP", -1.0), value("COOLFAC", 0.0)
    if start > 0 and 0 < cool <= 1:
        kwargs["temperatures"] = (start, max(start * cool ** kwargs["n_temps"], 1e-300))
    if value("COSTTHRESH", 0.0) > 0:
        kwargs["cost_threshold"] = value("COSTTHRESH", 0.0)
        kwargs["threshold_penalty"] = (value("THRESHPEN1", 0), value("THRESHPEN2", 0))
    if 0 < value("MISSLEVEL", 1.0) < 1:
        kwargs["target_tolerance"] = value("MISSLEVEL", 1.0)
    if value("RANDSEED", -1.0) >= 0:
        kwargs["rnd_seed"] = int(value("RANDSEED", -1.0))
    return value("BLM", 0.0), kwargs


def read_marxan_inputs(
    input_file: PathInput,
    vec_file: Optional[VectorInput] = None,
    vec_lyr: Optional[str] = None,
    *,
    vec_id_col: str = "id",
) -> Tuple[PrioritisationProblem, Dict[str, Any]]:
    """
    Read a Marxan project as a prioritisation problem.

    The boundary comes from ``bound.dat``, not from the geometry. Clumping and
    separation (``target2``, ``sepnum``, ``sepdistance``, ``block.dat``) and
    asymmetric connectivity are not supported and raise an error.

    :param input_file: Path of ``input.dat``. The other files are found through
                       its ``INPUTDIR``.
    :param vec_file: Optional layer of the planning units, for maps, areas and
                     patches. Without it the units are points at ``xloc`` and
                     ``yloc``, or have no geometry.
    :param vec_lyr: Layer name.
    :param vec_id_col: Column of the layer with the ``id`` of ``pu.dat``
                       (Default = ``'id'``).
    :return: Tuple of the :class:`PrioritisationProblem` and a dictionary with
             ``blm``, ``solver_kwargs`` for :func:`solve_problem_annealing`
             and ``ignored`` (the names in ``input.dat`` that are not used).

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        prob, opts = prioritisation.read_marxan_inputs("marxan/input.dat")
        sol = prioritisation.solve_problem_annealing(
            prob, opts["blm"], **opts["solver_kwargs"]
        )
    """
    # pylint: disable=too-many-locals
    path = os.fspath(input_file)
    if not os.path.exists(path):
        raise rsgispy.RSGISPyException(f"The Marxan file does not exist: {path}")
    keys = _read_input_dat(path)
    if float(keys.get("ASYMMETRICCONNECTIVITY", 0) or 0) != 0:
        raise rsgispy.RSGISPyException("Asymmetric connectivity is not supported.")
    if keys.get("BLOCKDEFNAME"):
        raise rsgispy.RSGISPyException(
            "The project uses a block definition file (BLOCKDEFNAME), which is not "
            "supported."
        )
    folder = os.path.join(
        os.path.dirname(os.path.abspath(path)),
        keys.get("INPUTDIR", "input").replace("\\", "/"),
    )

    pu_file = os.path.join(folder, keys.get("PUNAME", "pu.dat"))
    units = _read_table(pu_file)
    pu_ids = _read_ids(units, pu_file)
    status = _numbers(units, "status", pu_file, 0.0).astype(np.int64)
    if np.any((status < 0) | (status > 3)):
        raise rsgispy.RSGISPyException("The status in pu.dat must be 0, 1, 2 or 3.")
    spec_ids, names, targets = _read_species(
        os.path.join(folder, keys.get("SPECNAME", "spec.dat"))
    )
    amounts = _read_amounts(
        os.path.join(folder, keys.get("PUVSPRNAME", "puvspr.dat")), pu_ids, spec_ids
    )
    blm, solver_kwargs = _read_settings(keys)

    data = pd.DataFrame(
        {
            "pu_id": pu_ids,
            "cost": _numbers(units, "cost", pu_file, 1.0),
            "lock_in": (status == 2).astype(np.int32),
            "lock_out": (status == 3).astype(np.int32),
            "start": (np.isin(status, (1, 2))).astype(np.int32),
        }
    )
    data = pd.concat([data, pd.DataFrame(amounts, columns=names)], axis=1)
    geometry: Any = np.full(len(data), None)
    crs = None
    if vec_file is not None:
        layer = read_vec_gdf(vec_file, vec_lyr)
        if vec_id_col not in layer.columns:
            raise rsgispy.RSGISPyException(f"The layer has no column '{vec_id_col}'.")
        pos = pd.Index(layer[vec_id_col]).get_indexer(pu_ids)
        if np.any(pos < 0):
            raise rsgispy.RSGISPyException(
                f"The layer has no polygon for {int(np.sum(pos < 0))} planning units."
            )
        geometry, crs = np.asarray(layer.geometry.array)[pos], layer.crs
    elif {"xloc", "yloc"} <= set(units.columns):
        geometry = shapely.points(
            _numbers(units, "xloc", pu_file, 0.0), _numbers(units, "yloc", pu_file, 0.0)
        )
    use_start = bool(np.any(status == 1))
    if use_start and solver_kwargs["init_prop"] > 0:
        warnings.warn(
            "PROP is above 0, so runs start from random units and the units with "
            "status 1 are treated as free.",
            UserWarning,
            stacklevel=2,
        )
        use_start = False
    prob = create_problem(
        gpd.GeoDataFrame(data, geometry=geometry, crs=crs),
        None,
        dict(zip(names, targets)),
        cost_col="cost",
        lock_in_col="lock_in",
        lock_out_col="lock_out",
        init_col="start" if use_start else None,
        pu_id_col="pu_id",
        check_targets=False,
    )
    empty = np.zeros(0, dtype=np.int64)
    bound = BoundaryData(
        np.zeros(len(data)), np.zeros(len(data)), empty, empty, np.zeros(0)
    )
    if keys.get("BOUNDNAME"):
        bound = _read_bound(os.path.join(folder, keys["BOUNDNAME"]), pu_ids)
    elif blm > 0:
        warnings.warn(
            "BLM is above 0, but input.dat names no boundary file (BOUNDNAME), so it "
            "has no effect.",
            UserWarning,
            stacklevel=2,
        )
    prob._cache["boundary"] = bound  # pylint: disable=protected-access
    settings = {
        "blm": blm,
        "solver_kwargs": solver_kwargs,
        "ignored": sorted(set(keys) - set(_READ_KEYS)),
    }
    return prob, settings


# --- writing -------------------------------------------------------------------


def _check_exportable(prob: PrioritisationProblem) -> None:
    """Raise an error for what Marxan's files cannot hold."""
    problems = [
        label
        for label, given in (
            ("management zones", prob.has_zones),
            (f"the '{prob.objective}' objective", prob.objective != "min_set"),
            ("max_cost", prob.max_cost is not None),
            ("linear constraints", len(prob.constraints) > 0),
            ("min_neighbours", prob.min_neighbours is not None),
            ("penalty columns", any(prob.penalties.values())),
            (
                "asymmetric connectivity",
                prob.connectivity is not None and not prob.connectivity.symmetric,
            ),
        )
        if given
    ]
    if problems:
        raise rsgispy.RSGISPyException(
            f"Marxan's input files cannot hold {', '.join(problems)}."
        )


def _marxan_ids(pu_ids: np.ndarray) -> np.ndarray:
    """The identifiers if they are positive whole numbers, otherwise 1, 2, ..."""
    if np.issubdtype(np.asarray(pu_ids).dtype, np.integer) and pu_ids.min() > 0:
        if pu_ids.max() < 2**31:
            return np.asarray(pu_ids, dtype=np.int64)
    return np.arange(1, len(pu_ids) + 1)


def _write_dat(df: pd.DataFrame, path: str) -> None:
    df.to_csv(
        path, index=False, float_format="%.12g", quoting=csv.QUOTE_NONE, lineterminator="\n"
    )


def _boundary_table(
    prob: PrioritisationProblem, ids: np.ndarray, blm: float
) -> Tuple[Optional[pd.DataFrame], float]:
    """The table of ``bound.dat`` and the modifier to use with it."""
    link = prob.connectivity
    if link is None and not can_calc_boundary(prob):
        if blm > 0:
            raise rsgispy.RSGISPyException(
                "The planning units have no usable boundary for a blm above 0."
            )
        return None, blm
    one, two, value = np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    exposed = np.zeros(prob.n_units)
    # Links share the file with the boundary, so both are weighted first.
    scale = 1.0 if link is None else blm
    if scale > 0:
        bnd = prob.boundary
        one, two, value = bnd.id1, bnd.id2, scale * bnd.length
        exposed = scale * prob.edge_factor * bnd.exposed
    if link is not None:
        one = np.concatenate([one, np.minimum(link.id1, link.id2)])
        two = np.concatenate([two, np.maximum(link.id1, link.id2)])
        value = np.concatenate([value, prob.connectivity_weight * link.value])
        blm = 1.0
    key, index = np.unique(one * prob.n_units + two, return_inverse=True)
    value = np.bincount(index, weights=value, minlength=len(key))
    every = np.arange(prob.n_units)
    df = pd.DataFrame(
        {
            "id1": ids[np.concatenate([every, key // prob.n_units]).astype(np.int64)],
            "id2": ids[np.concatenate([every, key % prob.n_units]).astype(np.int64)],
            "boundary": np.concatenate([exposed, value]),
        }
    )
    return df, blm


def write_marxan_inputs(  # pylint: disable=too-many-locals
    prob: PrioritisationProblem,
    out_dir: PathInput,
    blm: float = 0.0,
    *,
    n_runs: int = 100,
    n_iters: int = 1_000_000,
    n_temps: int = 10_000,
    init_prop: float = 0.5,
    rnd_seed: Optional[int] = None,
    scenario: str = "rsgispy",
) -> str:
    """
    Write a problem as a Marxan project: ``input.dat``, the folder ``input``
    with the data files and an empty folder ``output``.

    Marxan needs numeric identifiers and simple names, so
    ``planning_units.csv`` and ``features.csv`` link its identifiers to those
    of the problem. Relative targets are written as amounts. Connectivity is
    added to the boundary file; the modifier is then already applied there and
    ``BLM`` is 1.

    Management zones, fixed-budget objectives, limits, penalty columns and
    asymmetric connectivity cannot be written and raise an error.

    :param prob: The problem.
    :param out_dir: Output folder, created if needed. Existing files with the
                    same names are replaced.
    :param blm: Boundary length modifier.
    :param n_runs: Number of runs (``NUMREPS``).
    :param n_iters: Iterations of each run (``NUMITNS``).
    :param n_temps: Number of temperature steps (``NUMTEMP``).
    :param init_prop: Share of units selected at the start (``PROP``). It is 0
                      if the problem has a starting selection.
    :param rnd_seed: Optional random seed (``RANDSEED``).
    :param scenario: Name in front of Marxan's output files.
    :return: Path of ``input.dat``.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        prioritisation.write_marxan_inputs(prob, "marxan", blm=0.01)
    """
    _check_exportable(prob)
    out_path = os.fspath(out_dir)
    folder = os.path.join(out_path, "input")
    os.makedirs(folder, exist_ok=True)
    os.makedirs(os.path.join(out_path, "output"), exist_ok=True)
    ids = _marxan_ids(prob.pu_ids)

    status = np.zeros(prob.n_units, dtype=np.int64)
    if prob.init_zone is not None:
        status[prob.init_zone > 0] = 1
        init_prop = 0.0
    status[prob.lock_out[:, 0]] = 3
    status[prob.lock_zone > 0] = 2
    units = pd.DataFrame({"id": ids, "cost": prob.cost[:, 0], "status": status})
    centre = shapely.centroid(np.asarray(prob.gdf.geometry.array))
    if not np.any(shapely.is_missing(centre) | shapely.is_empty(centre)):
        units["xloc"], units["yloc"] = shapely.get_x(centre), shapely.get_y(centre)
    _write_dat(units, os.path.join(folder, "pu.dat"))

    species: Dict[int, Dict[str, Any]] = {}
    names: set = set()
    parts = []
    for i, row in enumerate(prob.targets):
        spec = row.group + 1
        if row.kind == "occurrence":
            species[spec]["targetocc"] = int(row.amount)
            continue
        name = re.sub(r"[^A-Za-z0-9]", "", row.label)[:30] or "feature"
        name = name if name not in names else f"{name[:24]}n{spec}"
        names.add(name)
        species[spec] = {
            "id": spec,
            "target": row.amount,
            "targetocc": 0,
            "spf": row.spf,
            "name": name,
            "feature": row.feature,
            "label": row.label,
        }
        line = prob.amounts.getrow(i)
        keep = line.data > 0
        parts.append(
            pd.DataFrame(
                {"species": spec, "pos": line.indices[keep], "amount": line.data[keep]}
            )
        )
    spec_df = pd.DataFrame(list(species.values()))
    _write_dat(
        spec_df[["id", "target", "targetocc", "spf", "name"]],
        os.path.join(folder, "spec.dat"),
    )
    amounts = pd.concat(parts, ignore_index=True)
    amounts["pu"] = ids[amounts["pos"].to_numpy(dtype=np.int64)]
    _write_dat(
        amounts.sort_values(["pu", "species"])[["species", "pu", "amount"]],
        os.path.join(folder, "puvspr.dat"),
    )
    bound, blm = _boundary_table(prob, ids, float(blm))
    if bound is not None:
        _write_dat(bound, os.path.join(folder, "bound.dat"))

    pd.DataFrame({"id": ids, "pu_id": prob.pu_ids}).to_csv(
        os.path.join(out_path, "planning_units.csv"), index=False
    )
    spec_df[["id", "name", "feature", "label"]].to_csv(
        os.path.join(out_path, "features.csv"), index=False
    )

    lines = [
        ("BLM", f"{blm:.12g}"),
        ("PROP", f"{init_prop:g}"),
        ("RANDSEED", -1 if rnd_seed is None else int(rnd_seed)),
        ("NUMREPS", int(n_runs)),
        ("NUMITNS", int(n_iters)),
        ("STARTTEMP", -1),
        ("COOLFAC", 0),
        ("NUMTEMP", int(n_temps)),
        ("COSTTHRESH", 0),
        ("THRESHPEN1", 0),
        ("THRESHPEN2", 0),
        ("INPUTDIR", "input"),
        ("PUNAME", "pu.dat"),
        ("SPECNAME", "spec.dat"),
        ("PUVSPRNAME", "puvspr.dat"),
        *([("BOUNDNAME", "bound.dat")] if bound is not None else []),
        ("SCENNAME", re.sub(r"[^A-Za-z0-9]", "", scenario) or "run"),
        *[
            (f"SAVE{name}", 3)
            for name in ("RUN", "BEST", "SUMMARY", "SCEN", "TARGMET", "SUMSOLN")
        ],
        ("OUTPUTDIR", "output"),
        ("RUNMODE", 1),
        ("MISSLEVEL", 1),
        ("ITIMPTYPE", 0),
        ("HEURTYPE", -1),
        ("CLUMPTYPE", 0),
        ("VERBOSITY", 2),
    ]
    input_file = os.path.join(out_path, "input.dat")
    with open(input_file, "w", encoding="utf-8", newline="\n") as fid:
        fid.write("\n".join(f"{name} {val}" for name, val in lines) + "\n")
    return input_file


__all__ = ["read_marxan_inputs", "write_marxan_inputs"]
