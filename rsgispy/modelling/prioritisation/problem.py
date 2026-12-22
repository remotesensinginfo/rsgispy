"""
Definition of prioritisation problems: management zones, constraints, the
problem itself and the solution of a problem.
"""

# pylint: disable=too-many-lines
import dataclasses
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
import pandas as pd
import shapely

import rsgispy
import rsgispy.tools.tables
from rsgispy.modelling.prioritisation.spatial import BoundaryData, calc_boundary_data
from rsgispy.modelling.prioritisation.targets import (
    FeatureTarget,
    TargetInput,
    normalise_targets,
)
from rsgispy.vectorprocess import (
    VectorInput,
    finish_vec_output,
    read_vec_gdf,
    validate_columns_exist,
)

try:
    from scipy import sparse
    from scipy.optimize import milp as _milp  # noqa: F401  # pylint: disable=unused-import

    HAVE_SCIPY = True
except ImportError:  # pragma: no cover
    sparse = None  # type: ignore[assignment]
    HAVE_SCIPY = False

#: Objectives, and whether each needs a budget.
OBJECTIVES = {
    "min_set": False,
    "min_shortfall": True,
    "min_largest_shortfall": True,
    "max_features": True,
    "max_utility": True,
}
#: Relative amount by which a target can be missed through rounding.
TARGET_TOL = 1e-6
#: Name of the only zone of a problem without management zones.
SINGLE_ZONE = "selected"


@dataclass(frozen=True)
class Zone:
    """
    A management zone.

    :param cost_col: Column with the cost of putting each planning unit in the
                     zone (Default = a cost of 1 for every unit).
    :param contribution: Share of a feature's amount that counts towards
                         targets in this zone: one number for all features or
                         a dictionary by feature, in which missing features
                         count as 1 (Default = 1).
    :param feature_cols: Dictionary of feature to another column holding its
                         amount in this zone, e.g. after restoration.
    :param lock_in_col: Binary column of units fixed to this zone.
    :param lock_out_col: Binary column of units that cannot be in this zone.

    .. code:: python

        from rsgispy.modelling.prioritisation import Zone

        zones = {
            "no_take": Zone(cost_col="cost_nt", lock_in_col="existing"),
            "sustainable": Zone(
                cost_col="cost_su", contribution={"mangrove_ha": 0.6}
            ),
        }
    """

    cost_col: Optional[str] = None
    contribution: Union[float, Mapping[str, float]] = 1.0
    feature_cols: Mapping[str, str] = field(default_factory=dict)
    lock_in_col: Optional[str] = None
    lock_out_col: Optional[str] = None


@dataclass(frozen=True)
class LinearConstraint:
    """
    A limit on the sum of a column over the selected planning units.

    :param col: Column to sum, or ``None`` to count units.
    :param sense: ``'<='``, ``'>='`` or ``'=='``.
    :param value: The limit.
    :param zones: Optional zones the limit applies to (Default = all).

    .. code:: python

        from rsgispy.modelling.prioritisation import LinearConstraint

        limits = [
            LinearConstraint("fishing_km2", "<=", 200),
            LinearConstraint("in_country_a", ">=", 10),
        ]
    """

    col: Optional[str]
    sense: str
    value: float
    zones: Optional[Sequence[str]] = None

    def __post_init__(self) -> None:
        if self.sense not in ("<=", ">=", "=="):
            raise rsgispy.RSGISPyException(
                f"sense must be '<=', '>=' or '==', not '{self.sense}'."
            )
        if not np.isfinite(self.value):
            raise rsgispy.RSGISPyException("The value of a limit must be finite.")
        if isinstance(self.zones, str):
            object.__setattr__(self, "zones", (self.zones,))


@dataclass(frozen=True)
class TargetRow:
    """
    One target as used by the solvers. ``min_occurrences`` gives a second row
    (``kind="occurrence"``) in the same ``group``.
    """

    label: str
    feature: str
    group: int
    kind: str
    amount: float
    total: float
    prop: Optional[float]
    spf: float
    weight: float
    zones: Tuple[int, ...]


@dataclass(frozen=True)
class PairData:
    """Connectivity between pairs of planning units (positions and values)."""

    id1: np.ndarray
    id2: np.ndarray
    value: np.ndarray
    symmetric: bool = True


@dataclass(frozen=True, eq=False)
class PrioritisationProblem:  # pylint: disable=too-many-instance-attributes
    """
    A prioritisation problem, made by :func:`create_problem`. It cannot be
    changed; :func:`dataclasses.replace` makes a variant.

    Arrays have one row per planning unit and, where given, one column per
    zone. A problem without management zones has one zone named ``selected``.

    :param gdf: The planning units.
    :param pu_ids: Identifier of each unit.
    :param zone_names: Names of the zones.
    :param has_zones: Whether management zones were given.
    :param cost: Cost of each unit in each zone.
    :param targets: The targets, one :class:`TargetRow` each.
    :param amounts: Sparse matrix (targets by units x zones) of the amount
                    that counts towards each target.
    :param feature_totals: Total amount of each feature.
    :param lock_zone: Zone (from 1) each unit is fixed to, or 0.
    :param lock_out: Whether each unit is excluded from each zone.
    :param init_zone: Starting zone of each unit for annealing (0 = not
                      selected), or ``None`` for random starts.
    :param allocate_all: Whether every unit must be in a zone.
    :param zone_compat: Compatibility of each pair of zones.
    :param objective: Name of the objective.
    :param budget: Budget: a number, or one number per zone.
    :param max_cost: Optional limit on the total cost.
    :param penalties: Multiplier of each linear penalty column.
    :param penalty_vals: Values of each linear penalty column.
    :param constraints: The :class:`LinearConstraint` objects.
    :param constraint_vals: Values of the column of each constraint.
    :param min_neighbours: Selected neighbours each selected unit must have.
    :param edge_factor: Share of the exposed edge counted as boundary.
    :param connectivity: Optional pairwise connectivity.
    :param connectivity_weight: Multiplier of the connectivity penalty.
    """

    gdf: Any
    pu_ids: np.ndarray
    zone_names: Tuple[str, ...]
    has_zones: bool
    cost: np.ndarray
    targets: Tuple[TargetRow, ...]
    amounts: Any
    feature_totals: Mapping[str, float]
    lock_zone: np.ndarray
    lock_out: np.ndarray
    init_zone: Optional[np.ndarray] = None
    allocate_all: bool = False
    zone_compat: np.ndarray = field(default_factory=lambda: np.ones((1, 1)))
    objective: str = "min_set"
    budget: Optional[Union[float, Tuple[float, ...]]] = None
    max_cost: Optional[float] = None
    penalties: Mapping[str, float] = field(default_factory=dict)
    penalty_vals: Mapping[str, np.ndarray] = field(default_factory=dict)
    constraints: Tuple[LinearConstraint, ...] = ()
    constraint_vals: Tuple[np.ndarray, ...] = ()
    min_neighbours: Optional[int] = None
    edge_factor: float = 1.0
    connectivity: Optional[PairData] = None
    connectivity_weight: float = 1.0
    _cache: Dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.objective not in OBJECTIVES:
            raise rsgispy.RSGISPyException(
                f"objective must be one of {tuple(OBJECTIVES)}, not "
                f"'{self.objective}'."
            )
        if OBJECTIVES[self.objective] and self.budget is None:
            raise rsgispy.RSGISPyException(
                f"The '{self.objective}' objective needs a budget."
            )
        if not OBJECTIVES[self.objective] and self.budget is not None:
            raise rsgispy.RSGISPyException(
                "The 'min_set' objective has no budget; use max_cost to limit the "
                "cost, or one of the fixed-budget objectives."
            )
        if not 0.0 <= self.edge_factor <= 1.0:
            raise rsgispy.RSGISPyException("edge_factor must be between 0 and 1.")
        for arr in (self.cost, self.lock_zone, self.lock_out, self.zone_compat):
            arr.flags.writeable = False

    @property
    def n_units(self) -> int:
        """Number of planning units."""
        return self.cost.shape[0]

    @property
    def n_zones(self) -> int:
        """Number of zones (1 without management zones)."""
        return self.cost.shape[1]

    @property
    def allowed(self) -> np.ndarray:
        """Whether each unit can be in each zone, after locks."""
        out = ~self.lock_out
        locked = self.lock_zone > 0
        out[locked] = False
        out[locked, self.lock_zone[locked] - 1] = True
        return out

    @property
    def can_be_free(self) -> np.ndarray:
        """Whether each unit can be left unselected."""
        if self.allocate_all:
            return np.zeros(self.n_units, dtype=bool)
        return self.lock_zone == 0

    @property
    def penalty(self) -> np.ndarray:
        """Sum of the linear penalties of selecting each unit."""
        out = np.zeros(self.n_units)
        for col, mult in self.penalties.items():
            out += mult * self.penalty_vals[col]
        return out

    @property
    def target_amounts(self) -> np.ndarray:
        """Amount of each target."""
        return np.asarray([row.amount for row in self.targets], dtype=np.float64)

    @property
    def boundary(self) -> BoundaryData:
        """Boundary lengths, calculated when first used."""
        if "boundary" not in self._cache:
            self._cache["boundary"] = calc_boundary_data(self.gdf)
        return self._cache["boundary"]


@dataclass(eq=False)
class PrioritisationSolution:  # pylint: disable=too-many-instance-attributes
    """
    A solution of a :class:`PrioritisationProblem`.

    :param zone: Zone of each unit: 0 = not selected, 1 = the first zone, ...
    :param zone_names: Names of the zones.
    :param cost: Total cost (without penalties).
    :param boundary: Boundary length, or ``None`` if it was not calculated.
    :param objective_value: Value of the objective, with all penalties.
    :param targets_met: Whether each target is met.
    :param solver: ``'exact'``, ``'annealing'`` or ``'greedy'``.
    :param status: What the solver reported.
    :param blm: Boundary length modifier used.
    :param gap: Relative gap to the best possible solution (exact solver).
    :param run_time: Solver time in seconds.
    :param rnd_seed: Random seed (annealing).
    :param settings: Other solver settings.
    :param run_zones: Zones of every run or portfolio member (runs by units).
    :param run_table: Table of the runs or portfolio members.
    :param order: Order in which units were added (greedy; 0 = not added).
    """

    zone: np.ndarray
    zone_names: Tuple[str, ...]
    cost: float
    boundary: Optional[float]
    objective_value: float
    targets_met: np.ndarray
    solver: str
    status: str
    blm: float
    gap: Optional[float] = None
    run_time: float = 0.0
    rnd_seed: Optional[int] = None
    settings: Dict[str, Any] = field(default_factory=dict)
    run_zones: Optional[np.ndarray] = None
    run_table: Optional[pd.DataFrame] = None
    order: Optional[np.ndarray] = None

    @property
    def selected(self) -> np.ndarray:
        """Boolean array of the selected units."""
        return self.zone > 0

    @property
    def n_selected(self) -> int:
        """Number of selected units."""
        return int(np.count_nonzero(self.zone))

    @property
    def all_targets_met(self) -> bool:
        """Whether every target is met."""
        return bool(np.all(self.targets_met))


def _read_numeric(
    gdf: Any, col: str, label: str, fill: Optional[float] = None, allow_neg: bool = False
) -> np.ndarray:
    """Read a column as finite floats, reporting missing and negative values."""
    validate_columns_exist(gdf, [col])
    try:
        vals = pd.to_numeric(gdf[col]).to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError) as err:
        raise rsgispy.RSGISPyException(
            f"The {label} column '{col}' is not numeric: {err}"
        ) from err
    vals = np.array(vals, dtype=np.float64)
    if np.any(np.isinf(vals)):
        raise rsgispy.RSGISPyException(
            f"The {label} column '{col}' has infinite values."
        )
    missing = np.isnan(vals)
    if np.any(missing):
        if fill is None:
            raise rsgispy.RSGISPyException(
                f"The {label} column '{col}' has {int(missing.sum())} missing values."
                + (
                    ""
                    if label == "cost"
                    else " Fill them in the layer, or use fill_missing (e.g. 0.0)."
                )
            )
        vals[missing] = fill
    if not allow_neg and np.any(vals < 0):
        raise rsgispy.RSGISPyException(
            f"The {label} column '{col}' has {int((vals < 0).sum())} negative values."
        )
    return vals


def _read_binary(
    gdf: Any, col: Optional[str], label: str, fill: Optional[float]
) -> np.ndarray:
    """Read a 0/1 or boolean column; all ``False`` when ``col`` is ``None``."""
    if col is None:
        return np.zeros(len(gdf), dtype=bool)
    vals = _read_numeric(gdf, col, label, fill, allow_neg=True)
    if not np.all(np.isin(vals, (0.0, 1.0))):
        raise rsgispy.RSGISPyException(
            f"The {label} column '{col}' must hold only 0 and 1 (or boolean) values."
        )
    return vals == 1.0


def _read_zone_names(gdf: Any, col: str, zone_names: Sequence[str]) -> np.ndarray:
    """Read a column of zone names as zone numbers (0 = empty)."""
    validate_columns_exist(gdf, [col])
    lut = {name: i + 1 for i, name in enumerate(zone_names)}
    out = np.zeros(len(gdf), dtype=np.int64)
    for i, val in enumerate(gdf[col].tolist()):
        if val is None or pd.isna(val) or str(val).strip() == "":
            continue
        if str(val) not in lut:
            raise rsgispy.RSGISPyException(
                f"Column '{col}' holds '{val}', which is not one of the zones "
                f"{tuple(zone_names)}."
            )
        out[i] = lut[str(val)]
    return out


def make_compat_matrix(
    zone_names: Sequence[str],
    zone_compat: Optional[Union[np.ndarray, Mapping[Tuple[str, str], float]]],
) -> np.ndarray:
    """
    Build the symmetric zone compatibility matrix.

    :param zone_names: Names of the zones.
    :param zone_compat: Dictionary of ``(zone, zone)`` to compatibility (0-1),
                        or a full matrix. The diagonal defaults to 1 and other
                        pairs to 0.
    :return: Matrix of zones by zones.
    """
    n_zones = len(zone_names)
    out = np.eye(n_zones)
    if zone_compat is None:
        return out
    if isinstance(zone_compat, Mapping):
        lut = {name: i for i, name in enumerate(zone_names)}
        seen: Dict[Tuple[int, int], float] = {}
        for key, val in zone_compat.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise rsgispy.RSGISPyException(
                    "The keys of zone_compat must be pairs of zone names."
                )
            for name in key:
                if name not in lut:
                    raise rsgispy.RSGISPyException(
                        f"zone_compat names an unknown zone: '{name}'."
                    )
            pair = tuple(sorted((lut[key[0]], lut[key[1]])))
            if pair in seen and seen[pair] != float(val):
                raise rsgispy.RSGISPyException(
                    f"zone_compat gives two values for the zones {key}."
                )
            seen[pair] = float(val)
            out[pair[0], pair[1]] = out[pair[1], pair[0]] = float(val)
    else:
        out = np.array(zone_compat, dtype=np.float64)
        if out.shape != (n_zones, n_zones) or not np.allclose(out, out.T):
            raise rsgispy.RSGISPyException(
                f"zone_compat must be a symmetric {n_zones} by {n_zones} matrix."
            )
    if not np.all((out >= 0) & (out <= 1)):
        raise rsgispy.RSGISPyException("zone_compat values must be between 0 and 1.")
    diag = np.diag(out)
    if np.any(2 * out > diag[:, None] + diag[None, :] + 1e-12):
        raise rsgispy.RSGISPyException(
            "zone_compat gives a negative edge cost: twice the value of a pair must "
            "not exceed the sum of the values of the two zones with themselves."
        )
    return out


def _read_connectivity(
    connectivity: Any, pu_ids: np.ndarray, symmetric: bool, use_ids: bool
) -> PairData:
    """Read the pairwise table (``id1``, ``id2``, ``value``)."""
    if isinstance(connectivity, pd.DataFrame):
        df = connectivity
    else:
        df = rsgispy.tools.tables.read_dataframe_table(connectivity, allow_pickle=False)
    for col in ("id1", "id2", "value"):
        if col not in df.columns:
            raise rsgispy.RSGISPyException(
                f"The connectivity table needs the columns id1, id2 and value; it "
                f"has {list(df.columns)}."
            )
    index = pd.Index(pu_ids)
    pos = [index.get_indexer(df[col]) for col in ("id1", "id2")]
    unknown = (pos[0] < 0) | (pos[1] < 0)
    if np.any(unknown):
        hint = "" if use_ids else " Without pu_id_col, identifiers are row positions."
        raise rsgispy.RSGISPyException(
            f"{int(unknown.sum())} rows of the connectivity table name planning "
            f"units that are not in the layer.{hint}"
        )
    vals = df["value"].to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.all(np.isfinite(vals)) or np.any(vals < 0):
        raise rsgispy.RSGISPyException(
            "Connectivity values must be finite and not negative."
        )
    id1, id2 = (arr.astype(np.int64) for arr in pos)
    keep = (id1 != id2) & (vals > 0)
    id1, id2, vals = id1[keep], id2[keep], vals[keep]
    if symmetric:
        id1, id2 = np.minimum(id1, id2), np.maximum(id1, id2)
    if len(id1) != len(np.unique(id1 * len(pu_ids) + id2)):
        raise rsgispy.RSGISPyException(
            "The connectivity table lists a pair more than once."
            + (
                " With symmetric connectivity, list each pair in one direction only."
                if symmetric
                else ""
            )
        )
    return PairData(id1=id1, id2=id2, value=vals, symmetric=symmetric)


def _contribution(zone: Zone, name: str, features: Sequence[str]) -> np.ndarray:
    """Contribution of a zone to each feature."""
    if isinstance(zone.contribution, Mapping):
        unknown = sorted(set(zone.contribution) - set(features))
        if unknown:
            raise rsgispy.RSGISPyException(
                f"Zone '{name}' has contributions for features without a target: "
                f"{unknown}."
            )
        vals = np.asarray([float(zone.contribution.get(ft, 1.0)) for ft in features])
    else:
        vals = np.full(len(features), float(zone.contribution))
    if not np.all(np.isfinite(vals)) or np.any(vals < 0):
        raise rsgispy.RSGISPyException(
            f"The contributions of zone '{name}' must be finite and not negative."
        )
    unknown = sorted(set(zone.feature_cols) - set(features))
    if unknown:
        raise rsgispy.RSGISPyException(
            f"Zone '{name}' has feature_cols for features without a target: {unknown}."
        )
    return vals


def _build_targets(
    gdf: Any,
    targets: Mapping[str, TargetInput],
    zones: Mapping[str, Zone],
    fill: Optional[float],
) -> Tuple[Tuple[TargetRow, ...], Any, Dict[str, float]]:
    """Build the target rows, the sparse amounts and the feature totals."""
    # pylint: disable=too-many-locals
    specs = normalise_targets(targets)
    features = list(dict.fromkeys(name for name, _ in specs))
    zone_names = list(zones)
    n_units, n_zones = len(gdf), len(zone_names)
    base = {ft: _read_numeric(gdf, ft, "feature", fill) for ft in features}
    totals = {ft: float(vals.sum()) for ft, vals in base.items()}
    contrib = {name: _contribution(zn, name, features) for name, zn in zones.items()}
    by_zone: Dict[str, np.ndarray] = {}
    for i_ft, ft in enumerate(features):
        arr = np.empty((n_units, n_zones))
        for i_zn, (name, zone) in enumerate(zones.items()):
            col = zone.feature_cols.get(ft)
            vals = base[ft] if col is None else _read_numeric(gdf, col, "feature", fill)
            arr[:, i_zn] = contrib[name][i_ft] * vals
        by_zone[ft] = arr

    rows: List[TargetRow] = []
    mats: List[np.ndarray] = []
    labels: Dict[str, int] = {}
    for group, (ft, spec) in enumerate(specs):
        if spec.zones is None:
            zone_idx = tuple(range(n_zones))
            label = ft
        else:
            for name in spec.zones:
                if name not in zones or n_zones == 1 and name == SINGLE_ZONE:
                    raise rsgispy.RSGISPyException(
                        f"A target of '{ft}' names an unknown zone: '{name}'."
                    )
            zone_idx = tuple(sorted({zone_names.index(name) for name in spec.zones}))
            label = f"{ft} [{', '.join(zone_names[i] for i in zone_idx)}]"
        labels[label] = labels.get(label, 0) + 1
        if labels[label] > 1:
            label = f"{label} ({labels[label]})"
        relative = spec.target_type == "relative"
        amount = float(spec.target) * totals[ft] if relative else float(spec.target)
        if relative and spec.target > 0 and totals[ft] == 0:
            warnings.warn(
                f"Feature '{ft}' has a total amount of 0, so its relative target "
                "has no effect.",
                UserWarning,
                stacklevel=4,
            )
        held = np.zeros((n_units, n_zones))
        held[:, zone_idx] = by_zone[ft][:, zone_idx]
        common = {
            "feature": ft,
            "group": group,
            "spf": float(spec.spf),
            "weight": float(spec.weight),
            "zones": zone_idx,
        }
        rows.append(
            TargetRow(
                label=label,
                kind="amount",
                amount=amount,
                total=totals[ft],
                prop=float(spec.target) if relative else None,
                **common,
            )
        )
        mats.append(held.ravel())
        if spec.min_occurrences is not None:
            present = (held > 0).astype(np.float64)
            rows.append(
                TargetRow(
                    label=f"{label} occurrences",
                    kind="occurrence",
                    amount=float(spec.min_occurrences),
                    total=float(np.count_nonzero(base[ft] > 0)),
                    prop=None,
                    **common,
                )
            )
            mats.append(present.ravel())
    amounts = sparse.csr_matrix(np.vstack(mats))
    return tuple(rows), amounts, totals


def _read_locks(
    gdf: Any,
    zones: Mapping[str, Zone],
    lock_out_col: Optional[str],
    lock_zone_col: Optional[str],
    fill: Optional[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Read the zone each unit is fixed to and the zones it is excluded from."""
    names = list(zones)
    n_units = len(gdf)
    locked = np.zeros((n_units, len(names)), dtype=bool)
    lock_out = np.zeros((n_units, len(names)), dtype=bool)
    lock_out |= _read_binary(gdf, lock_out_col, "lock out", fill)[:, None]
    for i, zone in enumerate(zones.values()):
        locked[:, i] |= _read_binary(gdf, zone.lock_in_col, "lock in", fill)
        lock_out[:, i] |= _read_binary(gdf, zone.lock_out_col, "lock out", fill)
    if lock_zone_col is not None:
        fixed = _read_zone_names(gdf, lock_zone_col, names)
        has = fixed > 0
        locked[np.nonzero(has)[0], fixed[has] - 1] = True
    several = locked.sum(axis=1) > 1
    if np.any(several):
        raise rsgispy.RSGISPyException(
            f"{int(several.sum())} planning units are locked to more than one zone."
        )
    both = np.any(locked & lock_out, axis=1)
    if np.any(both):
        raise rsgispy.RSGISPyException(
            f"{int(both.sum())} planning units are locked both in and out "
            f"(first row position: {int(np.nonzero(both)[0][0])})."
        )
    lock_zone = np.where(locked.any(axis=1), locked.argmax(axis=1) + 1, 0)
    return lock_zone.astype(np.int64), lock_out


def calc_max_achievable(prob: PrioritisationProblem) -> np.ndarray:
    """
    Calculate the most of each target that the locks allow, taking each target
    on its own.

    :param prob: The problem.
    :return: Array with one value per target.
    """
    amounts = prob.amounts.multiply(prob.allowed.ravel()[None, :]).tocsr()
    out = np.zeros(len(prob.targets))
    for i in range(len(prob.targets)):
        row = amounts.getrow(i)
        best = np.zeros(prob.n_units)
        np.maximum.at(best, row.indices // prob.n_zones, row.data)
        out[i] = best.sum()
    return out


def _check_achievable(prob: PrioritisationProblem) -> None:
    """Raise an error naming the targets that the locks make impossible."""
    best = calc_max_achievable(prob)
    problems = [
        f"'{row.label}' (target {row.amount:g}, most achievable {val:g})"
        for row, val in zip(prob.targets, best)
        if val < row.amount * (1 - TARGET_TOL)
    ]
    if problems:
        raise rsgispy.RSGISPyException(
            "These targets cannot be met from the planning units that are not locked "
            "out: " + "; ".join(problems) + ". Lower them, or use "
            "check_targets=False with diagnose_infeasibility."
        )


def _read_budget(
    budget: Any, zone_names: Sequence[str]
) -> Optional[Union[float, Tuple[float, ...]]]:
    """Validate a budget: a number or a dictionary by zone."""
    if budget is None:
        return None
    if isinstance(budget, Mapping):
        unknown = sorted(set(budget) - set(zone_names))
        if unknown:
            raise rsgispy.RSGISPyException(f"budget names unknown zones: {unknown}.")
        out = tuple(float(budget.get(name, np.inf)) for name in zone_names)
        if not all(val >= 0 for val in out):
            raise rsgispy.RSGISPyException("Budgets must not be negative.")
        return out
    if not np.isfinite(budget) or budget < 0:
        raise rsgispy.RSGISPyException("budget must be finite and not negative.")
    return float(budget)


# pylint: disable-next=too-many-arguments,too-many-locals,too-many-branches,too-many-statements
def create_problem(
    vec_file: VectorInput,
    vec_lyr: Optional[str],
    targets: Mapping[str, TargetInput],
    *,
    cost_col: Optional[str] = None,
    lock_in_col: Optional[str] = None,
    lock_out_col: Optional[str] = None,
    lock_zone_col: Optional[str] = None,
    init_col: Optional[str] = None,
    pu_id_col: Optional[str] = None,
    zones: Optional[Mapping[str, Zone]] = None,
    zone_compat: Optional[Mapping[Tuple[str, str], float]] = None,
    allocate_all: bool = False,
    objective: str = "min_set",
    budget: Optional[Union[float, Mapping[str, float]]] = None,
    max_cost: Optional[float] = None,
    penalty_cols: Optional[Mapping[str, float]] = None,
    linear_constraints: Optional[Sequence[LinearConstraint]] = None,
    min_neighbours: Optional[int] = None,
    edge_factor: float = 1.0,
    connectivity: Optional[Any] = None,
    connectivity_weight: float = 1.0,
    connectivity_symmetric: bool = True,
    fill_missing: Optional[float] = None,
    check_targets: bool = True,
) -> PrioritisationProblem:
    """
    Define a prioritisation problem from a layer of planning units, in which
    each row is a unit and its cost, feature amounts and locks are columns.

    With ``zones``, each unit can be put in one of several management zones,
    and ``cost_col`` and ``lock_in_col`` are given by each :class:`Zone`.
    ``zone_compat`` sets how neighbouring zones count in the boundary. The
    cost of a shared edge, per unit of length and before the boundary length
    modifier, is:

    ============================== ==============================
    Neighbours                     Cost
    ============================== ==============================
    Same zone                      0
    Zone z beside an unselected    ``W[z, z]`` (Default = 1)
    unit
    Zone z beside zone v           ``W[z, z] + W[v, v] - 2 W[z, v]``
    ============================== ==============================

    so with the default compatibility of 0 an edge between two zones costs
    **twice** an ordinary edge; 0.5 makes it cost the same and 1 treats the
    two zones as one.

    The objectives are ``'min_set'`` (meet every target at least cost) and,
    for a fixed ``budget``, ``'min_shortfall'`` (least weighted sum of
    proportional shortfalls), ``'min_largest_shortfall'`` (least largest
    shortfall; weights are not used), ``'max_features'`` (most targets met,
    weighted) and ``'max_utility'`` (most weighted amount; targets are not
    used). They, ``max_cost``, ``linear_constraints`` and ``min_neighbours``
    need the exact solver.

    :param vec_file: Planning units: a vector file path or
                     :class:`geopandas.GeoDataFrame`.
    :param vec_lyr: Layer name, or ``None``.
    :param targets: Dictionary of feature column to its target: a proportion
                    (0-1) of the feature's total, a :class:`FeatureTarget`, or
                    a list of them. Proportions are always of the total of
                    the column, including units that are locked out and before
                    zone contributions.
    :param cost_col: Cost column (Default = a cost of 1 for every unit).
    :param lock_in_col: Binary column of units that must be selected.
    :param lock_out_col: Binary column of units that cannot be selected (in
                         any zone).
    :param lock_zone_col: Text column naming the zone a unit is fixed to.
    :param init_col: Starting selection for annealing: a binary column or,
                     with zones, a column of zone names (Default = random).
    :param pu_id_col: Column of unique identifiers (Default = row position).
    :param zones: Dictionary of zone name to :class:`Zone`.
    :param zone_compat: Dictionary of ``(zone, zone)`` to compatibility (0-1).
    :param allocate_all: Put every unit in a zone (Default = ``False``).
    :param objective: The objective (Default = ``'min_set'``).
    :param budget: Budget of the fixed-budget objectives: a total or a
                   dictionary by zone.
    :param max_cost: Optional limit on the total cost, with any objective.
    :param penalty_cols: Dictionary of column to a multiplier; the product is
                         added to the objective for each selected unit.
    :param linear_constraints: :class:`LinearConstraint` limits.
    :param min_neighbours: Number of neighbours in the same zone that every
                           selected unit must have, including locked-in units.
    :param edge_factor: Share (0-1) of the edges without a neighbour that is
                        counted as boundary (Default = 1.0). High values steer
                        solutions away from the edge of the study area and low
                        values towards it; see :func:`check_selection_bias`.
    :param connectivity: Optional DataFrame or table file with the columns
                         ``id1``, ``id2`` and ``value``: the strength of the
                         link between two units, which need not touch.
                         Splitting a linked pair is penalised.
    :param connectivity_weight: Multiplier of the connectivity penalty.
    :param connectivity_symmetric: If ``True`` (Default), a link is penalised
                                   when either unit is selected without the
                                   other; if ``False``, only when ``id1`` is
                                   selected without ``id2``.
    :param fill_missing: Value for missing feature amounts, locks and
                         penalties. By default they raise an error. Missing
                         costs always raise an error.
    :param check_targets: Raise an error for targets the locks make impossible
                          (``'min_set'`` only; Default = ``True``).
    :return: :class:`PrioritisationProblem`.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        prob = prioritisation.create_problem(
            "planning_units.gpkg",
            "pus",
            targets={"mangrove_ha": 0.3, "seagrass_ha": 0.2},
            cost_col="cost",
            lock_in_col="protected",
        )
        sol = prioritisation.solve_problem(prob, blm=0.01)
    """
    rsgispy.check_optional_dep(HAVE_SCIPY, "create_problem", "scipy>=1.9", "modelling")
    gdf = read_vec_gdf(vec_file, vec_lyr)
    if len(gdf) == 0:
        raise rsgispy.RSGISPyException("The planning unit layer is empty.")
    n_units = len(gdf)
    if fill_missing is not None and not np.isfinite(fill_missing):
        raise rsgispy.RSGISPyException("fill_missing must be a finite number.")

    has_zones = zones is not None
    if has_zones:
        if len(zones) == 0:
            raise rsgispy.RSGISPyException("zones must name at least one zone.")
        if cost_col is not None or lock_in_col is not None:
            raise rsgispy.RSGISPyException(
                "With zones, give cost_col and lock_in_col in each Zone: at the top "
                "level it is not clear which zone is meant."
            )
        for name in zones:
            if not isinstance(name, str) or not name.strip():
                raise rsgispy.RSGISPyException("Zone names must be text.")
            if name in (SINGLE_ZONE, "zone"):
                raise rsgispy.RSGISPyException(
                    f"'{name}' cannot be a zone name: it is an output column name."
                )
        use_zones = dict(zones)
    else:
        for given, label in (
            (zone_compat, "zone_compat"),
            (lock_zone_col, "lock_zone_col"),
        ):
            if given is not None:
                raise rsgispy.RSGISPyException(f"{label} needs zones.")
        if allocate_all:
            raise rsgispy.RSGISPyException("allocate_all needs zones.")
        use_zones = {SINGLE_ZONE: Zone(cost_col=cost_col, lock_in_col=lock_in_col)}
    zone_names = tuple(use_zones)

    if pu_id_col is None:
        pu_ids = np.arange(n_units)
    else:
        validate_columns_exist(gdf, [pu_id_col])
        if gdf[pu_id_col].isna().any() or not gdf[pu_id_col].is_unique:
            raise rsgispy.RSGISPyException(
                f"The identifiers in '{pu_id_col}' must be unique with none missing."
            )
        pu_ids = gdf[pu_id_col].to_numpy()

    cost = np.ones((n_units, len(zone_names)))
    for i, zone in enumerate(use_zones.values()):
        if zone.cost_col is not None:
            cost[:, i] = _read_numeric(gdf, zone.cost_col, "cost")

    lock_zone, lock_out = _read_locks(
        gdf, use_zones, lock_out_col, lock_zone_col, fill_missing
    )
    if allocate_all and np.any(lock_out.all(axis=1)):
        raise rsgispy.RSGISPyException(
            f"allocate_all is set, but {int(lock_out.all(axis=1).sum())} planning "
            "units are locked out of every zone."
        )
    init_zone = None
    if init_col is not None:
        if has_zones:
            init_zone = _read_zone_names(gdf, init_col, zone_names)
        else:
            init_zone = _read_binary(gdf, init_col, "initial selection", fill_missing)
            init_zone = init_zone.astype(np.int64)

    rows, amounts, totals = _build_targets(gdf, targets, use_zones, fill_missing)

    penalties = {str(col): float(val) for col, val in (penalty_cols or {}).items()}
    if not all(np.isfinite(val) for val in penalties.values()):
        raise rsgispy.RSGISPyException("Penalty multipliers must be finite.")
    penalty_vals = {
        col: _read_numeric(gdf, col, "penalty", fill_missing, allow_neg=True)
        for col in penalties
    }

    limits = tuple(linear_constraints or ())
    limit_vals = []
    for limit in limits:
        if limit.zones is not None:
            unknown = sorted(set(limit.zones) - set(zone_names))
            if unknown or not has_zones:
                raise rsgispy.RSGISPyException(
                    f"A linear constraint names unknown zones: {unknown}."
                )
        limit_vals.append(
            np.ones(n_units)
            if limit.col is None
            else _read_numeric(gdf, limit.col, "constraint", fill_missing, True)
        )
    if min_neighbours is not None and (
        int(min_neighbours) != min_neighbours or min_neighbours < 1
    ):
        raise rsgispy.RSGISPyException(
            "min_neighbours must be a whole number of at least 1."
        )
    if max_cost is not None and (not np.isfinite(max_cost) or max_cost < 0):
        raise rsgispy.RSGISPyException("max_cost must be finite and not negative.")
    if not np.isfinite(connectivity_weight) or connectivity_weight < 0:
        raise rsgispy.RSGISPyException("connectivity_weight must not be negative.")

    prob = PrioritisationProblem(
        gdf=gdf,
        pu_ids=pu_ids,
        zone_names=zone_names,
        has_zones=has_zones,
        cost=cost,
        targets=rows,
        amounts=amounts,
        feature_totals=totals,
        lock_zone=lock_zone,
        lock_out=lock_out,
        init_zone=init_zone,
        allocate_all=allocate_all,
        zone_compat=make_compat_matrix(zone_names, zone_compat),
        objective=objective,
        budget=_read_budget(budget, zone_names),
        max_cost=max_cost,
        penalties=penalties,
        penalty_vals=penalty_vals,
        constraints=limits,
        constraint_vals=tuple(limit_vals),
        min_neighbours=min_neighbours,
        edge_factor=float(edge_factor),
        connectivity=(
            None
            if connectivity is None
            else _read_connectivity(
                connectivity, pu_ids, connectivity_symmetric, pu_id_col is not None
            )
        ),
        connectivity_weight=float(connectivity_weight),
    )
    if check_targets and objective == "min_set":
        _check_achievable(prob)
    return prob


def with_targets(
    prob: PrioritisationProblem,
    *,
    spf: Optional[Union[float, Mapping[str, float]]] = None,
    props: Optional[Union[float, Mapping[str, float]]] = None,
) -> PrioritisationProblem:
    """
    Make a variant of a problem with other species penalty factors or relative
    targets.

    :param prob: The problem.
    :param spf: Species penalty factor of every target, or a dictionary by
                target label (as in :func:`calc_target_coverage`).
    :param props: Relative target (0-1) of every target, or a dictionary by
                  target label. Minimum occurrences are not changed.
    :return: The new problem.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        prob = prioritisation.with_targets(prob, spf={"mangrove_ha": 4.0})
    """
    labels = {row.label for row in prob.targets}
    for given in (spf, props):
        if isinstance(given, Mapping) and set(given) - labels:
            raise rsgispy.RSGISPyException(
                f"There are no targets named {sorted(set(given) - labels)}."
            )
    rows = []
    for row in prob.targets:
        change: Dict[str, Any] = {}
        if spf is not None:
            val = spf.get(row.label, row.spf) if isinstance(spf, Mapping) else spf
            change["spf"] = float(val)
        if props is not None and row.kind == "amount":
            val = props.get(row.label) if isinstance(props, Mapping) else props
            if val is not None:
                if not 0 <= val <= 1:
                    raise rsgispy.RSGISPyException(
                        "Relative targets must be between 0 and 1."
                    )
                change["prop"] = float(val)
                change["amount"] = float(val) * row.total
        rows.append(dataclasses.replace(row, **change))
    return dataclasses.replace(prob, targets=tuple(rows))


def check_problem(prob: PrioritisationProblem) -> pd.DataFrame:
    """
    Look for data problems before solving, such as values that span many
    orders of magnitude, features with no occurrences, planning units that
    overlap or differ greatly in size, and problems too large for the exact
    solver.

    :param prob: The problem.
    :return: DataFrame with the columns ``level`` (``'warning'`` or
             ``'info'``), ``check`` and ``message``; empty if nothing was
             found. A warning is also issued for each ``'warning'`` row.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        report = prioritisation.check_problem(prob)
    """
    # pylint: disable=too-many-branches
    found: List[Tuple[str, str, str]] = []
    for name, vals in [("cost", prob.cost)] + [
        (f"feature '{row.label}'", prob.amounts.getrow(i).data)
        for i, row in enumerate(prob.targets)
        if row.kind == "amount"
    ]:
        pos = vals[vals > 0]
        if pos.size and pos.max() / pos.min() > 1e6:
            found.append(
                (
                    "warning",
                    "range",
                    f"The values of {name} range from {pos.min():g} to {pos.max():g}; "
                    "such a wide range can make the exact solver inaccurate.",
                )
            )
    if not np.any(prob.cost > 0):
        found.append(("warning", "cost", "Every planning unit has a cost of 0."))
    elif np.any(prob.cost.max(axis=1) == 0):
        found.append(
            (
                "info",
                "cost",
                f"{int(np.sum(prob.cost.max(axis=1) == 0))} planning units are free.",
            )
        )
    for row in prob.targets:
        if row.total == 0:
            found.append(
                ("warning", "feature", f"Feature '{row.label}' occurs in no unit.")
            )
    n_choices = prob.allowed.sum(axis=1) + prob.can_be_free
    if np.all(n_choices < 2):
        found.append(
            ("warning", "locks", "Every planning unit is locked; there is no choice.")
        )
    polygons = np.all(np.isin(shapely.get_type_id(prob.gdf.geometry.array), (3, 6)))
    if polygons:
        geoms = np.asarray(prob.gdf.geometry.array)
        area = shapely.area(geoms)
        small, large = np.percentile(area, [5, 95])
        if small > 0 and large / small > 2:
            found.append(
                (
                    "warning",
                    "size",
                    f"Planning units differ in area ({small:g} to {large:g} for the "
                    "middle 90 %). Annealing can select small units more often; test "
                    "it with check_selection_bias.",
                )
            )
        with np.errstate(divide="ignore", invalid="ignore"):
            shape = shapely.length(geoms) / np.sqrt(area)
        low, high = np.nanpercentile(shape, [5, 95])
        if low > 0 and high / low > 2:
            found.append(
                (
                    "warning",
                    "shape",
                    "Planning units differ greatly in shape, so a boundary penalty "
                    "will favour compact ones.",
                )
            )
        overlap = _calc_overlap_area(geoms, area)
        if overlap > 0:
            found.append(
                (
                    "warning",
                    "overlap",
                    f"{overlap} pairs of planning units overlap or are duplicated, so "
                    "their area is counted twice.",
                )
            )
    else:
        found.append(
            ("info", "geometry", "The units are not polygons: no boundary can be used.")
        )
    if prob.gdf.crs is not None and prob.gdf.crs.is_geographic:
        found.append(
            ("warning", "crs", "The CRS is geographic: no boundary can be used.")
        )
    limit = 20000 if prob.n_zones == 1 else 2500
    if prob.n_units > limit:
        found.append(
            (
                "info",
                "problem size",
                f"With {prob.n_units} units and {prob.n_zones} zone(s), the exact "
                "solver may find no solution in reasonable time once a boundary "
                "penalty is used. Annealing copes with larger problems.",
            )
        )
    for level, _, msg in found:
        if level == "warning":
            warnings.warn(msg, UserWarning, stacklevel=2)
    return pd.DataFrame(found, columns=["level", "check", "message"])


def _calc_overlap_area(geoms: np.ndarray, area: np.ndarray) -> int:
    """Number of pairs overlapping by more than 0.1 % of the smaller unit."""
    left, right = shapely.STRtree(geoms).query(geoms, predicate="intersects")
    keep = left < right
    left, right = left[keep], right[keep]
    if left.size == 0:
        return 0
    # Pairs that only touch have an intersection with no area.
    common = shapely.area(shapely.intersection(geoms[left], geoms[right]))
    return int(np.sum(common > 1e-3 * np.minimum(area[left], area[right])))


def zone_to_columns(
    prob: PrioritisationProblem, state: np.ndarray, selected_col: str, zone_col: str
) -> Dict[str, Any]:
    """Output columns of a selection: 0/1 and, with zones, the zone names."""
    out: Dict[str, Any] = {selected_col: (state > 0).astype(np.int32)}
    if prob.has_zones:
        names = np.asarray(("",) + prob.zone_names, dtype=object)
        out[zone_col] = names[state]
    return out


def write_unit_columns(
    prob: PrioritisationProblem,
    columns: Mapping[str, Any],
    out_vec_file: Optional[Any],
    out_vec_lyr: Optional[str],
    out_format: Optional[str] = None,
    out_compress: Optional[Union[str, bool]] = None,
) -> Optional[Any]:
    """Write a copy of the planning units with extra columns, or return it."""
    gdf = prob.gdf.copy()
    clash = [col for col in columns if col in gdf.columns]
    if clash:
        warnings.warn(
            f"The planning units already have the columns {clash}; they are replaced "
            "in the output.",
            UserWarning,
            stacklevel=3,
        )
        gdf = gdf.drop(columns=clash)
    new = pd.DataFrame(dict(columns), index=gdf.index)
    gdf = gdf.join(new) if gdf.index.is_unique else gdf.assign(**dict(columns))
    return finish_vec_output(
        gdf,
        out_vec_file,
        out_vec_lyr=out_vec_lyr,
        out_format=out_format,
        out_compress=out_compress,
    )


def as_state(prob: PrioritisationProblem, value: Any) -> np.ndarray:
    """
    Convert a solution, a column name or an array to zone numbers.

    :param prob: The problem.
    :param value: A :class:`PrioritisationSolution`, the name of a column of
                  the planning units (binary or, with zones, zone names), or
                  an array of zone numbers (0 = not selected).
    :return: Integer array with one zone number per unit.
    """
    if isinstance(value, PrioritisationSolution):
        state = value.zone
    elif isinstance(value, str):
        validate_columns_exist(prob.gdf, [value])
        if prob.has_zones:
            state = _read_zone_names(prob.gdf, value, prob.zone_names)
        else:
            state = _read_binary(prob.gdf, value, "selection", None)
    else:
        state = np.asarray(value)
    state = np.asarray(state).astype(np.int64)
    if state.shape != (prob.n_units,):
        raise rsgispy.RSGISPyException(
            f"A selection needs one value for each of the {prob.n_units} units."
        )
    if state.size and (state.min() < 0 or state.max() > prob.n_zones):
        raise rsgispy.RSGISPyException(
            f"Zone numbers must be between 0 and {prob.n_zones}."
        )
    return state


__all__ = [
    "FeatureTarget",
    "LinearConstraint",
    "PrioritisationProblem",
    "PrioritisationSolution",
    "Zone",
    "check_problem",
    "create_problem",
    "with_targets",
]
