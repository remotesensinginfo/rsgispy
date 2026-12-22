"""
Conservation targets: the :class:`FeatureTarget` description of a target,
reading targets from a table and scaling targets with how widespread a feature
is.
"""

from dataclasses import dataclass
import math
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

import rsgispy
import rsgispy.tools.tables

TARGET_TYPES = ("relative", "absolute")


@dataclass(frozen=True)
class FeatureTarget:
    """
    The target of one conservation feature.

    :param target: Amount to represent: a proportion (0-1) of the feature's
                   total for ``target_type="relative"``, or an amount in the
                   units of the column for ``"absolute"``. A target of 0 means
                   the feature is reported but does not affect the solution.
    :param target_type: ``'relative'`` (Default) or ``'absolute'``.
    :param spf: Species penalty factor, the weight of a missed target. Used by
                the annealing and greedy solvers only (Default = 1.0).
    :param weight: Weight of the feature in the fixed-budget objectives
                   (Default = 1.0).
    :param min_occurrences: Optional number of selected planning units that
                            must hold the feature, whatever the amount in each.
    :param zones: Optional names of the management zones that count towards
                  the target (Default = all zones).

    .. code:: python

        from rsgispy.modelling.prioritisation import FeatureTarget

        targets = {
            "mangrove_ha": 0.30,
            "seagrass_ha": FeatureTarget(500, "absolute"),
            "turtle_nest": FeatureTarget(0.5, spf=2.0, min_occurrences=3),
        }
    """

    target: float
    target_type: str = "relative"
    spf: float = 1.0
    weight: float = 1.0
    min_occurrences: Optional[int] = None
    zones: Optional[Sequence[str]] = None

    def __post_init__(self) -> None:
        if self.target_type not in TARGET_TYPES:
            raise rsgispy.RSGISPyException(
                f"target_type must be one of {TARGET_TYPES}, not "
                f"'{self.target_type}'."
            )
        for name in ("target", "spf", "weight"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(
                val, (int, float, np.integer, np.floating)
            ):
                raise rsgispy.RSGISPyException(
                    f"The {name} of a target must be a number, not {val!r}."
                )
            if not math.isfinite(val) or val < 0:
                raise rsgispy.RSGISPyException(
                    f"The {name} of a target must be finite and not negative, "
                    f"not {val!r}."
                )
        if self.target_type == "relative" and self.target > 1:
            raise rsgispy.RSGISPyException(
                f"A relative target must be a proportion between 0 and 1, not "
                f"{self.target}. For {self.target} % use {self.target / 100}; for "
                f'an amount use FeatureTarget({self.target}, "absolute").'
            )
        if self.min_occurrences is not None and (
            int(self.min_occurrences) != self.min_occurrences
            or self.min_occurrences < 1
        ):
            raise rsgispy.RSGISPyException(
                "min_occurrences must be a whole number of at least 1."
            )
        if self.zones is not None:
            zones = (self.zones,) if isinstance(self.zones, str) else tuple(self.zones)
            if not zones:
                raise rsgispy.RSGISPyException(
                    "The zones of a target must name at least one zone."
                )
            object.__setattr__(self, "zones", zones)


TargetInput = Union[float, FeatureTarget, Sequence[Union[float, FeatureTarget]]]


def normalise_targets(
    targets: Mapping[str, TargetInput],
) -> List[Tuple[str, FeatureTarget]]:
    """
    Convert a targets dictionary to a list of ``(feature, FeatureTarget)``.

    :param targets: Dictionary of feature column name to a number, a
                    :class:`FeatureTarget` or a list of them.
    :return: List of ``(feature column, FeatureTarget)``.
    """
    if not isinstance(targets, Mapping) or len(targets) == 0:
        raise rsgispy.RSGISPyException(
            "targets must be a dictionary with at least one feature."
        )
    out: List[Tuple[str, FeatureTarget]] = []
    for feature, value in targets.items():
        values = value if isinstance(value, (list, tuple)) else [value]
        if len(values) == 0:
            raise rsgispy.RSGISPyException(f"Feature '{feature}' has no target.")
        for val in values:
            if not isinstance(val, FeatureTarget):
                try:
                    val = FeatureTarget(val)
                except rsgispy.RSGISPyException as err:
                    raise rsgispy.RSGISPyException(
                        f"Target of feature '{feature}': {getattr(err, 'value', err)}"
                    ) from err
            out.append((str(feature), val))
    return out


def _is_missing(val: Any) -> bool:
    return val is None or (isinstance(val, str) and not val.strip()) or bool(
        not isinstance(val, str) and pd.isna(val)
    )


def read_targets_table(
    in_file: Union[str, os.PathLike, pd.DataFrame],
    *,
    feature_col: str = "feature",
    target_col: str = "target",
) -> Dict[str, List[FeatureTarget]]:
    """
    Read targets from a table (CSV, Excel, Parquet, ...) with one row per
    target. Optional columns named as the :class:`FeatureTarget` parameters
    (``target_type``, ``spf``, ``weight``, ``min_occurrences`` and ``zones``)
    set the other options; zone names are separated by ``;``. Empty cells use
    the default. A feature can have several rows.

    :param in_file: Table file path or :class:`pandas.DataFrame`.
    :param feature_col: Column of feature (attribute column) names.
    :param target_col: Column of targets.
    :return: Targets dictionary for :func:`create_problem`.

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        targets = prioritisation.read_targets_table("targets.csv")
    """
    if isinstance(in_file, pd.DataFrame):
        df = in_file
    else:
        df = rsgispy.tools.tables.read_dataframe_table(in_file, allow_pickle=False)
    for col in (feature_col, target_col):
        if col not in df.columns:
            raise rsgispy.RSGISPyException(
                f"The targets table has no '{col}' column; it has {list(df.columns)}."
            )
    out: Dict[str, List[FeatureTarget]] = {}
    for i_row, row in enumerate(df.to_dict(orient="records")):
        if _is_missing(row[feature_col]) or _is_missing(row[target_col]):
            raise rsgispy.RSGISPyException(
                f"Row {i_row + 1} of the targets table has no feature or no target."
            )
        kwargs: Dict[str, Any] = {}
        for key, conv in (
            ("target_type", str),
            ("spf", float),
            ("weight", float),
            ("min_occurrences", int),
        ):
            if key in row and not _is_missing(row[key]):
                kwargs[key] = conv(row[key])
        if "zones" in row and not _is_missing(row["zones"]):
            kwargs["zones"] = tuple(
                name.strip() for name in str(row["zones"]).split(";") if name.strip()
            )
        out.setdefault(str(row[feature_col]), []).append(
            FeatureTarget(float(row[target_col]), **kwargs)
        )
    return out


def calc_scaled_targets(
    totals: Mapping[str, float],
    *,
    method: str = "log_linear",
    rare_amount: Optional[float] = None,
    rare_target: float = 1.0,
    common_amount: Optional[float] = None,
    common_target: float = 0.1,
    ref_amount: Optional[float] = None,
    ref_target: Optional[float] = None,
    max_target: float = 1.0,
) -> Dict[str, float]:
    """
    Calculate relative targets that decrease as features become more
    widespread, so rare features get higher targets.

    * ``method="log_linear"``: ``rare_target`` up to ``rare_amount``,
      ``common_target`` from ``common_amount``, and in between a linear change
      with the logarithm of the total amount (Rodrigues et al., 2004). The
      thresholds have no defaults because published values are for global
      ranges and mislead in regional studies.
    * ``method="sqrt"``: the amount to protect grows with the square root of
      the total amount, scaled so a feature with a total of ``ref_amount``
      gets a target of ``ref_target`` (Ardron et al., 2010, Box 4.1).

    :param totals: Total amount of each feature, e.g. the column sums.
    :param method: ``'log_linear'`` (Default) or ``'sqrt'``.
    :param rare_amount: Total up to which features are rare (log-linear).
    :param rare_target: Target of rare features (Default = 1.0).
    :param common_amount: Total from which features are common (log-linear).
    :param common_target: Target of common features (Default = 0.1).
    :param ref_amount: Total of the reference feature (square root).
    :param ref_target: Target of the reference feature (square root).
    :param max_target: Upper limit of the targets (Default = 1.0).
    :return: Dictionary of feature to relative target (0-1).

    .. code:: python

        import rsgispy.modelling.prioritisation as prioritisation

        cols = ["mangrove_ha", "seagrass_ha"]
        targets = prioritisation.calc_scaled_targets(
            gdf[cols].sum(), method="sqrt", ref_amount=1000, ref_target=0.3
        )
    """
    # pylint: disable=too-many-arguments
    names = [str(key) for key in totals.keys()]
    vals = np.asarray([float(totals[key]) for key in totals.keys()], dtype=np.float64)
    if not np.all(np.isfinite(vals)) or np.any(vals < 0):
        raise rsgispy.RSGISPyException(
            "The feature totals must be finite and not negative."
        )
    if method == "log_linear":
        if rare_amount is None or common_amount is None:
            raise rsgispy.RSGISPyException(
                "The log-linear method needs rare_amount and common_amount."
            )
        if not 0 < rare_amount < common_amount:
            raise rsgispy.RSGISPyException(
                "rare_amount must be above 0 and below common_amount."
            )
        out = np.interp(
            np.log10(np.clip(vals, rare_amount, common_amount)),
            [math.log10(rare_amount), math.log10(common_amount)],
            [rare_target, common_target],
        )
    elif method == "sqrt":
        if ref_amount is None or ref_target is None or ref_amount <= 0:
            raise rsgispy.RSGISPyException(
                "The square root method needs ref_amount (above 0) and ref_target."
            )
        with np.errstate(divide="ignore"):
            out = np.where(vals > 0, ref_target * np.sqrt(ref_amount / vals), max_target)
    else:
        raise rsgispy.RSGISPyException(
            f"method must be 'log_linear' or 'sqrt', not '{method}'."
        )
    out = np.clip(out, 0.0, min(max_target, 1.0))
    return dict(zip(names, (float(val) for val in out)))
