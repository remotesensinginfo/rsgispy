"""
Pairing acquisitions of inputs with the validity periods of labels
(:doc:`/formats/chip_dataset`, "Pairing acquisitions with labels").

An acquisition matches a label when its range lies inside the label's
period, widened by the target's ``max_time_gap`` days at each end::

    valid_start - max_time_gap <= acq_start  and  acq_end <= valid_end + max_time_gap

A sample is one label plus one matching variant of each input used. The
variant of the first input is chosen by a policy (``all``, ``random`` or
``nearest``); the other inputs use their matching variant whose middle is
closest in time to the first input's. Ties go to the lower variant number.
"""

import datetime
import hashlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import rsgispy
from rsgispy.ml.chips import _schema

__all__ = [
    "date_ordinal",
    "acq_matches",
    "variant_ranges",
    "pair_labels",
    "sample_key",
]

_Variant = Tuple[int, int, int, str, str]
"""``(variant, start ordinal, end ordinal, acq_start, acq_end)``."""


def date_ordinal(val: Any) -> int:
    """
    The proleptic Gregorian ordinal of a ``YYYY-MM-DD`` date.

    .. code:: python

        from rsgispy.ml.chips.pairing import date_ordinal

        print(date_ordinal("2010-05-31") - date_ordinal("2010-05-30"))  # 1
    """
    return datetime.date.fromisoformat(str(val)[:10]).toordinal()


def acq_matches(valid_start: str, valid_end: str, acq_start: str, acq_end: str,
                max_time_gap: int = 0) -> bool:
    """
    Whether an acquisition range matches a label's validity period.

    :param valid_start: First date of the label's period.
    :param valid_end: Last date of the label's period.
    :param acq_start: First acquisition date.
    :param acq_end: Last acquisition date.
    :param max_time_gap: Days the acquisition may fall outside the period
                         at each end (Default = 0).

    .. code:: python

        from rsgispy.ml.chips.pairing import acq_matches

        acq_matches("2007-01-01", "2010-05-30", "2009-06-01", "2009-10-31")  # True
        acq_matches("2007-01-01", "2010-05-30", "2010-06-01", "2010-10-31")  # False
        acq_matches("2007-01-01", "2010-05-30", "2010-06-01", "2010-06-01", 2)  # True
    """
    gap = int(max_time_gap)
    return (date_ordinal(valid_start) - gap <= date_ordinal(acq_start)
            and date_ordinal(acq_end) <= date_ordinal(valid_end) + gap)


def variant_ranges(chip_inputs: pd.DataFrame, n_steps: int) -> pd.DataFrame:
    """
    One row per variant of one input: its acquisition range (earliest step
    start to latest step end) and whether it has every step.

    :param chip_inputs: ``chip_inputs`` rows of one input.
    :param n_steps: Number of time steps of the input.
    :return: A DataFrame with ``chip_id``, ``variant``, ``acq_start``,
             ``acq_end`` and ``complete``.

    .. code:: python

        from rsgispy.ml.chips import open_chip_dataset
        from rsgispy.ml.chips.pairing import variant_ranges

        ds = open_chip_dataset("my_chips")
        ranges = variant_ranges(ds.inputs("palsar"), ds.spec.inputs["palsar"].n_steps)
    """
    cols = ["chip_id", "variant", "acq_start", "acq_end", "complete"]
    if chip_inputs.empty:
        return pd.DataFrame(columns=cols)
    df = chip_inputs.dropna(subset=["acq_start", "acq_end", "step", "variant"])
    grp = df.groupby(["chip_id", "variant"], sort=True)
    out = grp.agg(acq_start=("acq_start", "min"), acq_end=("acq_end", "max")).reset_index()
    wanted = set(range(int(n_steps)))
    steps = grp["step"].agg(lambda s: set(int(v) for v in s) == wanted).reset_index(drop=True)
    out["complete"] = steps.to_numpy(dtype=bool)
    out["variant"] = out["variant"].astype(int)
    return out[cols]


def sample_key(label_id: str, variant: int) -> str:
    """
    The key of a sample: ``<label_id>_v<variant>``, with the first input's
    variant.

    .. code:: python

        from rsgispy.ml.chips.pairing import sample_key

        print(sample_key("32750_40256_901248_1", 2))  # 32750_40256_901248_1_v2
    """
    return f"{label_id}_v{int(variant)}"


def _label_rng(rnd_seed: Optional[int], label_id: str,
               shared: Optional[np.random.Generator]) -> np.random.Generator:
    if rnd_seed is None:
        return shared if shared is not None else np.random.default_rng()
    digest = hashlib.sha256(f"{int(rnd_seed)}:{label_id}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _middle(var: _Variant) -> float:
    return (var[1] + var[2]) / 2.0


def _closest(cands: Sequence[_Variant], mid: float) -> _Variant:
    return min(cands, key=lambda v: (abs(_middle(v) - mid), v[0]))


def _index_variants(ranges: pd.DataFrame) -> Dict[str, List[_Variant]]:
    """Chip id to its complete variants, sorted by variant number."""
    out: Dict[str, List[_Variant]] = {}
    if ranges.empty:
        return out
    done = ranges[ranges["complete"]]
    for row in done.sort_values(["chip_id", "variant"]).itertuples(index=False):
        out.setdefault(row.chip_id, []).append(
            (int(row.variant), date_ordinal(row.acq_start), date_ordinal(row.acq_end),
             str(row.acq_start), str(row.acq_end))
        )
    return out


def pair_labels(
    labels: pd.DataFrame,
    ranges: Dict[str, pd.DataFrame],
    inputs: Sequence[str],
    *,
    variants: str = "all",
    max_time_gap: int = 0,
    rnd_seed: Optional[int] = None,
) -> pd.DataFrame:
    """
    Pair labels with matching acquisitions of each input.

    :param labels: Labels with ``label_id``, ``chip_id``, ``valid_start``
                   and ``valid_end``.
    :param ranges: Input name to its :func:`variant_ranges`.
    :param inputs: Inputs used; the first chooses the variants.
    :param variants: ``"all"``, ``"random"`` or ``"nearest"`` (Default =
                     ``"all"``).
    :param max_time_gap: The target's ``max_time_gap`` (Default = 0).
    :param rnd_seed: Seed for ``"random"``. With a seed, the variant drawn
                     for a label depends only on the seed and the label id.
    :return: One row per sample: ``sample_key``, ``label_id``, ``chip_id``
             and, for each input, ``<input>_variant``, ``<input>_acq_start``
             and ``<input>_acq_end``.

    .. code:: python

        import pandas as pd
        from rsgispy.ml.chips.pairing import pair_labels

        labels = pd.DataFrame({"label_id": ["c_1"], "chip_id": ["c"],
                               "valid_start": ["2007-01-01"], "valid_end": ["2010-05-30"]})
        palsar = pd.DataFrame({"chip_id": ["c", "c"], "variant": [0, 1],
                               "acq_start": ["2007-06-01", "2010-06-01"],
                               "acq_end": ["2007-10-31", "2010-10-31"],
                               "complete": [True, True]})
        samples = pair_labels(labels, {"palsar": palsar}, ["palsar"])  # one sample: variant 0
    """
    # pylint: disable=too-many-locals
    if variants not in _schema.VARIANT_POLICIES:
        raise rsgispy.RSGISPyException(
            f"variants must be one of {', '.join(_schema.VARIANT_POLICIES)} (got {variants!r})."
        )
    if not inputs:
        raise rsgispy.RSGISPyException("At least one input is needed to make samples.")
    by_input = {name: _index_variants(ranges[name]) for name in inputs}
    gap = int(max_time_gap)
    shared = np.random.default_rng() if rnd_seed is None else None
    rows: List[Dict[str, Any]] = []
    for lab in labels.itertuples(index=False):
        lo = date_ordinal(lab.valid_start) - gap
        hi = date_ordinal(lab.valid_end) + gap
        cands: Dict[str, List[_Variant]] = {}
        for name in inputs:
            matching = [v for v in by_input[name].get(lab.chip_id, []) if lo <= v[1] and v[2] <= hi]
            if not matching:
                break
            cands[name] = matching
        if len(cands) != len(inputs):
            continue
        first = cands[inputs[0]]
        if variants == "all":
            chosen = list(first)
        elif variants == "nearest":
            mid = (date_ordinal(lab.valid_start) + date_ordinal(lab.valid_end)) / 2.0
            chosen = [_closest(first, mid)]
        else:
            rng = _label_rng(rnd_seed, str(lab.label_id), shared)
            chosen = [first[int(rng.integers(len(first)))]]
        for var in chosen:
            row: Dict[str, Any] = {
                "sample_key": sample_key(lab.label_id, var[0]),
                "label_id": lab.label_id,
                "chip_id": lab.chip_id,
            }
            mid = _middle(var)
            for name in inputs:
                pick = var if name == inputs[0] else _closest(cands[name], mid)
                row[f"{name}_variant"] = pick[0]
                row[f"{name}_acq_start"] = pick[3]
                row[f"{name}_acq_end"] = pick[4]
            rows.append(row)
    cols = ["sample_key", "label_id", "chip_id"]
    for name in inputs:
        cols += [f"{name}_variant", f"{name}_acq_start", f"{name}_acq_end"]
    out = pd.DataFrame(rows, columns=cols)
    for name in inputs:
        out[f"{name}_variant"] = out[f"{name}_variant"].astype("int64")
    return out
