"""
Compiled kernels of the annealing and greedy solvers.

Every kernel works on the same arrays:

* ``state``: zone of each unit (0 = not selected), changed in place;
* ``held``: amount held of each target, changed in place;
* ``totals``: running ``[score without the cost threshold, cost]``;
* ``linear`` and ``cost``: units by (zones + 1), column 0 being all zeros;
* ``a_ptr``, ``a_idx``, ``a_val``: amounts by unit and zone, as compressed
  rows ``unit * n_zones + zone - 1`` with sorted target numbers;
* ``n_ptr``, ``n_idx``, ``n_bound``, ``n_conn``: the neighbours of each unit;
* ``compat``: zone compatibility with an extra first row and column of zeros;
* ``target``, ``fpf``: amount and full penalty of each target (penalty 0 for
  tracked features).

The random numbers are drawn by the caller, so the compiled and plain Python
versions give the same result.
"""

# pylint: disable=too-many-arguments,too-many-locals,too-many-branches
# pylint: disable=too-many-positional-arguments,too-many-statements
import math

import numpy as np

from rsgispy._numba import njit, optional_njit


def _short(held, target, fpf):
    """Penalty of one target."""
    if fpf == 0.0 or held >= target:
        return 0.0
    return fpf * (target - held) / target


_short = njit(cache=True, nogil=True)(_short)


def _move_delta(
    unit, new, state, held, linear, n_zones,
    a_ptr, a_idx, a_val, n_ptr, n_idx, n_bound, n_conn, compat, target, fpf,
):
    """Change in score if ``unit`` moves to the zone ``new``."""
    old = state[unit]
    delta = linear[unit, new] - linear[unit, old]
    for pos in range(n_ptr[unit], n_ptr[unit + 1]):
        other = state[n_idx[pos]]
        if other > 0:
            if new > 0:
                delta -= n_bound[pos] * compat[new, other] + n_conn[pos]
            if old > 0:
                delta += n_bound[pos] * compat[old, other] + n_conn[pos]
    # Merge the sorted target lists of the old and the new zone.
    pos1 = end1 = pos2 = end2 = 0
    if old > 0:
        pos1 = a_ptr[unit * n_zones + old - 1]
        end1 = a_ptr[unit * n_zones + old]
    if new > 0:
        pos2 = a_ptr[unit * n_zones + new - 1]
        end2 = a_ptr[unit * n_zones + new]
    while pos1 < end1 or pos2 < end2:
        if pos2 >= end2 or (pos1 < end1 and a_idx[pos1] < a_idx[pos2]):
            row = a_idx[pos1]
            change = -a_val[pos1]
            pos1 += 1
        elif pos1 >= end1 or a_idx[pos2] < a_idx[pos1]:
            row = a_idx[pos2]
            change = a_val[pos2]
            pos2 += 1
        else:
            row = a_idx[pos1]
            change = a_val[pos2] - a_val[pos1]
            pos1 += 1
            pos2 += 1
        delta += _short(held[row] + change, target[row], fpf[row]) - _short(
            held[row], target[row], fpf[row]
        )
    return delta


_move_delta = njit(cache=True, nogil=True)(_move_delta)


def _apply_move(unit, new, state, held, n_zones, a_ptr, a_idx, a_val):
    """Move ``unit`` to the zone ``new``."""
    old = state[unit]
    if old > 0:
        for pos in range(
            a_ptr[unit * n_zones + old - 1], a_ptr[unit * n_zones + old]
        ):
            held[a_idx[pos]] -= a_val[pos]
    if new > 0:
        for pos in range(
            a_ptr[unit * n_zones + new - 1], a_ptr[unit * n_zones + new]
        ):
            held[a_idx[pos]] += a_val[pos]
    state[unit] = new


_apply_move = njit(cache=True, nogil=True)(_apply_move)


def _over_cost(cost, threshold, factor):
    """Penalty for exceeding the cost threshold."""
    if cost <= threshold:
        return 0.0
    return (cost - threshold) * factor


_over_cost = njit(cache=True, nogil=True)(_over_cost)


@optional_njit(nogil=True)
def anneal_chunk(
    state, held, totals, start, n_iters, n_temps, temp0, cooling,
    pick_unit, pick_state, pick_accept, c_ptr, c_val,
    linear, cost, n_zones,
    a_ptr, a_idx, a_val, n_ptr, n_idx, n_bound, n_conn, compat, target, fpf,
    threshold, thresh_a, thresh_b,
):
    """
    Run a block of annealing iterations, starting at iteration ``start`` of
    ``n_iters``. ``c_ptr`` and ``c_val`` list the states each unit can take.
    """
    use_threshold = threshold < math.inf
    level, temp = -1, temp0
    for i in range(pick_unit.shape[0]):
        step = start + i
        if (step * n_temps) // n_iters != level:
            level = (step * n_temps) // n_iters
            temp = temp0 * cooling ** float(level)
        unit = pick_unit[i]
        old = state[unit]
        first = c_ptr[unit]
        n_other = c_ptr[unit + 1] - first - 1
        choice = min(int(pick_state[i] * n_other), n_other - 1)
        new = c_val[first + choice]
        if new >= old:
            new = c_val[first + choice + 1]
        delta = _move_delta(
            unit, new, state, held, linear, n_zones,
            a_ptr, a_idx, a_val, n_ptr, n_idx, n_bound, n_conn, compat, target, fpf,
        )
        d_cost = cost[unit, new] - cost[unit, old]
        d_all = delta
        if use_threshold:
            factor = thresh_a * math.exp(thresh_b * step / n_iters) - thresh_a
            d_all += _over_cost(totals[1] + d_cost, threshold, factor)
            d_all -= _over_cost(totals[1], threshold, factor)
        if d_all <= 0.0 or (temp > 0.0 and pick_accept[i] < math.exp(-d_all / temp)):
            _apply_move(unit, new, state, held, n_zones, a_ptr, a_idx, a_val)
            totals[0] += delta
            totals[1] += d_cost


@optional_njit(nogil=True)
def sample_changes(
    state, held, pick_unit, pick_state, c_ptr, c_val, linear, n_zones,
    a_ptr, a_idx, a_val, n_ptr, n_idx, n_bound, n_conn, compat, target, fpf,
):
    """
    Make random changes, accepting them all, and return the smallest and
    largest increase in score (0 if there was none).
    """
    low, high = math.inf, 0.0
    for i in range(pick_unit.shape[0]):
        unit = pick_unit[i]
        first = c_ptr[unit]
        n_other = c_ptr[unit + 1] - first - 1
        choice = min(int(pick_state[i] * n_other), n_other - 1)
        new = c_val[first + choice]
        if new >= state[unit]:
            new = c_val[first + choice + 1]
        delta = _move_delta(
            unit, new, state, held, linear, n_zones,
            a_ptr, a_idx, a_val, n_ptr, n_idx, n_bound, n_conn, compat, target, fpf,
        )
        if delta > 1e-10:
            low = min(low, delta)
            high = max(high, delta)
        _apply_move(unit, new, state, held, n_zones, a_ptr, a_idx, a_val)
    if high == 0.0:
        low = 0.0
    return low, high


@optional_njit(nogil=True)
def improve(
    state, held, totals, order, swap, eps, c_ptr, c_val, linear, cost, n_zones,
    a_ptr, a_idx, a_val, n_ptr, n_idx, n_bound, n_conn, compat, target, fpf,
    threshold, factor, max_passes,
):
    """
    Iterative improvement: try every change of one unit and, with ``swap``,
    every exchange between two units, until none lowers the score.
    """
    use_threshold = threshold < math.inf
    n_free = order.shape[0]
    for _ in range(max_passes):
        improved = False
        for i in range(n_free):
            unit = order[i]
            old = state[unit]
            best, best_new = -eps, -1
            for pos in range(c_ptr[unit], c_ptr[unit + 1]):
                new = c_val[pos]
                if new == old:
                    continue
                delta = _move_delta(
                    unit, new, state, held, linear, n_zones, a_ptr, a_idx, a_val,
                    n_ptr, n_idx, n_bound, n_conn, compat, target, fpf,
                )
                if use_threshold:
                    d_cost = cost[unit, new] - cost[unit, old]
                    delta += _over_cost(totals[1] + d_cost, threshold, factor)
                    delta -= _over_cost(totals[1], threshold, factor)
                if delta < best:
                    best, best_new = delta, new
            if best_new >= 0:
                totals[1] += cost[unit, best_new] - cost[unit, old]
                _apply_move(unit, best_new, state, held, n_zones, a_ptr, a_idx, a_val)
                improved = True
        if swap and not improved:
            for i in range(n_free):
                unit = order[i]
                if state[unit] == 0:
                    continue
                for j in range(n_free):
                    other = order[j]
                    one, two = state[unit], state[other]
                    if one == two or (two > 0 and other < unit):
                        continue
                    can_one = can_two = False
                    for pos in range(c_ptr[unit], c_ptr[unit + 1]):
                        can_one = can_one or c_val[pos] == two
                    for pos in range(c_ptr[other], c_ptr[other + 1]):
                        can_two = can_two or c_val[pos] == one
                    if not (can_one and can_two):
                        continue
                    delta = _move_delta(
                        unit, two, state, held, linear, n_zones, a_ptr, a_idx, a_val,
                        n_ptr, n_idx, n_bound, n_conn, compat, target, fpf,
                    )
                    _apply_move(unit, two, state, held, n_zones, a_ptr, a_idx, a_val)
                    delta += _move_delta(
                        other, one, state, held, linear, n_zones, a_ptr, a_idx, a_val,
                        n_ptr, n_idx, n_bound, n_conn, compat, target, fpf,
                    )
                    d_cost = (
                        cost[unit, two] - cost[unit, one]
                        + cost[other, one] - cost[other, two]
                    )
                    if use_threshold:
                        delta += _over_cost(totals[1] + d_cost, threshold, factor)
                        delta -= _over_cost(totals[1], threshold, factor)
                    if delta < -eps:
                        _apply_move(
                            other, one, state, held, n_zones, a_ptr, a_idx, a_val
                        )
                        totals[1] += d_cost
                        improved = True
                        if state[unit] == 0:
                            break
                    else:
                        _apply_move(
                            unit, one, state, held, n_zones, a_ptr, a_idx, a_val
                        )
        if not improved:
            break


@optional_njit(nogil=True)
def greedy_moves(
    state, held, order, method, eps, units, c_ptr, c_val, linear, n_zones,
    a_ptr, a_idx, a_val, n_ptr, n_idx, n_bound, n_conn, compat, target, fpf, total,
):
    """
    Add (or move) one unit at a time. ``method`` 0 takes the largest fall in
    score and, once nothing lowers it, the cheapest change per unit of
    shortfall removed; 1 takes the unit holding the most features with an
    unmet target; 2 the unit with the largest share of the total of those
    features. Ties go to the lowest score change.
    """
    n_added = 0
    filling = False
    for _ in range(units.shape[0] * n_zones * 2):
        best_val, best_tie = math.inf, math.inf
        best_unit = best_new = -1
        fall_val = math.inf
        fall_unit = fall_new = -1
        for i in range(units.shape[0]):
            unit = units[i]
            if method > 0 and state[unit] > 0:
                continue
            for pos in range(c_ptr[unit], c_ptr[unit + 1]):
                new = c_val[pos]
                if new == state[unit] or (new == 0 and method > 0):
                    continue
                delta = _move_delta(
                    unit, new, state, held, linear, n_zones, a_ptr, a_idx, a_val,
                    n_ptr, n_idx, n_bound, n_conn, compat, target, fpf,
                )
                if method == 0:
                    if not filling and delta < best_val:
                        best_val, best_unit, best_new = delta, unit, new
                    if state[unit] > 0 or new == 0:
                        continue
                    gain = 0.0
                    for row_pos in range(
                        a_ptr[unit * n_zones + new - 1], a_ptr[unit * n_zones + new]
                    ):
                        row = a_idx[row_pos]
                        if fpf[row] > 0.0 and held[row] < target[row]:
                            gain += (
                                min(a_val[row_pos], target[row] - held[row])
                                / target[row]
                            )
                    if gain > 1e-9:
                        # Cost of the change itself, without the penalty saved.
                        price = (linear[unit, new] - linear[unit, state[unit]]) / gain
                        if price < fall_val:
                            fall_val, fall_unit, fall_new = price, unit, new
                    continue
                value = 0.0
                for row_pos in range(
                    a_ptr[unit * n_zones + new - 1], a_ptr[unit * n_zones + new]
                ):
                    row = a_idx[row_pos]
                    if target[row] > 0.0 and held[row] < target[row] * (1.0 - 1e-9):
                        value += 1.0 if method == 1 else a_val[row_pos] / total[row]
                if value > 0.0 and (
                    -value < best_val or (-value == best_val and delta < best_tie)
                ):
                    best_val, best_tie = -value, delta
                    best_unit, best_new = unit, new
        if method == 0 and best_val >= -eps:
            unmet = False
            for row in range(held.shape[0]):
                if fpf[row] > 0.0 and held[row] < target[row] * (1.0 - 1e-9):
                    unmet = True
            if not unmet or fall_unit < 0:
                break
            # From here on only additions are made, so they are not undone.
            filling = True
            best_unit, best_new = fall_unit, fall_new
        if best_unit < 0:
            break
        if order[best_unit] == 0 and best_new > 0:
            n_added += 1
            order[best_unit] = n_added
        _apply_move(best_unit, best_new, state, held, n_zones, a_ptr, a_idx, a_val)
        if best_new == 0:
            order[best_unit] = 0


def as_f8(arr):
    """Contiguous float64 array, as the kernels expect."""
    return np.ascontiguousarray(arr, dtype=np.float64)


def as_i8(arr):
    """Contiguous int64 array, as the kernels expect."""
    return np.ascontiguousarray(arr, dtype=np.int64)
