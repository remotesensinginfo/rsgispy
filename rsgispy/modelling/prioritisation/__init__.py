"""
Systematic conservation prioritisation (:mod:`rsgispy.modelling.prioritisation`).

Selects the planning units that meet conservation targets at least cost, or
achieve the most for a fixed budget, while controlling fragmentation. The input
is one vector layer in which each row is a planning unit and its cost, feature
amounts and locks are attribute columns. Units can also be allocated to several
management zones.

The problem follows Marxan (Ball et al., 2009). It is solved exactly by mixed
integer linear programming (Beyer et al., 2016), or by simulated annealing as
Marxan does.

* One call: :func:`run_prioritisation`.
* Defining a problem: :func:`create_problem`, :class:`FeatureTarget`,
  :class:`Zone`, :class:`LinearConstraint`, :func:`with_targets`,
  :func:`check_problem`, :func:`diagnose_infeasibility`,
  :func:`read_targets_table`,
  :func:`calc_scaled_targets` and :func:`calc_shared_boundaries`.
* Solving: :func:`solve_problem`, :func:`solve_problem_annealing`,
  :func:`solve_problem_greedy`, :func:`gen_solution_portfolio` and
  :func:`write_solution`.
* Calibrating the boundary length modifier: :func:`estimate_blm_range`,
  :func:`calibrate_blm`, :func:`calibrate_blm_cohon` and
  :func:`calibrate_cost_increase`.
* Calibrating annealing: :func:`calibrate_spf`,
  :func:`calibrate_annealing_iters`, :func:`calibrate_n_runs` and
  :func:`check_selection_bias`.
* Calibrating other parameters: :func:`calibrate_targets`,
  :func:`calibrate_penalty` and :func:`calibrate_zone_compat`.
* Maps and plots: :func:`plot_solution`, :func:`plot_unit_values`,
  :func:`plot_target_coverage`, :func:`plot_trade_off`,
  :func:`plot_calibration` and :func:`plot_score_distribution`.
* Marxan files: :func:`read_marxan_inputs` and :func:`write_marxan_inputs`.
* Importance of each unit: :func:`calc_selection_frequency`,
  :func:`calc_replacement_cost`, :func:`calc_rarity_richness`,
  :func:`calc_priority_rank` and :func:`calc_ferrier_importance`.
* Comparing solutions and testing the inputs: :func:`compare_solutions`,
  :func:`compare_selection_frequencies`, :func:`run_sensitivity` and
  :func:`calc_lock_cost`.
* Evaluating a solution or an existing network: :func:`calc_target_coverage`,
  :func:`calc_solution_summary` and :func:`calc_zone_adjacency`.
"""

from rsgispy.modelling.prioritisation.annealing import (
    calc_base_penalties,
    solve_problem_annealing,
    solve_problem_greedy,
)
from rsgispy.modelling.prioritisation.calibrate import (
    calibrate_annealing_iters,
    calibrate_blm,
    calibrate_blm_cohon,
    calibrate_cost_increase,
    calibrate_n_runs,
    calibrate_penalty,
    calibrate_spf,
    calibrate_targets,
    calibrate_zone_compat,
    check_selection_bias,
    estimate_blm_range,
)
from rsgispy.modelling.prioritisation.compare import (
    calc_lock_cost,
    compare_selection_frequencies,
    compare_solutions,
    run_sensitivity,
)
from rsgispy.modelling.prioritisation.diagnose import diagnose_infeasibility
from rsgispy.modelling.prioritisation.evaluate import (
    calc_solution_summary,
    calc_target_coverage,
    calc_zone_adjacency,
)
from rsgispy.modelling.prioritisation.exact import InfeasibleError, NoSolutionError
from rsgispy.modelling.prioritisation.importance import (
    calc_ferrier_importance,
    calc_priority_rank,
    calc_rarity_richness,
    calc_replacement_cost,
    calc_selection_frequency,
)
from rsgispy.modelling.prioritisation.marxan_io import (
    read_marxan_inputs,
    write_marxan_inputs,
)
from rsgispy.modelling.prioritisation.plots import (
    plot_calibration,
    plot_score_distribution,
    plot_solution,
    plot_target_coverage,
    plot_trade_off,
    plot_unit_values,
)
from rsgispy.modelling.prioritisation.problem import (
    LinearConstraint,
    PrioritisationProblem,
    PrioritisationSolution,
    Zone,
    check_problem,
    create_problem,
    with_targets,
)
from rsgispy.modelling.prioritisation.solve import (
    gen_solution_portfolio,
    run_prioritisation,
    solve_problem,
    write_solution,
)
from rsgispy.modelling.prioritisation.spatial import calc_shared_boundaries
from rsgispy.modelling.prioritisation.targets import (
    FeatureTarget,
    calc_scaled_targets,
    read_targets_table,
)

__all__ = [
    "FeatureTarget",
    "InfeasibleError",
    "LinearConstraint",
    "NoSolutionError",
    "PrioritisationProblem",
    "PrioritisationSolution",
    "Zone",
    "calc_base_penalties",
    "calc_ferrier_importance",
    "calc_lock_cost",
    "calc_priority_rank",
    "calc_rarity_richness",
    "calc_replacement_cost",
    "calc_scaled_targets",
    "calc_selection_frequency",
    "calc_shared_boundaries",
    "calc_solution_summary",
    "calc_target_coverage",
    "calc_zone_adjacency",
    "calibrate_annealing_iters",
    "calibrate_blm",
    "calibrate_blm_cohon",
    "calibrate_cost_increase",
    "calibrate_n_runs",
    "calibrate_penalty",
    "calibrate_spf",
    "calibrate_targets",
    "calibrate_zone_compat",
    "check_problem",
    "check_selection_bias",
    "compare_selection_frequencies",
    "compare_solutions",
    "create_problem",
    "diagnose_infeasibility",
    "estimate_blm_range",
    "gen_solution_portfolio",
    "plot_calibration",
    "plot_score_distribution",
    "plot_solution",
    "plot_target_coverage",
    "plot_trade_off",
    "plot_unit_values",
    "read_marxan_inputs",
    "read_targets_table",
    "run_prioritisation",
    "run_sensitivity",
    "solve_problem",
    "solve_problem_annealing",
    "solve_problem_greedy",
    "with_targets",
    "write_marxan_inputs",
    "write_solution",
]
