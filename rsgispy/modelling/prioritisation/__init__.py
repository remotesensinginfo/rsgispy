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
  :func:`solve_problem_greedy` and :func:`write_solution`.
* Importance of each unit: :func:`calc_selection_frequency`.
* Evaluating a solution or an existing network: :func:`calc_target_coverage`,
  :func:`calc_solution_summary` and :func:`calc_zone_adjacency`.
"""

from rsgispy.modelling.prioritisation.annealing import (
    calc_base_penalties,
    solve_problem_annealing,
    solve_problem_greedy,
)
from rsgispy.modelling.prioritisation.diagnose import diagnose_infeasibility
from rsgispy.modelling.prioritisation.evaluate import (
    calc_solution_summary,
    calc_target_coverage,
    calc_zone_adjacency,
)
from rsgispy.modelling.prioritisation.exact import InfeasibleError, NoSolutionError
from rsgispy.modelling.prioritisation.importance import calc_selection_frequency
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
    "calc_scaled_targets",
    "calc_selection_frequency",
    "calc_shared_boundaries",
    "calc_solution_summary",
    "calc_target_coverage",
    "calc_zone_adjacency",
    "check_problem",
    "create_problem",
    "diagnose_infeasibility",
    "read_targets_table",
    "run_prioritisation",
    "solve_problem",
    "solve_problem_annealing",
    "solve_problem_greedy",
    "with_targets",
    "write_solution",
]
