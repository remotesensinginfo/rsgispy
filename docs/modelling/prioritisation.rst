rsgispy.modelling.prioritisation
================================

.. seealso::

   Guide: :doc:`/guides/prioritisation`

   Tutorials: :tutorial-dir:`section 14, conservation prioritisation <14_prioritisation>` (:doc:`/tutorials`)

.. automodule:: rsgispy.modelling.prioritisation
   :no-members:

Defining a problem
------------------

.. autofunction:: rsgispy.modelling.prioritisation.run_prioritisation

.. autofunction:: rsgispy.modelling.prioritisation.create_problem

.. autoclass:: rsgispy.modelling.prioritisation.FeatureTarget

.. autoclass:: rsgispy.modelling.prioritisation.Zone

.. autoclass:: rsgispy.modelling.prioritisation.LinearConstraint

.. autofunction:: rsgispy.modelling.prioritisation.read_targets_table

.. autofunction:: rsgispy.modelling.prioritisation.calc_scaled_targets

.. autofunction:: rsgispy.modelling.prioritisation.with_targets

.. autofunction:: rsgispy.modelling.prioritisation.check_problem

.. autofunction:: rsgispy.modelling.prioritisation.diagnose_infeasibility

.. autofunction:: rsgispy.modelling.prioritisation.calc_shared_boundaries

.. autoclass:: rsgispy.modelling.prioritisation.PrioritisationProblem
   :members:

Solving
-------

.. autofunction:: rsgispy.modelling.prioritisation.solve_problem

.. autofunction:: rsgispy.modelling.prioritisation.solve_problem_annealing

.. autofunction:: rsgispy.modelling.prioritisation.solve_problem_greedy

.. autofunction:: rsgispy.modelling.prioritisation.gen_solution_portfolio

.. autofunction:: rsgispy.modelling.prioritisation.write_solution

.. autofunction:: rsgispy.modelling.prioritisation.calc_base_penalties

.. autoclass:: rsgispy.modelling.prioritisation.PrioritisationSolution
   :members:

.. autoexception:: rsgispy.modelling.prioritisation.InfeasibleError

.. autoexception:: rsgispy.modelling.prioritisation.NoSolutionError

Calibrating the boundary length modifier
----------------------------------------

.. autofunction:: rsgispy.modelling.prioritisation.calibrate_blm

.. autofunction:: rsgispy.modelling.prioritisation.estimate_blm_range

.. autofunction:: rsgispy.modelling.prioritisation.calibrate_blm_cohon

.. autofunction:: rsgispy.modelling.prioritisation.calibrate_cost_increase

Calibrating annealing
---------------------

.. autofunction:: rsgispy.modelling.prioritisation.calibrate_spf

.. autofunction:: rsgispy.modelling.prioritisation.calibrate_annealing_iters

.. autofunction:: rsgispy.modelling.prioritisation.calibrate_n_runs

.. autofunction:: rsgispy.modelling.prioritisation.check_selection_bias

Calibrating targets, penalties and zones
----------------------------------------

.. autofunction:: rsgispy.modelling.prioritisation.calibrate_targets

.. autofunction:: rsgispy.modelling.prioritisation.calibrate_penalty

.. autofunction:: rsgispy.modelling.prioritisation.calibrate_zone_compat

Evaluating selections
---------------------

.. autofunction:: rsgispy.modelling.prioritisation.calc_target_coverage

.. autofunction:: rsgispy.modelling.prioritisation.calc_solution_summary

.. autofunction:: rsgispy.modelling.prioritisation.calc_zone_adjacency

Importance of planning units
----------------------------

.. autofunction:: rsgispy.modelling.prioritisation.calc_selection_frequency

.. autofunction:: rsgispy.modelling.prioritisation.calc_replacement_cost

.. autofunction:: rsgispy.modelling.prioritisation.calc_priority_rank

.. autofunction:: rsgispy.modelling.prioritisation.calc_rarity_richness

.. autofunction:: rsgispy.modelling.prioritisation.calc_ferrier_importance

Comparison and sensitivity
--------------------------

.. autofunction:: rsgispy.modelling.prioritisation.compare_solutions

.. autofunction:: rsgispy.modelling.prioritisation.compare_selection_frequencies

.. autofunction:: rsgispy.modelling.prioritisation.run_sensitivity

.. autofunction:: rsgispy.modelling.prioritisation.calc_lock_cost

Maps and plots
--------------

.. autofunction:: rsgispy.modelling.prioritisation.plot_solution

.. autofunction:: rsgispy.modelling.prioritisation.plot_unit_values

.. autofunction:: rsgispy.modelling.prioritisation.plot_target_coverage

.. autofunction:: rsgispy.modelling.prioritisation.plot_trade_off

.. autofunction:: rsgispy.modelling.prioritisation.plot_calibration

.. autofunction:: rsgispy.modelling.prioritisation.plot_score_distribution

Marxan files
------------

.. autofunction:: rsgispy.modelling.prioritisation.read_marxan_inputs

.. autofunction:: rsgispy.modelling.prioritisation.write_marxan_inputs

References
----------

* Ardron, J.A., Possingham, H.P. and Klein, C.J. (eds) (2010). *Marxan Good
  Practices Handbook*, Version 2. Pacific Marine Analysis and Research
  Association.
* Ball, I.R., Possingham, H.P. and Watts, M. (2009). Marxan and relatives:
  software for spatial conservation prioritisation. In *Spatial Conservation
  Prioritisation*, Oxford University Press.
* Beyer, H.L., Dujardin, Y., Watts, M.E. and Possingham, H.P. (2016). Solving
  conservation planning problems with integer linear programming. *Ecological
  Modelling*, 328.
* Cabeza, M. and Moilanen, A. (2006). Replacement cost: a practical measure of
  site value for cost-effective reserve planning. *Biological Conservation*,
  132.
* Cohon, J.L., Church, R.L. and Sheer, D.P. (1979). Generating multiobjective
  trade-offs: an algorithm for bicriterion problems. *Water Resources
  Research*, 15.
* Ferrier, S., Pressey, R.L. and Barrett, T.W. (2000). A new predictor of the
  irreplaceability of areas for achieving a conservation goal. *Biological
  Conservation*, 93.
* Williams, P. et al. (1996). A comparison of richness hotspots, rarity
  hotspots, and complementary areas for conserving diversity of British birds.
  *Conservation Biology*, 10.
