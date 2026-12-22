Conservation prioritisation: choosing where to protect
======================================================

This guide shows how to choose a set of places that meets conservation targets
at the least cost, with :mod:`rsgispy.modelling.prioritisation`. The method is
that of `Marxan <https://marxansolutions.org>`_: the study area is divided into
*planning units*, each with a cost and an amount of every habitat or species
(*feature*), and the best combination of units is searched for. rsgispy solves
the problem exactly by default, and by simulated annealing, as Marxan does, for
very large problems or to see how often each unit is chosen.

.. important::

   The coast, costs, targets and zones in this guide are **invented**. The
   result of a prioritisation supports a decision, it does not make it. A real
   study must justify its targets, costs and settings with the people it
   affects, and show them more than one solution.

.. seealso::

   :doc:`/modelling/prioritisation` — every function and option.
   :doc:`species_distribution_modelling` and
   :doc:`pixel_classification_workflow` — making maps to use as features.

   The rsgispy tutorials cover this in notebooks you can run, with real marine
   habitat data from British Columbia (section 14):
   :tutorial:`Planning units <14_prioritisation/01_planning_units.ipynb>` and
   :tutorial:`features and targets <14_prioritisation/02_features_and_targets.ipynb>`
   prepare the data from maps;
   :tutorial:`Prioritisation <14_prioritisation/03_prioritisation.ipynb>`
   calibrates the settings, designs a network and compares it with Marxan;
   :tutorial:`Scenarios <14_prioritisation/04_scenarios.ipynb>` changes one
   choice at a time; and
   :tutorial:`Exact or annealing <14_prioritisation/05_exact_vs_annealing.ipynb>`
   compares the two solvers and shows how to compare solutions. See
   :doc:`../tutorials` for how to get the notebooks and their data.

.. contents:: Contents
   :local:
   :depth: 1

Installation
------------

The solvers need ``scipy`` (1.9 or later), from the ``modelling`` extra.
``numba`` is optional and makes annealing much faster:

.. code-block:: bash

   pip install "rsgispy[modelling]" numba

Concepts
--------

**Targets.** A plain number is a proportion of the feature's total: ``0.3``
means 30 %. Use :class:`~rsgispy.modelling.prioritisation.FeatureTarget` for an
amount, a minimum number of units that hold the feature, or a weight. A target
of 0 reports a feature without affecting the solution.

**Locks.** Binary columns name the units that must be selected (such as existing
protected areas) and those that cannot be.

**Boundary length modifier (BLM).** Without it, solutions are cheap but
scattered. The BLM adds a cost for each unit of length of the outer edge of the
selection, so higher values give more compact and more expensive solutions. Its
units are cost per length, so its value depends on your data and must be
calibrated.

**Exact or annealing?** The exact solver reports how far its solution can be
from the best possible one (``gap``), always meets the targets and supports
every objective and limit. With a boundary penalty it copes with roughly 20,000
units, or about 2,500 with several management zones. Annealing copes with more,
but treats targets as penalties and needs calibrating itself.

Step 0: planning units
----------------------

The input is one vector layer with a row for each planning unit. Any polygons
work: squares, hexagons
(:func:`~rsgispy.vector.create.create_hex_grid_polys`), or parcels. This function
makes a grid over a classified image and adds the area of each class:

.. literalinclude:: ../examples/prioritisation.py
   :language: python
   :start-after: # [step-0-units]
   :end-before: # [end-step-0-units]
   :dedent: 4

Use a projected coordinate system, units of similar size, and no overlaps:
overlapping units would count area twice. Features can equally come from species
distribution models, and costs from any raster or table. To spread the
protection of a feature over a region, split its column by sub-region and give
each part its own target.

The rest of the guide uses a layer of 1 km squares on an invented coast, with
the columns ``pu`` (identifier), ``mangrove_ha``, ``seagrass_ha``, ``reef_ha``,
``nests`` (features), ``cost``, ``fishing`` (costs), ``protected`` and
``developed`` (0 or 1).

Step 1: define the problem
--------------------------

.. literalinclude:: ../examples/prioritisation.py
   :language: python
   :start-after: # [step-1-problem]
   :end-before: # [end-step-1-problem]
   :dedent: 4

:func:`~rsgispy.modelling.prioritisation.check_problem` returns an empty table
if it finds nothing suspicious, such as overlapping units or values that span
many orders of magnitude. If targets cannot be met with the locks,
``create_problem`` says so;
:func:`~rsgispy.modelling.prioritisation.diagnose_infeasibility` finds which
targets, locks and limits conflict.

Step 2: what is protected already?
----------------------------------

The evaluation functions accept a column of the layer as well as a solution, so
the first result is a gap analysis of the existing protected areas:

.. literalinclude:: ../examples/prioritisation.py
   :language: python
   :start-after: # [step-2-gaps]
   :end-before: # [end-step-2-gaps]
   :dedent: 4

.. code-block:: text

        target_label  held_percent    met
        mangrove_ha      15.134811  False
        seagrass_ha       0.000000  False
            reef_ha       0.000000  False
              nests      26.923077  False
  nests occurrences      25.000000  False

Step 3: the cheapest solution
-----------------------------

.. literalinclude:: ../examples/prioritisation.py
   :language: python
   :start-after: # [step-3-solve]
   :end-before: # [end-step-3-solve]
   :dedent: 4

``gap=0.01`` stops when the solution is proven to be within 1 % of the best
possible cost. Smaller gaps take longer.

Step 4: calibrate the boundary length modifier
----------------------------------------------

:func:`~rsgispy.modelling.prioritisation.calibrate_blm` finds the range of
values that matters and solves the problem for several of them:

.. literalinclude:: ../examples/prioritisation.py
   :language: python
   :start-after: # [step-4-blm]
   :end-before: # [end-step-4-blm]
   :dedent: 4

.. figure:: images/prio_blm.png
   :width: 70%
   :align: center

   Cost against boundary length; the labels are the BLM. Up to the knee, a
   shorter boundary costs little.

The ``knee`` is a suggestion, not a rule: it depends on how the axes are scaled.
Look at the solutions too, which are columns of ``blm.gpkg``. Two alternatives:

* :func:`~rsgispy.modelling.prioritisation.calibrate_cost_increase` finds the
  most compact solution for, say, 5 %, 10 % and 20 % above the lowest cost,
  which is easier to discuss than a BLM.
* :func:`~rsgispy.modelling.prioritisation.calibrate_blm_cohon` calculates one
  balanced value from the two extreme solutions.

Repeat the calibration if the targets, costs or locks change.

Step 5: the solution
--------------------

.. literalinclude:: ../examples/prioritisation.py
   :language: python
   :start-after: # [step-5-solution]
   :end-before: # [end-step-5-solution]
   :dedent: 4

.. figure:: images/prio_solutions.png
   :width: 100%
   :align: center

   The boundary penalty joins scattered units into fewer patches.

.. figure:: images/prio_coverage.png
   :width: 75%
   :align: center

   Percentage of each feature that the solution holds, and its target.

The settings file records the targets, options, versions and any random seed, so
the run can be repeated.

Step 6: how often is each unit chosen?
--------------------------------------

There are usually many solutions that are almost as good. Annealing finds a
different one in each run, and the share of runs that choose a unit (the
*selection frequency*, Marxan's summed solution) shows where there is choice:

.. literalinclude:: ../examples/prioritisation.py
   :language: python
   :start-after: # [step-6-annealing]
   :end-before: # [end-step-6-annealing]
   :dedent: 4

.. figure:: images/prio_frequency.png
   :width: 75%
   :align: center

   Units chosen in nearly every run have few alternatives.

A few points matter here:

* The *species penalty factor* (``spf``) of each target sets the penalty for
  missing it. :func:`~rsgispy.modelling.prioritisation.calibrate_spf` finds
  values just high enough for 80 % of the runs to meet every target. Calibrate
  them first with a BLM of 0 if you use annealing to choose the BLM, and again
  with the BLM you choose.
* Check the number of iterations with
  :func:`~rsgispy.modelling.prioritisation.calibrate_annealing_iters` and of runs
  with :func:`~rsgispy.modelling.prioritisation.calibrate_n_runs`.
* Only runs that meet every target are counted, unlike in Marxan
  (``feasible_only=False`` gives Marxan's result).
* The map is **not** a reserve network, and a high frequency does not prove that
  a unit is irreplaceable.
* :func:`~rsgispy.modelling.prioritisation.check_selection_bias` tests whether
  units at the edge of the study area, or large units, are chosen more or less
  often for that reason alone. ``edge_factor`` in ``create_problem`` corrects the
  first.

:func:`~rsgispy.modelling.prioritisation.gen_solution_portfolio` finds several
different solutions with the exact solver, to present as options.

Step 7: importance and the order of action
------------------------------------------

.. literalinclude:: ../examples/prioritisation.py
   :language: python
   :start-after: # [step-7-importance]
   :end-before: # [end-step-7-importance]
   :dedent: 4

The *replacement cost* is the extra cost if a unit is not available; each unit
needs one solve. The *priority rank* orders the units by how much they reduce
the shortfalls as the budget grows.

Step 8: how robust is it?
-------------------------

Maps and costs contain errors. This solves the problem again with random errors
in them, without a group of features, and with half and twice the BLM:

.. literalinclude:: ../examples/prioritisation.py
   :language: python
   :start-after: # [step-8-robust]
   :end-before: # [end-step-8-robust]
   :dedent: 4

``jaccard`` is the overlap with the original solution (1 = the same units) and
``base_targets_met`` how many of the targets the original solution would still
meet if the changed data were right. If a map has a known accuracy, use it to
set the errors. ``calc_lock_cost`` gives the extra cost of working around the
existing protected areas and the excluded units.

Step 9: a fixed budget
----------------------

If the budget is fixed and cannot meet every target, minimise the shortfalls
instead:

.. literalinclude:: ../examples/prioritisation.py
   :language: python
   :start-after: # [step-9-budget]
   :end-before: # [end-step-9-budget]
   :dedent: 4

This trades one target against another, so always report the shortfalls. Use it
for a real budget limit, not to make targets look affordable.

Step 10: management zones
-------------------------

Places can be managed in different ways. Each
:class:`~rsgispy.modelling.prioritisation.Zone` has its own cost and can count
only part of a feature towards the targets, and targets can apply to some zones
only:

.. literalinclude:: ../examples/prioritisation.py
   :language: python
   :start-after: # [step-10-zones]
   :end-before: # [end-step-10-zones]
   :dedent: 4

.. figure:: images/prio_zones.png
   :width: 75%
   :align: center

   Two zones: ``no_take`` counts all of a feature, ``sustainable_use`` 70 %.

``zone_compat`` sets the cost of an edge between two zones. With the default of
0 it costs twice as much as an ordinary outer edge, with 0.5 the same, and with
1 nothing. Problems with zones take much longer to solve exactly, so start with
a ``gap`` of 0.05 or more and a ``time_limit``.

Working with Marxan
-------------------

:func:`~rsgispy.modelling.prioritisation.read_marxan_inputs` opens an existing
Marxan project and :func:`~rsgispy.modelling.prioritisation.write_marxan_inputs`
writes one, for problems with one zone:

.. code-block:: python

   import rsgispy.modelling.prioritisation as prio

   prob, opts = prio.read_marxan_inputs("marxan/input.dat", "units.gpkg", "units")
   sol = prio.solve_problem(prob, opts["blm"])

Three differences from Marxan are worth knowing:

* The best annealing run must meet every target if any run does. Marxan reports
  the lowest score, which can miss one; ``run_table`` marks both.
* A target without ``spf`` has a factor of 1, not 0.
* ``target_tolerance`` (``MISSLEVEL``) only affects reporting, as in Marxan.
