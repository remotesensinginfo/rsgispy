rsgispy.modelling
=================

.. seealso::

   Guides: :doc:`guides/species_distribution_modelling` and
   :doc:`guides/prioritisation`

   Tutorials: :tutorial-dir:`species distribution modelling case study <11_case_study_species_distribution>`,
   :tutorial-dir:`section 14, conservation prioritisation <14_prioritisation>` (:doc:`tutorials`)

   Thinning (spatial rarefaction) of occurrence records:
   :func:`rsgispy.vector.geoms.thin_pts_by_raster_grid`,
   :func:`rsgispy.vector.geoms.thin_pts_min_dist`,
   :func:`rsgispy.vector.geoms.thin_vector_geoms` and
   :func:`rsgispy.modelling.species_distribution.thin_pts_env_space`.
   Spatial cross-validation: :mod:`rsgispy.ml.cv` (``cv`` in
   :func:`rsgispy.modelling.species_distribution.fit_kfold_sklearn_mdls`).
   Evaluation: :func:`rsgispy.modelling.species_distribution.calc_sdm_eval_metrics`
   and the continuous Boyce index
   (:func:`rsgispy.modelling.species_distribution.calc_boyce_index`); null-model
   significance (:func:`rsgispy.modelling.species_distribution.calc_null_model_auc`)
   and residual autocorrelation
   (:func:`rsgispy.modelling.species_distribution.calc_residual_autocorrelation`,
   :func:`rsgispy.vector.stats.calc_correlogram`).

   Projection to other scenarios: :func:`rsgispy.modelling.species_distribution.copy_env_vars_for_scenario`,
   extrapolation maps (:func:`rsgispy.modelling.species_distribution.calc_mess`,
   :func:`rsgispy.modelling.species_distribution.calc_exdet`) and
   :func:`rsgispy.modelling.species_distribution.calc_range_change`.

   MaxEnt without extra dependencies:
   :class:`rsgispy.modelling.species_distribution.MaxentClassifier` and
   :func:`rsgispy.modelling.species_distribution.tune_maxent_beta`.

   Sampling bias: :func:`rsgispy.modelling.species_distribution.create_bias_grid`,
   ``bias_img`` in :func:`rsgispy.modelling.species_distribution.gen_pseudo_absences_smpls`,
   ``fixed_var_vals`` in the ``pred_*`` functions and
   :func:`rsgispy.modelling.species_distribution.calc_bias_weights` with
   ``sample_weight_col``.

.. automodule:: rsgispy.modelling
   :no-index:

Submodules
----------

* :doc:`modelling/species_distribution` — Species distribution modelling workflows using ``scikit-learn`` and :mod:`rsgispy.imageprocess`.
* :doc:`modelling/prioritisation` — Systematic conservation prioritisation: where to protect at least cost, with exact and annealing solvers.

.. toctree::
   :maxdepth: 1

   modelling/species_distribution
   modelling/prioritisation
