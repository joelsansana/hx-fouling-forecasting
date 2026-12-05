"""Hybrid modelling strategies: a mechanistic dP core combined with data-driven learners.

Five strategies, one per research script, sharing the campaign split and the
mechanistic parameter fit:

===============  ==============================================================
variant          what it does
===============  ==============================================================
``competitive``  every model predicts the KPI on its own; fitted weight / PLS stack
``cooperative_high``  core + PLS/MLP correction of the batch error (product, mass)
``cooperative_high2`` core + PLS/MLP correction of the batch error (full design matrix)
``cooperative_low``   core + PLS/MLP correction of the sample error (product, flow)
``serial``       core batch mean and diameter loss as extra regressors of the KPI model
===============  ==============================================================

See ``docs/hybrid.md`` for the full table.  Start with
:func:`build_hybrid` / :func:`split_hybrid` / :func:`repeated_cv`.
"""

from hxfouling.hybrid.base import DATA_DRIVEN_MODELS, HybridPredictions, HybridStrategy
from hxfouling.hybrid.competitive import Competitive, weighted_fusion
from hxfouling.hybrid.cooperative import CooperativeHigh, CooperativeHigh2, CooperativeLow
from hxfouling.hybrid.evaluate import (
    DEFAULT_REPEATS,
    DEFAULT_TEST_FRAC,
    HYBRID_VARIANTS,
    build_hybrid,
    repeated_cv,
    split_hybrid,
)
from hxfouling.hybrid.models import build_mlp, build_svr_hybrid, hidden_layer_sizes
from hxfouling.hybrid.parameters import (
    INITIAL_GUESS,
    batch_means,
    diameter_change,
    fit_campaign_parameters,
    fit_hx_parameters,
    fun_opt,
    mech_batch_means,
    simulate_campaign,
)
from hxfouling.hybrid.serial import Serial

__all__ = [
    "DATA_DRIVEN_MODELS",
    "DEFAULT_REPEATS",
    "DEFAULT_TEST_FRAC",
    "HYBRID_VARIANTS",
    "INITIAL_GUESS",
    "Competitive",
    "CooperativeHigh",
    "CooperativeHigh2",
    "CooperativeLow",
    "HybridPredictions",
    "HybridStrategy",
    "Serial",
    "batch_means",
    "build_hybrid",
    "build_mlp",
    "build_svr_hybrid",
    "diameter_change",
    "fit_campaign_parameters",
    "fit_hx_parameters",
    "fun_opt",
    "hidden_layer_sizes",
    "mech_batch_means",
    "repeated_cv",
    "simulate_campaign",
    "split_hybrid",
    "weighted_fusion",
]
