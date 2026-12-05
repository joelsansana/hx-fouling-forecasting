"""hxfouling — heat-exchanger fouling (mean dP per batch) forecasting.

Public API
----------
- :class:`hxfouling.processing.DataProcessor` — raw export -> clean / resampled frames
- :func:`hxfouling.features.batch_features`, :func:`hxfouling.features.add_lags`
- :func:`hxfouling.splitting.split_campaigns`
- :class:`hxfouling.forecasting.FoulingForecaster` — fit / predict / forecast / Monte-Carlo cone
- :func:`hxfouling.mechanistic.hx_pressure`
- :func:`hxfouling.synthetic.make_synthetic_raw`
- :mod:`hxfouling.guard` — forecast-origin guard (``FutureDataError``)

Import the Phase 2 modules by name: :mod:`hxfouling.pipeline` (the chain as one
call), :mod:`hxfouling.evaluation` / :mod:`hxfouling.experiment` (metrics and
experiment artefacts), :mod:`hxfouling.hybrid` (the five hybrid strategies),
:mod:`hxfouling.cones` (the PLS prediction cone), :mod:`hxfouling.diagnostics`
(PCA / clustering; umap behind the ``diagnostics`` extra).
"""

from hxfouling.config import Config, load_config
from hxfouling.features import add_lags, batch_features
from hxfouling.forecasting import ForecastCone, FoulingForecaster, origin_inputs
from hxfouling.guard import FutureDataError, check_origin
from hxfouling.mechanistic import hx_pressure
from hxfouling.models import MODEL_REGISTRY, build_gpr, build_pls, build_svr
from hxfouling.processing import DataProcessor
from hxfouling.schema import FEATURE_COLUMNS, Hx
from hxfouling.splitting import split_campaigns
from hxfouling.synthetic import make_synthetic_raw

__version__ = "0.1.0"

__all__ = [
    "FEATURE_COLUMNS",
    "MODEL_REGISTRY",
    "Config",
    "DataProcessor",
    "ForecastCone",
    "FoulingForecaster",
    "FutureDataError",
    "Hx",
    "__version__",
    "add_lags",
    "batch_features",
    "build_gpr",
    "build_pls",
    "build_svr",
    "check_origin",
    "hx_pressure",
    "load_config",
    "make_synthetic_raw",
    "origin_inputs",
    "split_campaigns",
]
