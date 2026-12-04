"""Column names as functions of the train label, and the feature-column contract.

Nothing in here knows any plant identifier: the only parameter is the train
label ``"A"`` or ``"B"``.  Every column of the raw, clean, resampled and
feature frames is named by this module so that no other module has to build a
``"HX-A_..."`` string by hand.
"""

from __future__ import annotations

from typing import Final, Literal

Hx = Literal["A", "B"]
HX_LABELS: Final[tuple[Hx, ...]] = ("A", "B")

# --------------------------------------------------------------------------- raw schema
TIMESTAMP_INDEX: Final = "TS"
BATCH_ID: Final = "batch id"
PRODUCT_ID: Final = "PRODUCT ID"
CAMPAIGN_ID: Final = "CAMPAIGN ID"
CAMPAIGN_BATCH: Final = "CAMPAIGN BATCH #"
IN_USE: Final = "in use"

#: The 13 train-prefixed measurements, in raw-file order (``batch id`` precedes them).
RAW_TRAIN_MEASUREMENTS: Final[tuple[str, ...]] = (
    "CW OUT T",
    "CW IN T",
    "CW FLOW",
    "OUT T",
    "IN P",
    "OUT P",
    "DP",
    "PRODUCT ID",
    "IN T",
    "FLOW",
    "campaign id",
    "in use",
    "campaign batch #",
)
#: Train-prefixed columns added by the metric conversion.
DERIVED_TRAIN_COLUMNS: Final[tuple[str, ...]] = ("DT CW", "DT HX")
#: Un-prefixed time columns added after dead-time removal (30 s samples, minutes).
ACTIVE_TSC: Final = "Active TSC"
BATCH_TIME: Final = "batch time"
TIME_COLUMNS: Final[tuple[str, ...]] = (ACTIVE_TSC, BATCH_TIME)

SAMPLE_SECONDS: Final = 30
SECONDS_PER_MINUTE: Final = 60


def col(hx: Hx, name: str) -> str:
    """Fully qualified column name for a measurement on train ``hx``."""
    return f"HX-{hx}_{name}"


def validate_hx(hx: str) -> Hx:
    """Return ``hx`` if it is a valid train label, else raise ``ValueError``."""
    if hx == "A":
        return "A"
    if hx == "B":
        return "B"
    msg = f"hx must be one of {HX_LABELS}, got {hx!r}"
    raise ValueError(msg)


def raw_columns(hx: Hx) -> list[str]:
    """Column order of a raw export (``batch id`` + the 13 train-prefixed measurements)."""
    return [BATCH_ID, *(col(hx, name) for name in RAW_TRAIN_MEASUREMENTS)]


def clean_columns(hx: Hx) -> list[str]:
    """Column order after processing: ``in use`` dropped, derived + time columns appended."""
    kept = (name for name in RAW_TRAIN_MEASUREMENTS if name != IN_USE)
    return [
        BATCH_ID,
        *(col(hx, name) for name in kept),
        *(col(hx, name) for name in DERIVED_TRAIN_COLUMNS),
        *TIME_COLUMNS,
    ]


# --------------------------------------------------------------------------- feature schema
TARGET: Final = "Mean dP"
FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "Mean dP",
    "Total mass",
    "Total heat",
    "Average UA",
    "Average Tin",
    "PRODUCT ID",
    "CAMPAIGN ID",
    "CAMPAIGN BATCH #",
    "POSITION",
)
#: Lagged columns that are *not* carried forward (ids that would duplicate the row's own).
LAG_COLUMNS_DROPPED: Final[tuple[str, ...]] = ("PRODUCT ID", "CAMPAIGN BATCH #")
#: Per-batch covariates used by the predictor, in predictor order after the two lags.
COVARIATE_COLUMNS: Final[tuple[str, ...]] = (
    "Total mass",
    "Average Tin",
    "Total heat",
    "Average UA",
)
LAG_TARGET_COLUMNS: Final[tuple[str, ...]] = ("Mean dP_lag1", "Mean dP_lag2")


def lag_columns(n_lags: int) -> list[str]:
    """Lagged columns carried forward for ``n_lags`` lags, in frame order."""
    carried = [c for c in FEATURE_COLUMNS if c not in LAG_COLUMNS_DROPPED]
    return [f"{c}_lag{i}" for i in range(1, n_lags + 1) for c in carried]
