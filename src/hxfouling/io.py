"""File IO for the pipeline: schema-checked loaders, writers, parquet, digests.

Only this module (and the CLI) writes files; the processing / feature /
forecasting code returns frames.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Final

import pandas as pd
from pandas import DataFrame

from hxfouling.schema import TIMESTAMP_INDEX, Hx, raw_columns, validate_hx

_log: Final = logging.getLogger(__name__)


def _readable(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_file():
        msg = f"file not found: {p}"
        raise FileNotFoundError(msg)
    return p


def load_raw_csv(path: str | Path, hx: Hx) -> DataFrame:
    """Read a raw export (``TS`` index) and check it carries the ``hx`` column layout."""
    label = validate_hx(hx)
    p = _readable(path)
    df = pd.read_csv(p, index_col=0)
    expected = raw_columns(label)
    if list(df.columns) != expected:
        msg = (
            f"{p}: expected the raw {label} column layout starting with {expected[1]!r}, "
            f"got {list(df.columns)[:3]} ..."
        )
        raise ValueError(msg)
    if df.index.name != TIMESTAMP_INDEX:
        df.index.name = TIMESTAMP_INDEX
    _log.info("loaded raw %s: %d rows x %d columns from %s", label, len(df), df.shape[1], p)
    return df


def load_features(path: str | Path) -> DataFrame:
    """Read a batch-level feature frame (index ``batch id``)."""
    p = _readable(path)
    df = pd.read_csv(p, index_col=0)
    if df.index.name is None:
        df.index.name = "batch id"
    return df


def write_csv(
    df: DataFrame, path: str | Path, *, float_format: str | None = None, index: bool = True
) -> Path:
    """Write a frame to CSV (parents created); the default float repr round-trips exactly.

    ``index=False`` is for tables whose row order is incidental (metric tables).
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, float_format=float_format, index=index)
    _log.info("wrote %s (%d rows)", p, len(df))
    return p


def to_parquet(df: DataFrame, path: str | Path) -> Path:
    """Write a frame to parquet (pyarrow)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p)
    return p


def read_parquet(path: str | Path) -> DataFrame:
    """Read a parquet frame written by :func:`to_parquet`."""
    return pd.read_parquet(_readable(path))


def sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Hex digest of a file, streamed in ``chunk_size`` blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()
