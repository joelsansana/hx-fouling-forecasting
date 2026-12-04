"""Golden regression helpers: compare the port's artefacts with the original ones.

Nothing here tunes anything: every difference is measured and reported with
its status (``OK`` = bit-exact, ``FLOAT_NOISE`` = within tolerance,
``ROW_COUNT_MISMATCH`` = the reference covers more/less rows, in which case the
overlap is compared too and the prefix relation is checked).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from pandas import DataFrame

from hxfouling.schema import BATCH_ID, TIMESTAMP_INDEX

_log: Final = logging.getLogger(__name__)

#: Relative tolerance below which a difference is reported as floating-point noise.
FLOAT_NOISE_RTOL: Final = 1e-9
#: Absolute floor for the noise test (columns whose scale is ~1).
FLOAT_NOISE_ATOL: Final = 1e-9

STATUS_OK: Final = "OK (bit-exact)"
STATUS_NOISE: Final = "FLOAT_NOISE"
STATUS_MISMATCH: Final = "MISMATCH"
STATUS_ROWS: Final = "ROW_COUNT_MISMATCH"


@dataclass
class FrameComparison:
    name: str
    rows_port: int
    rows_ref: int
    cols_equal_order: bool
    cols_set_equal: bool
    only_in_port: list[str] = field(default_factory=list)
    only_in_ref: list[str] = field(default_factory=list)
    index_equal_overlap: bool = False
    rows_overlap: int = 0
    per_column: DataFrame = field(default_factory=DataFrame)
    max_abs_overall: float = float("nan")
    max_rel_overall: float = float("nan")
    nan_mismatch: int = 0
    prefix_of_reference: bool | None = None
    overlap_status: str | None = None
    status: str = STATUS_MISMATCH

    @property
    def within_float_noise(self) -> bool:
        return bool(
            np.isfinite(self.max_rel_overall)
            and (
                self.max_rel_overall <= FLOAT_NOISE_RTOL or self.max_abs_overall <= FLOAT_NOISE_ATOL
            )
        )


def compare_frames(
    port: DataFrame,
    reference: DataFrame,
    name: str,
    *,
    id_label: str = TIMESTAMP_INDEX,
) -> FrameComparison:
    """Compare two artefacts row by row (aligned on the index) over the shared columns."""
    cmp = FrameComparison(
        name=name,
        rows_port=len(port),
        rows_ref=len(reference),
        cols_equal_order=list(map(str, port.columns)) == list(map(str, reference.columns)),
        cols_set_equal=set(map(str, port.columns)) == set(map(str, reference.columns)),
        only_in_port=sorted(set(map(str, port.columns)) - set(map(str, reference.columns))),
        only_in_ref=sorted(set(map(str, reference.columns)) - set(map(str, port.columns))),
    )
    # The port holds a DatetimeIndex while a reference read from CSV has a string index
    # (as in the research code); compare both on the same, parsed representation.
    port, reference = _same_index_type(port, reference)
    if cmp.rows_port != cmp.rows_ref:
        # compare the overlap (reference rows whose index the port also produced)
        if isinstance(reference.index, pd.Index) and isinstance(port.index, pd.Index):
            common = reference.index.intersection(port.index)
            ref_overlap = reference.loc[common] if len(common) else reference.iloc[0:0]
            port_overlap = port.loc[common] if len(common) else port.iloc[0:0]
            cmp.rows_overlap = len(common)
            cmp.index_equal_overlap = bool(
                len(common) > 0 and port_overlap.index.equals(ref_overlap.index)
            )
            # prefix check: are the port rows exactly the first rows of the reference?
            n = min(cmp.rows_port, cmp.rows_ref)
            cmp.prefix_of_reference = bool(n > 0 and port.index[:n].equals(reference.index[:n]))
            cmp.status = STATUS_ROWS
            if len(common):
                cmp.per_column = _per_column(port_overlap, ref_overlap)
                _measure(cmp)
                cmp.overlap_status = _classify(cmp)
        return cmp
    cmp.index_equal_overlap = bool(port.index.equals(reference.index))
    cmp.rows_overlap = cmp.rows_port
    cmp.per_column = _per_column(port, reference)
    _measure(cmp)
    cmp.status = _classify(cmp)
    return cmp


def _same_index_type(a: DataFrame, b: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Re-index both frames on one representation when either index is a DatetimeIndex."""
    if a.index.dtype.kind != "M" and b.index.dtype.kind != "M":
        return a, b
    ia = pd.DatetimeIndex(pd.to_datetime(a.index)).as_unit("ns")
    ib = pd.DatetimeIndex(pd.to_datetime(b.index)).as_unit("ns")
    if ia.name is None:
        ia.name = a.index.name
    if ib.name is None:
        ib.name = b.index.name
    return a.set_axis(ia, axis=0), b.set_axis(ib, axis=0)


def _per_column(a: DataFrame, b: DataFrame) -> DataFrame:
    rows = []
    for c in a.columns:
        if c not in b.columns:
            continue
        x = a[c].to_numpy(dtype=float)
        y = b[c].to_numpy(dtype=float)
        both_nan = np.isnan(x) & np.isnan(y)
        d = np.abs(x - y)
        d[both_nan] = 0.0
        finite = np.isfinite(d)
        scale = float(np.nanmax(np.abs(y))) if len(y) else 1.0
        rows.append(
            {
                "column": str(c),
                "max_abs_delta": float(np.max(d[finite])) if finite.any() else 0.0,
                "max_rel_delta": float(np.max(d[finite]) / scale)
                if finite.any() and scale
                else 0.0,
                "nan_mismatch": int((np.isnan(x) != np.isnan(y)).sum()),
                "rows_compared": len(x),
            }
        )
    return pd.DataFrame(rows)


def _measure(cmp: FrameComparison) -> None:
    """Fill the overall deltas from the per-column table."""
    if cmp.per_column.empty:
        return
    cmp.max_abs_overall = float(cmp.per_column["max_abs_delta"].max())
    cmp.max_rel_overall = float(cmp.per_column["max_rel_delta"].max())
    cmp.nan_mismatch = int(cmp.per_column["nan_mismatch"].sum())


def _classify(cmp: FrameComparison) -> str:
    """Verdict from the measured deltas: bit-exact, float noise, or mismatch."""
    if cmp.per_column.empty:
        return STATUS_MISMATCH
    if cmp.max_abs_overall == 0.0 and cmp.index_equal_overlap and cmp.nan_mismatch == 0:
        return STATUS_OK
    if cmp.within_float_noise and cmp.nan_mismatch == 0:
        return STATUS_NOISE
    return STATUS_MISMATCH


def comparison_to_markdown(cmp: FrameComparison) -> str:
    lines = [
        f"### {cmp.name}",
        "",
        f"- rows: port {cmp.rows_port} vs reference {cmp.rows_ref}"
        + (f" (overlap compared: {cmp.rows_overlap})" if cmp.rows_port != cmp.rows_ref else ""),
        f"- columns: same set = {cmp.cols_set_equal}; same order = {cmp.cols_equal_order}"
        + (f"; only in port: {cmp.only_in_port}" if cmp.only_in_port else "")
        + (f"; only in reference: {cmp.only_in_ref}" if cmp.only_in_ref else ""),
        f"- index equal over overlap: {cmp.index_equal_overlap}",
    ]
    if cmp.prefix_of_reference is not None:
        lines.append(
            f"- port rows are an exact prefix of the reference (by index): {cmp.prefix_of_reference}"
        )
    if cmp.overlap_status is not None:
        lines.append(f"- overlap comparison status: {cmp.overlap_status}")
    lines += [
        f"- max |delta| overall: {cmp.max_abs_overall:.3e}; max relative |delta|: {cmp.max_rel_overall:.3e}; NaN mismatches: {cmp.nan_mismatch}",
        f"- **status: {cmp.status}**",
        "",
        "| column | max abs delta | max rel delta | NaN mismatch | rows |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for rec in cmp.per_column.itertuples(index=False):
        lines.append(
            f"| {rec.column} | {rec.max_abs_delta:.3e} | {rec.max_rel_delta:.3e} | {rec.nan_mismatch} | {rec.rows_compared} |"
        )
    return "\n".join(lines) + "\n"


@dataclass
class ModelReference:
    """Per-campaign numbers recorded by the original code replay (baseline JSON)."""

    rmse_cv: float | None
    campaigns: dict[float, dict[str, Any]]

    @classmethod
    def load(cls, path: Path) -> ModelReference | None:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        campaigns = {float(c["campaign"]): c for c in data.get("campaigns", [])}
        return cls(rmse_cv=data.get("rmse_cv"), campaigns=campaigns)


def max_abs(array_a: np.ndarray, array_b: np.ndarray) -> float:
    """Max |a - b| over two equal-length sequences (NaN if lengths differ)."""
    a = np.asarray(array_a, dtype=float)
    b = np.asarray(array_b, dtype=float)
    if a.shape != b.shape:
        return float("nan")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def frame_to_markdown(frame: DataFrame, digits: int = 4) -> str:
    """GitHub-flavoured Markdown table without the ``tabulate`` dependency."""

    def cell(value: object) -> str:
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.{digits}f}" if np.isfinite(value) else "nan"
        if isinstance(value, (int, np.integer)):
            return f"{int(value):g}" if isinstance(value, (np.floating, float)) else str(int(value))
        return str(value)

    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "---|" * frame.shape[1]
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body])


__all__ = [
    "BATCH_ID",
    "FLOAT_NOISE_ATOL",
    "FLOAT_NOISE_RTOL",
    "STATUS_MISMATCH",
    "STATUS_NOISE",
    "STATUS_OK",
    "STATUS_ROWS",
    "FrameComparison",
    "ModelReference",
    "compare_frames",
    "comparison_to_markdown",
    "frame_to_markdown",
    "max_abs",
]
