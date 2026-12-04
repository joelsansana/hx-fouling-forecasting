"""YAML configuration (pydantic-validated) for the CLI.

Relative paths in a config are resolved against the current working directory,
so ``uv run hxfouling regression --config configs/hx_a.yaml`` works from the
repository root.  The file names carry only the train label, never plant ids.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

Hx = Literal["A", "B"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ArtefactPaths(_Strict):
    clean: Path
    clean_resample: Path
    features: Path


class ReferenceRerun(_Strict):
    """Outputs of the ORIGINAL code re-run on the shipped raw file (second regression target)."""

    dir: Path | None = None


class SplitConfig(_Strict):
    test_frac: float = Field(default=0.3, gt=0.0, lt=1.0)
    seed: int = 42


class ModelConfig(_Strict):
    name: Literal["pls", "svr", "gpr"] = "pls"
    n_jobs: int = 1


class ForecastConfig(_Strict):
    horizon: int = Field(default=5, ge=1)
    mc_runs: int = Field(default=1000, ge=1)
    confidence: float = Field(default=95.0, gt=0.0, lt=100.0)
    seed: int = 0


class OutputsConfig(_Strict):
    dir: Path = Path("reports")


class Config(_Strict):
    hx: Hx
    raw_path: Path
    artefacts: ArtefactPaths
    reference_rerun: ReferenceRerun = ReferenceRerun()
    outputs: OutputsConfig = OutputsConfig()
    split: SplitConfig = SplitConfig()
    model: ModelConfig = ModelConfig()
    forecast: ForecastConfig = ForecastConfig()

    @field_validator("hx")
    @classmethod
    def _known_train(cls, value: str) -> str:
        if value not in ("A", "B"):
            msg = f"hx must be 'A' or 'B', got {value!r}"
            raise ValueError(msg)
        return value

    def resolve_paths(self, base: Path) -> Config:
        """Return a copy whose relative paths are anchored at ``base``."""

        def anchor(p: Path | None) -> Path | None:
            return None if p is None else (p if p.is_absolute() else base / p)

        return self.model_copy(
            update={
                "raw_path": anchor(self.raw_path),
                "artefacts": self.artefacts.model_copy(
                    update={
                        "clean": anchor(self.artefacts.clean),
                        "clean_resample": anchor(self.artefacts.clean_resample),
                        "features": anchor(self.artefacts.features),
                    }
                ),
                "reference_rerun": self.reference_rerun.model_copy(
                    update={"dir": anchor(self.reference_rerun.dir)}
                ),
                "outputs": self.outputs.model_copy(update={"dir": anchor(self.outputs.dir)}),
            }
        )


def load_config(path: str | Path, base: Path | None = None) -> Config:
    """Read a YAML config and resolve its paths against ``base`` (default: cwd)."""
    p = Path(path)
    if not p.is_file():
        msg = f"config not found: {p}"
        raise FileNotFoundError(msg)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    return Config.model_validate(data).resolve_paths(base or Path.cwd())
