"""
The settings of the GATv2 embedding: one frozen object whose defaults are the script's values.

Without a settings file a run computes the reference (ADR 0001). An optional JSON settings
file changes any value (advanced use, ADR 0002, D9): it is read with the standard library,
never evaluated; unknown keys, duplicate keys and wrong types are rejected with one line.
The settings used are written into the output as `gat_settings`.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from .errors import InputError

POOLINGS = ("max", "add", "mean")

# Edge columns read by the model's transforms (pending question 4 of ADR 0001):
# column 0 is the ETDAC value, columns 4 and 5 are the cross-feature flags.
MIN_EDGE_FEATURES = 6


@dataclass(frozen=True)
class GatSettings:
    """Hyperparameters of the network and of the run; defaults from GAT_ETDAC_embeddings.py."""

    # GATv2Conv (script lines 300-312)
    heads: int = 4
    out_channels: int = 8
    negative_slope: float = 0.05
    dropout: float = 0.2
    bias: bool = True
    # Edge-feature transforms of MyGAT.forward (script lines 327, 331, 344, 351)
    feature_boosts: tuple[float, ...] = (3.0, 1.0, 1.0, 1.0, 100.0, 50.0)
    attention_temp_scale: float = 1.5
    interaction_scale: float = 5.0
    noise_std: float = 0.01
    # Run (script lines 385, 388, 405)
    seed: int = 42
    batch_size: int = 10
    pooling: str = "max"

    def __post_init__(self) -> None:
        for name in ("heads", "out_channels", "batch_size"):
            _check_int(name, getattr(self, name), minimum=1)
        _check_int("seed", self.seed, minimum=0)
        if not isinstance(self.bias, bool):
            raise InputError(f"setting 'bias' must be true or false, got {self.bias!r}")
        for name in ("negative_slope", "attention_temp_scale", "interaction_scale", "noise_std"):
            object.__setattr__(self, name, _check_float(name, getattr(self, name)))
        object.__setattr__(self, "dropout", _check_float("dropout", self.dropout))
        if not 0.0 <= self.dropout < 1.0:
            raise InputError(f"setting 'dropout' must be in [0, 1), got {self.dropout!r}")
        if self.noise_std < 0.0:
            raise InputError(f"setting 'noise_std' must be >= 0, got {self.noise_std!r}")
        if isinstance(self.feature_boosts, (str, bytes)) or not isinstance(self.feature_boosts, (list, tuple)):
            raise InputError(f"setting 'feature_boosts' must be a list of numbers, got {self.feature_boosts!r}")
        boosts = tuple(_check_float("feature_boosts", value) for value in self.feature_boosts)
        object.__setattr__(self, "feature_boosts", boosts)
        if self.pooling not in POOLINGS:
            raise InputError(f"setting 'pooling' must be one of {', '.join(POOLINGS)}, got {self.pooling!r}")

    @property
    def embedding_size(self) -> int:
        """Values per embedding: the heads' outputs are concatenated."""
        return self.heads * self.out_channels

    def to_dict(self) -> dict[str, Any]:
        """The settings as plain JSON values (lists for tuples), for the output's `gat_settings`."""
        values = asdict(self)
        values["feature_boosts"] = list(self.feature_boosts)
        return values

    def to_json(self) -> str:
        """`gat_settings`: the complete settings used, JSON with sorted keys, ASCII only."""
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=True)


def _check_int(name: str, value: Any, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InputError(f"setting {name!r} must be a whole number, got {value!r}")
    if value < minimum:
        raise InputError(f"setting {name!r} must be >= {minimum}, got {value!r}")


def _check_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise InputError(f"setting {name!r} must be a finite number, got {value!r}")
    return float(value)


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise InputError(f"settings file: duplicate key(s) {', '.join(map(repr, duplicates))}")
    return dict(pairs)


def _reject_constant(name: str) -> Any:
    raise InputError(f"settings file: {name} is not a number")


def load_settings(path: Path | None) -> GatSettings:
    """The default settings, or the defaults changed by the keys of a JSON settings file."""
    if path is None:
        return GatSettings()
    try:
        values = json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicates,
            parse_constant=_reject_constant,
        )
    except json.JSONDecodeError as error:
        raise InputError(f"{path}: not valid JSON (line {error.lineno}, column {error.colno}: {error.msg})") from None
    except UnicodeDecodeError:
        raise InputError(f"{path}: not UTF-8 text") from None
    if not isinstance(values, dict):
        raise InputError(f"{path}: a JSON object with setting names as keys is expected")
    known = {field.name for field in fields(GatSettings)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise InputError(f"{path}: unknown setting(s) {', '.join(map(repr, unknown))}; known: {', '.join(sorted(known))}")
    return GatSettings(**values)


def check_settings_fit(settings: GatSettings, edge_feature_count: int) -> None:
    """The settings must fit the input: one boost per edge column, and the columns the model reads."""
    if edge_feature_count < MIN_EDGE_FEATURES:
        raise InputError(
            f"the input has {edge_feature_count} edge features; the model reads columns 0, 4 and 5, "
            f"so at least {MIN_EDGE_FEATURES} are needed"
        )
    if len(settings.feature_boosts) != edge_feature_count:
        raise InputError(
            f"setting 'feature_boosts' has {len(settings.feature_boosts)} values, "
            f"the input has {edge_feature_count} edge features"
        )
