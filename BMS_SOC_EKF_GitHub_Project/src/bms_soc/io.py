"""CSV and JSON helpers with validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def load_csv(path: Path, required_columns: set[str]) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(path)
    table = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
    names = set(table.dtype.names or ())
    missing = required_columns - names
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    result = {name: np.atleast_1d(np.asarray(table[name], dtype=float)) for name in names}
    lengths = {values.size for values in result.values()}
    if len(lengths) != 1:
        raise ValueError(f"{path} contains columns of inconsistent length.")
    for name, values in result.items():
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{path}: column {name} contains non-finite values.")
    return result


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
