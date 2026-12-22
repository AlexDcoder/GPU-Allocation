"""Artifact contracts shared by the API and importer."""

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .environment import continuous_scenarios


@lru_cache
def load_manifest(root: Path) -> dict:
    data = json.loads((root / "environment_manifest.json").read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported artifact schema")
    return data


@lru_cache
def validation_scenarios(root: Path) -> list[pd.DataFrame]:
    manifest = load_manifest(root)
    history = manifest["training"]["environment"]["history"]
    frame = pd.read_parquet(root / "app_hourly.parquet")
    frame = frame.loc[frame.day == manifest["split"]["validation_day"]]
    levels = {g: set(v) for g, v in manifest["support_levels"].items()}
    selected = []
    for scenario in continuous_scenarios(frame, history):
        group = str(scenario.group.iloc[0])
        if group not in levels:
            continue
        offset = next(
            (
                i
                for i in range(len(scenario) - history)
                if scenario.gpu_count.iloc[i + history - 1] in levels[group]
            ),
            None,
        )
        if offset is not None:
            selected.append(scenario.iloc[offset:].reset_index(drop=True))
    return selected


def policy_catalog(root: Path) -> list[dict]:
    manifest = load_manifest(root)
    result = []
    comparison = manifest.get("action_strategy_comparison", {})
    files = [
        (key, filename, "fixo_1") for key, filename in manifest["policies"].items()
    ]
    files.extend(
        (key, filename, key.split(":", 1)[0])
        for key, filename in comparison.get("policy_files", {}).items()
    )
    for key, filename, strategy in files:
        path = root / filename
        if path.name != filename or not path.is_file():
            continue
        alpha, seed = key.rsplit(":", 2)[-2:]
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            payload.get("schema_version") != 1
            or payload.get("algorithm") != "tabular_q_learning"
            or payload.get("action_strategy", strategy) != strategy
        ):
            continue
        result.append(
            {
                "id": key,
                "alpha": float(alpha),
                "seed": int(seed),
                "strategy": strategy,
                "filename": filename,
                "groups": sorted(payload["references"]),
            }
        )
    return result
