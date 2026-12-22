"""Carregamento rastreável da tabela horária do Alibaba MaaS."""

import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

URL = "https://tre-clusterdata.oss-cn-hangzhou.aliyuncs.com/cluster-trace-v2026-maas/data/app_metrics.csv.zip"
SHA256 = "c03d3a0cd81d1bd1060eee5035022ea071879817b794cc0c7bf2ad6659cfe927"
KEY = ["app_id", "gpu_type", "time_s"]
METRICS = ["qps_norm", "gpu_count", "ttft", "tpot"]


def load_app_metrics(cache_dir: Path) -> tuple[pd.DataFrame, dict]:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "app_metrics.csv.zip"
    data = path.read_bytes() if path.exists() else None
    if data is None or hashlib.sha256(data).hexdigest() != SHA256:
        with urlopen(URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError(
                "SHA-256 diferente do esperado; revisar a versão da fonte."
            )
        path.write_bytes(data)
    frame = pd.read_csv(
        BytesIO(data), compression="zip", na_values=[r"\N"], keep_default_na=False
    )
    return frame, {"url": URL, "sha256_zip": SHA256, "cache": str(path)}


def hourly_projection(app: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Conserva apenas grupos/hora com uma ocorrência de cada métrica requerida."""
    selected = app[app.metric.isin(METRICS)].dropna(subset=["gpu_type"])
    counts = selected.groupby(KEY).metric.agg(["size", "nunique"])
    valid = counts[counts["size"].eq(4) & counts["nunique"].eq(4)].reset_index()[KEY]
    wide = (
        selected.merge(valid, on=KEY, validate="many_to_one")
        .pivot(index=KEY, columns="metric", values="value")
        .dropna()
        .reset_index()
        .sort_values(KEY)
        .reset_index(drop=True)
    )
    wide.columns.name = None
    if wide.duplicated(KEY).any():
        raise ValueError("Chave horária duplicada após a projeção.")
    wide["day"] = wide.time_s // 86400
    wide["group"] = wide.app_id + "|" + wide.gpu_type
    return wide, counts


def add_lags(wide: pd.DataFrame, max_lag: int = 24) -> pd.DataFrame:
    out = wide.copy()
    grouped = out.groupby(["app_id", "gpu_type"], sort=False)
    cols = {}
    for lag in range(1, max_lag + 1):
        for metric in METRICS:
            cols[f"{metric}_lag{lag}"] = grouped[metric].shift(lag)
        cols[f"time_lag{lag}"] = grouped.time_s.shift(lag)
    out = pd.concat([out, pd.DataFrame(cols, index=out.index)], axis=1)
    out["delta_gpu"] = out.gpu_count - out.gpu_count_lag1
    return out
