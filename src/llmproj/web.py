"""Read-only experimental API over the versioned notebook artifacts."""

import json
import math
import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .catalog import load_manifest, policy_catalog, validation_scenarios
from .environment import EnvironmentConfig, SequentialGPUEnv
from .hybrid import HybridOutcomeModel
from .metrics import policy_metrics
from .persistence import get_simulation, list_simulations, save_simulation
from .q_learning import QLearningAgent

ARTIFACTS = Path(os.getenv("LLMPROJ_ARTIFACTS", "artifacts")).resolve()
app = FastAPI(title="LLM GPU Allocation", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        "CORS_ORIGINS", "http://localhost:8080,http://localhost:5173"
    ).split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


def manifest() -> dict:
    return load_manifest(ARTIFACTS)


def policies() -> dict[str, dict]:
    return {p["id"]: p for p in policy_catalog(ARTIFACTS)}


def scenarios() -> list[pd.DataFrame]:
    return validation_scenarios(ARTIFACTS)


class SimulationRequest(BaseModel):
    policy_id: str = Field(min_length=1)
    scenario_id: int = Field(ge=0)
    quantile: float = Field(
        default=0.95,
        description="Evaluation threshold; training reward stays at its original quantile",
    )


class HealthResponse(BaseModel):
    status: str
    artifacts_available: bool


class SimulationResponse(BaseModel):
    id: int | None
    origin: str
    reward_quantile: float
    evaluation_quantile: float
    metrics: dict
    trajectory: list[dict]


@app.get("/api/v1/health", response_model=HealthResponse)
def health() -> dict:
    available = (ARTIFACTS / "environment_manifest.json").is_file() and (
        ARTIFACTS / "app_hourly.parquet"
    ).is_file()
    return {
        "status": "ok" if available else "degraded",
        "artifacts_available": available,
    }


@app.get("/api/v1/ready")
def ready() -> dict:
    if not health()["artifacts_available"]:
        raise HTTPException(503, "Artifacts unavailable")
    if os.getenv("DATABASE_URL"):
        try:
            from .persistence import connect

            with connect() as db:
                db.execute("SELECT 1")
        except Exception as exc:
            raise HTTPException(503, "Database unavailable") from exc
    return {"status": "ready"}


@app.get("/api/v1/catalog")
def catalog() -> dict:
    history = manifest()["training"]["environment"]["history"]
    levels = manifest()["support_levels"]
    coverage = pd.read_csv(ARTIFACTS / "action_strategy_coverage_detail.csv")
    items = [
        {
            "id": i,
            "group": str(s.group.iloc[0]),
            "app_id": str(s.app_id.iloc[0]),
            "gpu_type": str(s.gpu_type.iloc[0]),
            "hours": len(s),
            "start_time_s": int(s.time_s.iloc[0]),
            "end_time_s": int(s.time_s.iloc[-1]),
            "effective_hours": len(s) - history,
            "initial_gpu": float(s.gpu_count.iloc[history - 1]),
            "historical_levels": sorted(levels[str(s.group.iloc[0])]),
            "demand": {
                "mean": float(s.qps_norm.iloc[history:].mean()),
                "min": float(s.qps_norm.iloc[history:].min()),
                "max": float(s.qps_norm.iloc[history:].max()),
                "p95": float(s.qps_norm.iloc[history:].quantile(0.95)),
            },
            "action_availability": {
                strategy: {
                    "hours": len(part),
                    "reduce": int(part.valid_reduce.sum()),
                    "hold": int(part.valid_hold.sum()),
                    "increase": int(part.valid_increase.sum()),
                    "hold_only": int(part.hold_only.sum()),
                }
                for strategy, part in coverage.loc[coverage.scenario == i].groupby(
                    "strategy"
                )
            },
        }
        for i, s in enumerate(scenarios())
    ]
    return {
        "policies": policy_catalog(ARTIFACTS),
        "scenarios": items,
        "groups": sorted({s["group"] for s in items}),
        "origin": "observed_scenarios",
    }


@app.get("/api/v1/results/{name}")
def results(name: str) -> list[dict]:
    allowed = {
        "hybrid_metrics",
        "hybrid_pareto",
        "hybrid_curves",
        "hybrid_threshold_sensitivity",
        "action_strategy_metrics",
        "action_strategy_pareto",
        "action_strategy_curves",
        "action_strategy_thresholds",
    }
    if name not in allowed:
        raise HTTPException(404, "Unknown result table")
    rows = json.loads(pd.read_csv(ARTIFACTS / f"{name}.csv").to_json(orient="records"))
    if name.endswith("pareto"):
        for row in rows:
            row["non_dominated_3d"] = row["non_dominated"]
    return rows


@app.get("/api/v1/simulations/{run_id}")
def simulation(run_id: int) -> dict:
    if not os.getenv("DATABASE_URL"):
        raise HTTPException(503, "Simulation history requires PostgreSQL")
    result = get_simulation(run_id)
    if result is None:
        raise HTTPException(404, "Simulation not found")
    return result


@app.get("/api/v1/simulations")
def simulation_history() -> list[dict]:
    if not os.getenv("DATABASE_URL"):
        raise HTTPException(503, "Simulation history requires PostgreSQL")
    return list_simulations()


@app.post("/api/v1/simulations", response_model=SimulationResponse)
def simulate(request: SimulationRequest) -> dict:
    selected = policies().get(request.policy_id)
    if selected is None or request.scenario_id >= len(scenarios()):
        raise HTTPException(422, "Policy or scenario unavailable")
    if request.quantile not in (0.90, 0.95, 0.99):
        raise HTTPException(422, "Quantile must be p90, p95 or p99")
    payload = json.loads((ARTIFACTS / selected["filename"]).read_text(encoding="utf-8"))
    policy = QLearningAgent.from_dict(payload)
    scenario = scenarios()[request.scenario_id]
    group = str(scenario.group.iloc[0])
    if group not in policy.discretizer.references:
        raise HTTPException(422, "Policy incompatible with scenario")
    alpha = selected["alpha"]
    model = HybridOutcomeModel(
        joblib.load(ARTIFACTS / manifest()["models"]["original"]), alpha
    )
    environment_data = payload.get(
        "environment_config", manifest()["training"]["environment"]
    )
    config = EnvironmentConfig(**{**environment_data, "seed": selected["seed"]})
    levels = {g: set(v) for g, v in manifest()["support_levels"].items()}
    stored_transitions = (
        manifest().get("action_strategy_comparison", {}).get("observed_transitions", {})
    )
    transitions = {
        group: {tuple(pair) for pair in pairs}
        for group, pairs in stored_transitions.items()
    }
    env = SequentialGPUEnv(
        scenario,
        model,
        levels,
        policy.discretizer.references,
        config,
        transitions=transitions,
    )
    observation = env.reset()
    records = []
    while not env.done:
        state = policy.discretizer.encode(observation)
        q_values = policy.q.get(state)
        action = policy.choose(observation)
        mask = observation["action_mask"]
        candidates = env.candidates()
        previous_gpu = float(observation["history"][-1][0])
        observation, _, _, record = env.step(action)
        records.append(
            {
                **record,
                "previous_gpu": previous_gpu,
                "action": action,
                "action_mask": mask,
                "action_candidates": [
                    float(value) if math.isfinite(value) else None
                    for value in candidates
                ],
                "q_state_seen": q_values is not None,
                "q_values": [
                    float(q_values[index])
                    if q_values is not None and mask[index]
                    else None
                    for index in range(3)
                ],
                "origin": "simulated",
            }
        )
    thresholds = {
        key: policy.discretizer.references[group]["thresholds"][key][
            str(request.quantile)
        ]["value"]
        for key in ("ttft", "tpot")
    }
    result = {
        "origin": "simulated",
        "reward_quantile": config.threshold_quantile,
        "evaluation_quantile": request.quantile,
        "metrics": policy_metrics(records, thresholds),
        "trajectory": records,
    }
    result["id"] = save_simulation(
        request.policy_id, request.scenario_id, request.quantile, result
    )
    return result
