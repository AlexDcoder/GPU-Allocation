"""Small PostgreSQL repository; artifact files stay on disk."""

import json
import os
from pathlib import Path

import pandas as pd

from .catalog import load_manifest, policy_catalog, validation_scenarios

MIGRATIONS = Path(os.getenv("LLMPROJ_MIGRATIONS", "migrations")).resolve()


def connect():
    import psycopg

    return psycopg.connect(os.environ["DATABASE_URL"])


def migrate() -> None:
    with connect() as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations (version text PRIMARY KEY)"
        )
        for path in sorted(MIGRATIONS.glob("*.sql")):
            if db.execute(
                "SELECT 1 FROM schema_migrations WHERE version=%s", (path.name,)
            ).fetchone():
                continue
            db.execute(path.read_text(encoding="utf-8"))
            db.execute("INSERT INTO schema_migrations VALUES (%s)", (path.name,))


def import_artifacts(root: Path) -> None:
    manifest = load_manifest(root)
    with connect() as db:
        db.execute(
            "INSERT INTO experiments(id, manifest) VALUES (%s,%s::jsonb) ON CONFLICT (id) DO UPDATE SET manifest=EXCLUDED.manifest",
            ("hybrid-validation", json.dumps(manifest)),
        )
        for policy in policy_catalog(root):
            db.execute(
                "INSERT INTO policies(id, experiment_id, artifact, config) VALUES (%s,%s,%s,%s::jsonb) ON CONFLICT (id) DO UPDATE SET artifact=EXCLUDED.artifact, config=EXCLUDED.config",
                (
                    policy["id"],
                    "hybrid-validation",
                    policy["filename"],
                    json.dumps(policy),
                ),
            )
        for index, scenario in enumerate(validation_scenarios(root)):
            db.execute(
                "INSERT INTO scenarios(id, experiment_id, group_id, start_time_s, hours) VALUES (%s,%s,%s,%s,%s) ON CONFLICT (id) DO UPDATE SET hours=EXCLUDED.hours",
                (
                    index,
                    "hybrid-validation",
                    str(scenario.group.iloc[0]),
                    int(scenario.time_s.iloc[0]),
                    len(scenario),
                ),
            )
        for source in (
            "hybrid_metrics",
            "hybrid_pareto",
            "hybrid_curves",
            "action_strategy_metrics",
            "action_strategy_pareto",
        ):
            rows = json.loads(
                pd.read_csv(root / f"{source}.csv").to_json(orient="records")
            )
            for index, row in enumerate(rows):
                db.execute(
                    "INSERT INTO artifact_results(experiment_id,source,row_index,values) VALUES (%s,%s,%s,%s::jsonb) ON CONFLICT (experiment_id,source,row_index) DO UPDATE SET values=EXCLUDED.values",
                    ("hybrid-validation", source, index, json.dumps(row)),
                )


def save_simulation(
    policy_id: str, scenario_id: int, quantile: float, result: dict
) -> int | None:
    if not os.getenv("DATABASE_URL"):
        return None
    with connect() as db:
        run_id = db.execute(
            "INSERT INTO simulations(policy_id, scenario_id, evaluation_quantile, reward_quantile) VALUES (%s,%s,%s,%s) RETURNING id",
            (policy_id, scenario_id, quantile, result["reward_quantile"]),
        ).fetchone()[0]
        for index, row in enumerate(result["trajectory"]):
            db.execute(
                "INSERT INTO trajectories(simulation_id, step, record) VALUES (%s,%s,%s::jsonb)",
                (run_id, index, json.dumps(row)),
            )
        db.execute(
            "INSERT INTO metrics(simulation_id, values) VALUES (%s,%s::jsonb)",
            (run_id, json.dumps(result["metrics"])),
        )
        return run_id


def get_simulation(run_id: int) -> dict | None:
    with connect() as db:
        row = db.execute(
            "SELECT s.policy_id,s.scenario_id,s.evaluation_quantile,s.reward_quantile,m.values FROM simulations s JOIN metrics m ON m.simulation_id=s.id WHERE s.id=%s",
            (run_id,),
        ).fetchone()
        if not row:
            return None
        trajectory = [
            r[0]
            for r in db.execute(
                "SELECT record FROM trajectories WHERE simulation_id=%s ORDER BY step",
                (run_id,),
            )
        ]
        return {
            "id": run_id,
            "policy_id": row[0],
            "scenario_id": row[1],
            "evaluation_quantile": row[2],
            "reward_quantile": row[3],
            "metrics": row[4],
            "trajectory": trajectory,
            "origin": "simulated",
        }


def list_simulations(limit: int = 50) -> list[dict]:
    with connect() as db:
        return [
            {
                "id": row[0],
                "policy_id": row[1],
                "scenario_id": row[2],
                "created_at": row[3].isoformat(),
            }
            for row in db.execute(
                "SELECT id, policy_id, scenario_id, created_at FROM simulations ORDER BY id DESC LIMIT %s",
                (limit,),
            )
        ]
