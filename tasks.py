"""Windows-compatible project tasks executed with uv run invoke."""

import secrets
from pathlib import Path

from invoke import task


@task(name="setup-env")
def setup_env(context):
    """Create the local Compose secret once, preserving an existing .env."""
    del context
    path = Path(__file__).resolve().parent / ".env"
    if path.exists():
        values = dict(
            line.split("=", 1)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line and not line.lstrip().startswith("#") and "=" in line
        )
        if not values.get("POSTGRES_PASSWORD"):
            raise ValueError(
                "Existing .env has no POSTGRES_PASSWORD; set it before using Compose"
            )
        print("Existing .env preserved")
        return
    password = secrets.token_hex(32)
    with path.open("x", encoding="utf-8") as output:
        output.write(f"POSTGRES_PASSWORD={password}\n")
    print("Created .env with a random PostgreSQL password")


@task
def docs(context):
    """Start the local MkDocs server."""
    context.run("mkdocs serve", pty=False)


@task(name="docs-build")
def docs_build(context):
    """Build documentation and fail on warnings."""
    context.run("mkdocs build --strict", pty=False)


@task
def tests(context):
    """Run the Python regression suite."""
    context.run("python -m unittest discover -s tests -v", pty=False)
