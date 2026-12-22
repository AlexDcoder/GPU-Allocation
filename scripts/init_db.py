"""Run versioned SQL migrations and import artifact references."""

from pathlib import Path

from llmproj.persistence import import_artifacts, migrate

if __name__ == "__main__":
    migrate()
    import_artifacts(Path("artifacts").resolve())
