"""Repository locations for generated graphs and experiment logs."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
GRAPHS_DIR = REPO_ROOT / "thesis" / "graphs"
LOGS_DIR = REPO_ROOT / "logs"
