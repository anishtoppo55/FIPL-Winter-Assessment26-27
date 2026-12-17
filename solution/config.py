"""Paths and settings. Secrets come from the environment (or a local .env), never from code."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODULES_DIR = DATA_DIR / "modules"
SCHEMA_DIR = DATA_DIR / "schema"
DEFAULT_TICKETS = DATA_DIR / "tickets" / "past_tickets.json"
INDEX_DIR = ROOT / "index"
INDEX_FILE = INDEX_DIR / "kb_index.json"
RUNS_DIR = ROOT / "runs"

MODULES = ["finance", "inventory", "sales", "procurement", "hr_payroll"]


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env loader: KEY=VALUE lines; existing environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def candidate_name() -> str:
    return os.environ.get("CANDIDATE_NAME", "")
