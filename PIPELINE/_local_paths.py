"""Resolve local experimental data paths without changing analysis settings."""
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = REPO_ROOT / "config.local.json"


def get_data_root():
    if not CONFIG_FILE.is_file():
        raise FileNotFoundError(
            f"Create {CONFIG_FILE} with a data_root field. See README.md."
        )
    config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected a JSON object in {CONFIG_FILE}")
    value = config.get("data_root")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Set data_root in {CONFIG_FILE}")
    root = Path(value).expanduser()
    if not root.is_absolute():
        root = REPO_ROOT / root
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"DATA directory not found: {root}")
    return root


def specimen_dir(name):
    root = get_data_root() / name
    if not root.is_dir():
        raise FileNotFoundError(f"Specimen directory not found: {root}")
    return root


def specimen_root(name):
    # The original pipeline concatenates strings with relative filenames.
    return str(specimen_dir(name)) + "/"
