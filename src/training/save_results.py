import json
from pathlib import Path


def save_json(data, filename):
    """
    Save Python object as JSON.
    """

    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)

    filepath = reports_dir / filename

    with open(filepath, "w") as f:
        json.dump(data, f, indent=4)

    print(f"Saved -> {filepath}")