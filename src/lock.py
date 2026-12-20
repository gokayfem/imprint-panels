"""Keep the shot independent of the approved version of the control assembly."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "assets" / "panel.lock.json"
ASSETS = (
    "panel.json",
    "tr.json",
    "assets/print.png",
    "assets/print-tr.png",
    "src/panel.glsl",
    "src/art.py",
    "src/outline.py",
)


def contents():
    return {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in ASSETS
    }


def check():
    saved = json.loads(LOCK.read_text())
    changed = [name for name, value in contents().items() if saved.get(name) != value]
    if changed:
        raise RuntimeError(
            "The control assembly changed in "
            + ", ".join(changed)
            + ". Rebuild the print with python src/art.py if needed. Review the revision and record it with python src/lock.py."
        )


if __name__ == "__main__":
    LOCK.write_text(json.dumps(contents(), indent=2) + "\n")
    print("Recorded the artwork and hardware revision in assets/panel.lock.json")
