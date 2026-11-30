import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def output_dir():
    explicit = os.environ.get("R1_OUTPUT_DIR")
    if explicit:
        path = Path(explicit).resolve()
        path.mkdir(parents=True, exist_ok=True)
    else:
        parent = Path(os.environ.get("R1_RUN_ROOT", ROOT / "outputs"))
        parent.mkdir(parents=True, exist_ok=True)
        path = Path(tempfile.mkdtemp(prefix="episode.", dir=parent)).resolve()
    os.environ["R1_OUTPUT_DIR"] = str(path)
    return str(path)
