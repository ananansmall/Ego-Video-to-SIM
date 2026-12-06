"""Check an exact-pin replay environment using the interpreter that will run it."""
import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def inspect_pins(path):
    packages = {}
    for line in path.read_text().splitlines():
        pin = line.partition("#")[0].strip()
        if not pin:
            continue
        name, expected = pin.split("==")
        try:
            actual = version(name)
        except PackageNotFoundError:
            actual = None
        packages[name] = {"expected": expected, "actual": actual}
    return {
        "python": platform.python_version(),
        "packages": packages,
        "matches": bool(packages) and all(v["actual"] == v["expected"] for v in packages.values()),
    }


if __name__ == "__main__":
    report = inspect_pins(Path(sys.argv[1]))
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["matches"] else 1)
