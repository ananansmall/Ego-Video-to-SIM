"""Check that a failed stage replaces stale success and stops downstream work."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    entry = Path(__file__).resolve().parents[2] / "pipeline" / "video_to_r1.py"
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        video = root / "source.mp4"
        video.touch()  # The stand-in only exercises the process exit path.
        (root / "infer_marker_video.py").write_text("raise SystemExit(17)\n")
        out = root / "run"
        summary = out / ".pipeline" / "summary.json"
        summary.parent.mkdir(parents=True)
        summary.write_text('{"stages":{"ef3r":{"state":"ran"}}}')
        run = subprocess.run(
            [sys.executable, str(entry), "--video", str(video), "--out", str(out),
             "--stages", "ef3r", "physics"],
            env=dict(os.environ, EF3R_ROOT=str(root), EF3R_PY=sys.executable),
        )
        assert run.returncode == 1
        result = json.loads(summary.read_text())
        assert result["failed"] == ["ef3r"]
        assert result["stages"]["ef3r"]["exit_code"] == 17
        assert result["stages"]["physics"]["state"] == "not_run"
        assert not (summary.parent / "ef3r.identity.json").exists()
        package = root / "package"
        package.mkdir()
        (package / "paired_targets.npz").touch()
        (package / "geometry.json").write_text("{}")
        runner = root / "runner.py"
        runner.write_text("raise SystemExit(23)\n")
        fresh = root / "nested" / "pair-only"
        assert not fresh.exists()
        run = subprocess.run([sys.executable, str(entry), "--package", str(package),
                              "--runner", str(runner), "--out", str(fresh), "--stages", "physics"])
        assert run.returncode == 1
        failure = json.loads((fresh / ".pipeline" / "summary.json").read_text())
        assert failure["stages"]["physics"]["exit_code"] == 23
        assert (fresh / "physics.log").is_file()
    print("PASS: failed stages preserve exit codes, skip downstream work and log pair-only runs")


if __name__ == "__main__":
    main()
