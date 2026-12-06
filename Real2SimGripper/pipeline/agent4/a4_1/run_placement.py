"""Run the small A4.1 placement batch serially from the repository root."""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from placement_variant import ROOT, build, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="new batch directory")
    p.add_argument("cases", nargs="+", help="single-placement cases in the public suite")
    p.add_argument("--x-mm", type=float, nargs="+", default=[0., 25., -25.],
                   help="distinct support-local X offsets, including zero as the control")
    screen_mode = p.add_mutually_exclusive_group()
    screen_mode.add_argument("--screen-only", action="store_true", help="measure isolated support trials only")
    screen_mode.add_argument("--screen-support", action="store_true", help="triage unstable release poses before full replay")
    args = p.parse_args()
    suite = json.loads((ROOT / "configs/mobile/mobile_suite.json").read_text())
    if len(set(args.cases)) != len(args.cases) or set(args.cases) - suite["cases"].keys():
        p.error("supply distinct public suite case names")
    if (0. not in args.x_mm or len(set(args.x_mm)) != len(args.x_mm)
            or not all(math.isfinite(dx) for dx in args.x_mm)):
        p.error("--x-mm needs distinct finite offsets including zero")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = ROOT / suite["physics_config"]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    failures = 0
    for case in args.cases:
        evidence = ROOT / "outputs/regression/five-intake-20261202" / case / "episode/evidence"
        for dx in args.x_mm:
            amount = str(abs(dx)).removesuffix(".0")
            name = "zero" if dx == 0 else ("plus" if dx > 0 else "minus") + amount
            work = out / case / name
            work.mkdir(parents=True)
            package, physics = work / "package", work / "physics"
            receipt = dict(case=case, shift_mm=[dx, 0.], revision=revision,
                           config_sha256=digest(config), runner_args=suite["runner_args"])
            phase = "build"
            start = perf_counter()
            try:
                build(case, evidence, [dx, 0.], package)
                receipt["build_seconds"] = perf_counter() - start
                if args.screen_support or args.screen_only:
                    from screen_placement import screen
                    phase = "support_screen"
                    start = perf_counter()
                    result = screen(package, evidence)
                    receipt["support_screen_seconds"] = perf_counter() - start
                    (work / "support_screen.json").write_text(json.dumps(result, indent=2) + "\n")
                    if args.screen_only or not result["passed"]:
                        receipt["status"] = "support_screen_only" if result["passed"] else "filtered_at_support_screen"
                        (work / "timings.json").write_text(json.dumps(receipt, indent=2) + "\n")
                        print(case, name, receipt["status"], flush=True)
                        continue
                for phase, script, options in (
                    ("physics", "replay_multicontact.py", [*suite["runner_args"], "--config", config]),
                    ("audit", "audit_contact_replay.py", []),
                ):
                    start = perf_counter()
                    with (work / (phase + ".log")).open("w") as log:
                        run = subprocess.run([sys.executable, ROOT / "pipeline/agent3/stage2" / script,
                                              package, physics, *options], cwd=ROOT, stdout=log,
                                             stderr=subprocess.STDOUT)
                    receipt[phase + "_seconds"] = perf_counter() - start
                    run.check_returncode()
                expected = json.loads((package / "augmentation.json").read_text())["pair_sha256"]
                verdict = json.loads((physics / "verdict.json").read_text())
                if expected != verdict["loaded_pair_sha256"]:
                    raise ValueError("R1 did not load the derived pair")
                receipt["status"] = "executed_and_audited"
            except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
                failures += 1
                receipt.update(status="execution_error", failed_phase=phase, error=str(exc))
                receipt.setdefault(phase + "_seconds", perf_counter() - start)
            (work / "timings.json").write_text(json.dumps(receipt, indent=2) + "\n")
            print(case, name, receipt["status"], flush=True)
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
