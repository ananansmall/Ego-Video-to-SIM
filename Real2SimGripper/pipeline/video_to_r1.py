#!/usr/bin/env python3
"""Unified video-to-R1 pipeline entry with identity-keyed resume caching.

Public entry point for the Agent 1, Agent 2 and Agent 3 pipeline:

  ef3r → vidihand2 → ras_map → ras_mainv3 → register → stage0_trace → stage0_render →
  merge_pair → physics → audit → compose → report

Responsibilities:
  - This script generates: EF3R contacts, ViDiHand2 two-hand observations, the RAS map and scene,
    registration, the Stage 0 trace/render, the merged AGILE pair, the physics
    run (through R1_RUNNER / --runner), the composed video and the report.
  - External inputs, waited for and never generated here: the sample config
    (SAMPLE_CONFIG or <out>/sample_config.json), the original retarget pair
    (<out>/retarget or --package), and the AGILE contact-window results
    (<out>/agile_windows.json) whose native AGILE artifacts
    (object_poses.npz / optimized_mano_joints.npz / camera_data.npz) are
    hash-verified by merge_agile_contact_windows.py.

Resume cache
  Every stage records an identity = sha256 over its input identities (source
  video hash, sample-config hash, asset hashes, upstream artifact hashes) plus
  its command arguments.  Cache keys contain no timestamps.  A stage is
  skipped when its identity record matches and its key outputs exist; a run
  directory whose outputs predate this pipeline is skipped like
  run_video_to_r1.sh did (existence-only) but is explicitly marked as having
  no identity record, so it never silently participates in cache matching.
  Producer-code hashes are recorded for audit but do not enter the key: the
  key is input identity only, as specified.  Use --register-cache to admit an
  existing completed output (e.g. a historical run) into the cache index.

Exit codes: 0 nothing failed; 1 a stage command failed; 2 usage; 3 some
requested stages are blocked waiting for external inputs (same semantics as
run_video_to_r1.sh).
"""
import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

PIPELINE_VERSION = 1
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
HAND = HERE / "agent2" / "hand"
STAGE0 = HERE / "agent3" / "stage0"
STAGE1 = HERE / "agent3" / "stage1"
STAGE2 = HERE / "agent3" / "stage2"
DEFAULT_R1_RUNNER = STAGE2 / "replay_multicontact.py"
WEAK_HASH_LIMIT = 512 * 1024 * 1024  # files above this get a size+mtime identity
STAGES = ("ef3r", "vidihand2", "ras_map", "ras_mainv3", "register", "stage0_trace", "stage0_render",
          "merge_pair", "physics", "audit", "compose", "report")
# audit_contact_replay.py writes these next to the physics trace; they belong to
# the audit stage, not to a physics cache entry.
AUDIT_OUTPUTS = ("contact_replay_audit.json", "contact_replay_frames.csv")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def file_identity(path, *, strong=False):
    """Input identity of one file: strong hash, or size+mtime above the limit."""
    path = Path(path)
    size = path.stat().st_size
    if size > WEAK_HASH_LIMIT and not strong:
        return {"kind": "weak", "size": size, "mtime_ns": path.stat().st_mtime_ns}
    return {"kind": "sha256", "sha256": sha256_file(path), "size": size}


def tree_identity(root):
    """Input identity of a directory: sorted relative paths, per-file identities."""
    root = Path(root)
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            files[path.relative_to(root).as_posix()] = file_identity(path)
    return {"files": files}


def identity_key(payload):
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def hash_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def parse_runner_args(argv):
    """Positional package/output paths stay out of the identity; only options enter."""
    options = {}
    tokens = argv
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.startswith("--"):
            name = token[2:]
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                try:
                    value = float(tokens[i + 1])
                except ValueError:
                    value = tokens[i + 1]
                options[name] = value
                i += 2
            else:
                options[name] = True
                i += 1
        else:
            i += 1  # positional package/output handled as filesystem inputs
    return options


def load_config_paths(config_path, repo):
    """Sample config content hash plus hashes of every file path it references."""
    config_path = Path(config_path)
    raw = config_path.read_bytes()
    try:
        config = json.loads(raw)
    except json.JSONDecodeError as error:
        raise SystemExit(f"{config_path}: invalid JSON: {error}")

    def walk(node):
        if isinstance(node, dict):
            for value in node.values():
                yield from walk(value)
        elif isinstance(node, list):
            for value in node:
                yield from walk(value)
        elif isinstance(node, str):
            yield node

    assets = {}
    for text in walk(config):
        candidate = Path(text)
        if not candidate.is_absolute():
            candidate = repo / candidate
        if candidate.is_file() and candidate != config_path.resolve():
            assets[text] = file_identity(candidate)
    return {"config_sha256": hashlib.sha256(raw).hexdigest(), "assets": assets}


def find_physics_trace(physics_dir):
    for name in ("multicontact_trace.npz", "exec_trace.npz"):
        path = Path(physics_dir) / name
        if path.is_file():
            return path
    return None


def loaded_handoff_pair(physics_dir, expected):
    import numpy as np
    trace = physics_dir / "multicontact_trace.npz"
    verdict = physics_dir / "verdict.json"
    try:
        with np.load(trace, allow_pickle=False) as data:
            return (str(data["loaded_pair_sha256"].item()) == expected
                    and json.loads(verdict.read_text()).get("loaded_pair_sha256") == expected)
    except (OSError, ValueError, KeyError, EOFError):
        return False


class Pipeline:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out).resolve()
        self.video = Path(args.video).resolve() if args.video else None
        self.config = self._resolve_config()
        vendor = Path(os.environ.get("R1_EXTERNAL_DIR", REPO / "third_party"))
        self.vidihand_root = Path(os.environ.get("VIDIHAND2_ROOT", vendor / "ViDiHand2")).resolve()
        self.package = Path(args.package).resolve() if args.package else None
        self.source_cameras = args.source_cameras.resolve() if args.source_cameras else None
        self.retarget = (args.retarget_package or self.out / "retarget").resolve()
        self.windows = (args.contact_windows or self.out / "agile_windows.json").resolve()
        self.registered_cameras = (args.registered_cameras.resolve()
                                   if args.registered_cameras else None)
        self.stage0 = (args.handoff_stage0 or self.out / "stage0" / "stage0_trace.npz").resolve()
        self.corridor_policy = None
        if not args.contact_windows_only:
            self.corridor_policy = (args.corridor_policy or
                                    REPO / "configs/mobile/mobile_stage1_corridor.json").resolve()
            if args.corridor_policy and not self.corridor_policy.is_file():
                raise FileNotFoundError(self.corridor_policy)
        self.execution_events = args.execution_events.resolve() if args.execution_events else None
        self.handoff = bool(args.handoff_stage0 or args.retarget_package or args.contact_windows)
        self.runner = Path(args.runner or os.environ.get("R1_RUNNER") or DEFAULT_R1_RUNNER).resolve()
        self.runner_args = shlex.split(args.runner_args or os.environ.get("R1_RUNNER_ARGS", ""))
        camera_track = self.registered_cameras or self.source_cameras
        if args.follow_camera:
            if camera_track is None or self.runner != DEFAULT_R1_RUNNER.resolve():
                raise ValueError("--follow-camera needs an external camera and the standard R1 runner")
            self.runner_args = [arg for arg in self.runner_args if arg != "--no-head-ik"]
        if (camera_track is not None and self.runner == DEFAULT_R1_RUNNER.resolve()
                and "head-camera-track" not in parse_runner_args(self.runner_args)):
            self.runner_args += ["--head-camera-track", str(camera_track)]
            if self.package is not None and not args.follow_camera and "--no-head-ik" not in self.runner_args:
                self.runner_args.append("--no-head-ik")
        self.r1_py = args.r1_py or os.environ.get("R1_PY") or sys.executable
        self.status = {}
        self.hand_checks = {}
        self.checked_hand_inputs = set()
        self.pipeline_dir = self.out / ".pipeline"
        self.hand_source_file = self.pipeline_dir / "agent2_source.json"
        self.hand_reference = args.hand_reference.resolve() if args.hand_reference else None
        self.agent2_run = args.agent2_run.resolve() if args.agent2_run else self.out
        if self.hand_source_file.exists():
            binding = json.loads(self.hand_source_file.read_text())
            if binding.get("reference"):
                pinned = (self.out / binding["reference"]).resolve()
                if self.hand_reference is None:
                    self.hand_reference = pinned
                if not self.hand_reference.is_file() or sha256_file(self.hand_reference) != binding["reference_sha256"]:
                    raise ValueError("Independent hand reference differs from this batch. Use a fresh output directory.")
            if not args.agent2_run:
                self.agent2_run = (self.out / binding["run"]).resolve()
            elif self.agent2_run != (self.out / binding["run"]).resolve():
                raise ValueError("Different Agent 2 source for this batch. Use a fresh output directory.")
        self.cache_index_path = (Path(args.cache_index).resolve() if args.cache_index
                                 else self.pipeline_dir / "cache_index.json")
        self.cache_index = self._load_json(self.cache_index_path, [])

    # ---------- small helpers ----------
    @staticmethod
    def _load_json(path, default):
        try:
            return json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError):
            return default

    def _resolve_config(self):
        if self.args.config:
            return Path(self.args.config).resolve()
        env = os.environ.get("SAMPLE_CONFIG")
        if env:
            return Path(env).resolve()
        candidate = self.out / "sample_config.json"
        return candidate if candidate.is_file() else None

    def _write_log(self, name, text):
        log = self.out / f"{name}.log"
        with log.open("a") as stream:
            stream.write(text)
        return log

    def _run(self, name, argv, cwd=None, env=None, shell=False):
        """Run one stage command, tee its output, and record a nonzero exit."""
        self.out.mkdir(parents=True, exist_ok=True)
        log_path = self.out / f"{name}.log"
        with log_path.open("a") as log:
            log.write(f"$ {' '.join(argv) if not shell else argv}\n")
            log.flush()
            process = subprocess.Popen(argv if not shell else argv, cwd=cwd, env=env,
                                       shell=shell, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                log.write(line)
                print(f"[{name}] {line}", end="")
            code = process.wait()
        if code == 3 and name.startswith("check_"):
            print(f"[{name}] BLOCKED: required artifact unavailable")
        elif code != 0:
            self.status[name] = {"state": "failed", "exit_code": code, "log": str(log_path)}
            tail = "\n".join(log_path.read_text().splitlines()[-30:])
            print(f"stage '{name}' failed with exit code {code}; log tail:\n{tail}", file=sys.stderr)
        return code

    def _identity_file(self, stage):
        return self.pipeline_dir / f"{stage}.identity.json"

    def _record_outputs(self, paths):
        outputs = {}
        for path in paths:
            path = Path(path)
            if path.is_file():
                outputs[path.name] = file_identity(path, strong=path.name in ("inference_output.pt", "ras_raw.npz"))
            elif path.is_dir():
                outputs[path.name + "/"] = tree_identity(path)
        return outputs

    def _existing_identity(self, stage, identity):
        record = self._load_json(self._identity_file(stage), None)
        return bool(record and record.get("identity") == identity)

    def _write_identity(self, stage, plan, identity, outputs, note):
        record = {"stage": stage, "pipeline_version": PIPELINE_VERSION, "identity": identity,
                  "inputs": plan["identity_payload"]["inputs"], "args": plan["identity_payload"]["args"],
                  "code": plan["code"], "outputs": outputs, "note": note}
        self.pipeline_dir.mkdir(parents=True, exist_ok=True)
        self._identity_file(stage).write_text(json.dumps(record, indent=2) + "\n")
        return record

    def _lookup_cache(self, stage, identity):
        for entry in self.cache_index:
            if entry.get("stage") == stage and entry.get("identity") == identity:
                return entry
        return None

    def _restore_from_cache(self, stage, entry):
        source = Path(entry["source_dir"])
        missing = [rel for rel in entry.get("files", {}) if not (source / rel).is_file()]
        if missing:
            return False, f"cache entry files missing from {source}: {missing[:5]}"
        for rel, recorded in entry.get("files", {}).items():
            strong_output = (stage, rel) in (("ef3r", "inference_output.pt"), ("ras_map", "ras_raw.npz"))
            if strong_output and recorded.get("kind") != "sha256":
                return False, f"{stage} cache is missing its output SHA-256"
            current = file_identity(source / rel, strong=strong_output)
            if recorded.get("kind") == "sha256" and current.get("sha256") != recorded.get("sha256"):
                return False, f"cache entry file changed: {rel}"
        target = self.out / {"register": "registration", "ras_mainv3": "ras"}.get(stage, stage)
        target.mkdir(parents=True, exist_ok=True)
        import shutil
        for rel in entry.get("files", {}):
            destination = target / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / rel, destination)
        plan = self._stage_identity(stage)
        if plan is None:
            return False, "cache entry inputs no longer computable"
        if stage in ("ef3r", "vidihand2", "ras_map", "ras_mainv3", "register"):
            if not all(path.is_file() for path in plan["key_outputs"]):
                return False, "cache entry did not restore the required outputs"
            output_identities = self._record_outputs(plan["key_outputs"])
        else:
            output_identities = entry.get("output_identities", {})
        self._write_identity(stage, plan, identity_key(plan["identity_payload"]),
                             output_identities,
                             f"restored from {entry['source_dir']} (cache hit, no recompute)")
        return True, f"restored {len(entry.get('files', {}))} files from {source}"

    def _multicontact_render_inputs(self):
        package = self.package or self.out / "pair"
        trace = self.out / "physics" / "multicontact_trace.npz"
        if not trace.is_file() or not (package / "geometry.json").is_file() \
                or not (package / "paired_targets.npz").is_file():
            return None
        manifest = package / "agile_pair_manifest.json"
        stage0 = None
        if self.stage0.is_file():
            stage0 = self.stage0
        return package, trace, stage0

    # ---------- stage definitions ----------
    def _stage_identity(self, stage):
        """Return {"identity_payload", "code", "key_outputs"} or None if blocked.

        identity_payload = {"stage", "inputs", "args"}: the cache key is input
        identity (video/config/asset hashes) plus command arguments only.  The
        producer code hashes are recorded in "code" for audit, outside the key.
        """
        def plan(stage, inputs, args, producer, key_outputs):
            code = {"producer": file_identity(producer) if Path(producer).is_file()
                    else {"path": str(producer), "missing": True}}
            return {"identity_payload": {"stage": stage, "inputs": inputs, "args": args},
                    "code": code, "key_outputs": key_outputs}

        if stage == "ef3r":
            if self.video is None:
                return None
            root = os.environ.get("EF3R_ROOT")
            if not root:
                return None
            checkpoint = Path(root) / "checkpoints" / "EgoFound3R.pt"
            return plan(stage,
                        {"video": file_identity(self.video, strong=True),
                         "checkpoint": file_identity(checkpoint) if checkpoint.is_file()
                         else {"path": str(checkpoint), "missing": True}},
                        {"device": "cuda", "gpu": os.environ.get("EF3R_GPU", os.environ.get("CUDA_VISIBLE_DEVICES", "0"))},
                        Path(root) / "infer_marker_video.py",
                        [self.out / "ef3r" / "inference_output.pt"])
        if stage == "vidihand2":
            ef3r = self.out / "ef3r" / "inference_output.pt"
            adapter = HAND / "run_vidihand2.py"
            files = [self.vidihand_root / name for name in (
                "vidihand_v2/inference.py", "vidihand_v2/config.yaml", "utils/io.py", "utils/mano.py",
                "checkpoints/vidihand_v2/vdm.safetensors", "checkpoints/vidihand_v2/projector.safetensors",
                "checkpoints/mano/MANO_RIGHT.pkl")]
            if self.video is None or not ef3r.is_file() or not all(path.is_file() for path in files):
                return None
            inputs = {"video": file_identity(self.video), "ef3r": file_identity(ef3r),
                      "adapter": file_identity(adapter),
                      "source_video_check": file_identity(HAND / "source_video.py")}
            inputs.update({str(path.relative_to(self.vidihand_root)): file_identity(path) for path in files})
            return plan(stage, inputs, {"fit_mano": False}, adapter,
                        [self.out / stage / name for name in (
                            "prediction.npz", "hand_observations.npz", "inference_summary.json")])
        if stage == "ras_map":
            if self.video is None:
                return None
            required = ("RAS_ROOT", "RAS_MAP_SCRIPT", "RAS_CHECKPOINT")
            if any(not os.environ.get(name) for name in required):
                return None
            return plan(stage,
                        {"video": file_identity(self.video, strong=True),
                         "checkpoint": file_identity(os.environ["RAS_CHECKPOINT"])},
                        {"max_frames": int(os.environ.get("RAS_MAX_FRAMES", "50"))},
                        Path(os.environ["RAS_MAP_SCRIPT"]),
                        [self.out / "ras_map" / "ras_raw.npz"])
        if stage == "ras_mainv3":
            if self.video is None:
                return None
            required = ("RAS_ROOT", "RAS_VLM", "RAS_CHECKPOINT")
            if any(not os.environ.get(name) for name in required):
                return None
            inputs = {"video": file_identity(self.video, strong=True),
                      "checkpoint": file_identity(os.environ["RAS_CHECKPOINT"]),
                      "vlm": (tree_identity(os.environ["RAS_VLM"]) if Path(os.environ["RAS_VLM"]).is_dir()
                              else file_identity(os.environ["RAS_VLM"]))}
            raw_map = self.out / "ras_map" / "ras_raw.npz"
            if raw_map.is_file():
                inputs["raw_map"] = file_identity(raw_map)
            if os.environ.get("RAS_CATEGORIES"):
                inputs["categories"] = file_identity(os.environ["RAS_CATEGORIES"])
            return plan(stage, inputs,
                        {"vggt_model": "vggt_omega",
                         "max_frames": int(os.environ.get("RAS_MAX_FRAMES", "50"))},
                        Path(os.environ["RAS_ROOT"]) / "mainv3.py",
                        [self.out / "ras" / "final_scene.glb",
                         self.out / "ras" / "coordinate_alignment.json"])
        if stage == "register":
            if self.video is None:
                return None
            ef3r_out = self.out / "ef3r" / "inference_output.pt"
            ras_map = self.out / "ras_map" / "ras_raw.npz"
            alignment = self.out / "ras" / "coordinate_alignment.json"
            if not (ef3r_out.is_file() and ras_map.is_file() and alignment.is_file()):
                return None
            adapter = HAND / "register_video_observations.py"
            inputs = {"video": file_identity(self.video), "ef3r": file_identity(ef3r_out),
                      "ras_map": file_identity(ras_map), "ras_alignment": file_identity(alignment),
                      "adapter": file_identity(adapter),
                      "source_video_check": file_identity(HAND / "source_video.py")}
            if self.args.hand_source == "vidihand2":
                observations = self.out / "vidihand2" / "hand_observations.npz"
                if not observations.is_file():
                    return None
                inputs["hand_observations"] = file_identity(observations)
            return plan(stage, inputs,
                        {"max_heldout_mm": 50., "max_heldout_deg": 8., "hand_source": self.args.hand_source},
                        adapter,
                        [self.out / "registration" / name for name in (
                            "registration.json", "registered_hands.npz", "registered_cameras.npz")])
        if stage == "stage0_trace":
            if self.config is None or not self.config.is_file():
                return None
            inputs = {"config": load_config_paths(self.config, REPO)}
            outputs = [self.out / "stage0" / "stage0_trace.npz"]
            settings = json.loads(self.config.read_text())
            scale = settings.get("scene_scale")
            if scale or settings.get("source_cameras"):
                inputs["spatial_contract"] = file_identity(STAGE0 / "stage0_spatial.py")
            if scale:
                inputs["geometry_assets"] = tree_identity(REPO / scale["asset_package"])
                outputs.append(self.out / "stage0" / "spatial_assets" / "geometry.json")
            return plan(stage, inputs, {}, STAGE0 / "stage0_trace.py", outputs)
        if stage == "stage0_render":
            trace = self.stage0
            if self.video is None or self.config is None or not trace.is_file():
                return None
            return plan(stage,
                        {"video": file_identity(self.video),
                         "config": load_config_paths(self.config, REPO),
                         "trace": file_identity(trace)},
                        {}, STAGE0 / "stage0_render.py",
                        [self.out / "stage0" / "render" / "stage0_replay.mp4"])
        if stage == "merge_pair":
            retarget, windows = self.retarget, self.windows
            if not windows.is_file() or not (retarget / "paired_targets.npz").is_file():
                return None
            metadata = json.loads(windows.read_text())
            correction_ids = {}
            outputs = ["paired_targets.npz"]
            if self.handoff:
                outputs += ["agile_pair_manifest.json", "handoff_frames.csv"]
            if self.execution_events:
                if not self.execution_events.is_file():
                    return None
                correction_ids["execution_events"] = file_identity(self.execution_events)
                correction_ids["execution_builder"] = file_identity(STAGE1 / "execution_handoff.py")
                correction_ids["execution_preflight"] = file_identity(STAGE0 / "stage0_render.py")
                correction_ids["execution_ik"] = file_identity(STAGE2 / "large_range_track.py")
                outputs += ["execution_seed.npz", "execution_seed_source.csv"]
            if self.handoff:
                if self.video is None or not self.stage0.is_file():
                    return None
                correction_ids['stage0'] = file_identity(self.stage0)
                correction_ids['source_video'] = file_identity(self.video)
                evidence = metadata.get('world_registration_evidence')
                if evidence and (windows.parent / evidence).is_file():
                    correction_ids['world_registration'] = file_identity(windows.parent / evidence)
            if self.corridor_policy is not None and self.corridor_policy.is_file():
                correction_ids['corridor_policy'] = file_identity(self.corridor_policy)
            for entry in metadata.get("windows", []):
                for field in ("correction", "native_aligned"):
                    rel = entry.get(field)
                    if not rel:
                        continue
                    path = (windows.parent / rel).resolve()
                    correction_ids[rel] = (tree_identity(path) if path.is_dir()
                                           else file_identity(path) if path.is_file()
                                           else {"missing": True})
            return plan(stage,
                        {"retarget": tree_identity(retarget),
                         "windows_json": file_identity(windows),
                         "windows_refs": correction_ids},
                        {}, STAGE1 / "merge_agile_contact_windows.py",
                        [self.out / "pair" / name for name in outputs])
        if stage == "physics":
            package = self.package if self.package is not None else self.out / "pair"
            if not (package / "paired_targets.npz").is_file() or not self.runner.is_file():
                return None
            inputs = {"package": tree_identity(package)}
            opts = parse_runner_args(self.runner_args)
            for key in ("config", "head-camera-track"):
                if isinstance(opts.get(key), str):
                    inputs[key] = file_identity(REPO / opts[key])
            if opts.get("pink-acquire-ik"):
                inputs["pink_worker"] = file_identity(STAGE2 / "pink_acquire.py")
                inputs["runner_code"] = file_identity(self.runner)
                inputs["full_body_solver"] = file_identity(STAGE2 / "large_range_track.py")
                inputs["head_reference_code"] = file_identity(STAGE0 / "stage0_spatial.py")
            physics_outputs = [self.out / "physics" / "verdict.json"]
            if "head-camera-track" in opts and self.runner == DEFAULT_R1_RUNNER.resolve():
                inputs["head_reference_code"] = file_identity(STAGE0 / "stage0_spatial.py")
                inputs["full_body_solver"] = file_identity(STAGE2 / "large_range_track.py")
                inputs["runner_code"] = file_identity(self.runner)
                physics_outputs.append(self.out / "physics" / "multicontact_trace.npz")
            if opts.get("record-issued-drives") and self.runner == DEFAULT_R1_RUNNER.resolve():
                inputs["runner_code"] = file_identity(self.runner)
                trace_output = self.out / "physics" / "multicontact_trace.npz"
                if trace_output not in physics_outputs:
                    physics_outputs.append(trace_output)
            return plan(stage, inputs, {"runner_options": opts}, self.runner, physics_outputs)
        if stage == "audit":
            package = self.package if self.package is not None else self.out / "pair"
            if not (package / "paired_targets.npz").is_file() \
                    or not (self.out / "physics" / "verdict.json").is_file():
                return None
            inputs = {"package": tree_identity(package),
                      "physics_verdict": file_identity(self.out / "physics" / "verdict.json")}
            trace = find_physics_trace(self.out / "physics")
            if trace:
                inputs["physics_trace"] = file_identity(trace)
            return plan(stage, inputs, {}, STAGE2 / "audit_contact_replay.py",
                        [self.out / "physics" / "contact_replay_audit.json"])
        if stage == "compose":
            if self.video is None:
                return None
            render_inputs = self._multicontact_render_inputs()
            if render_inputs is not None:
                package, trace, stage0 = render_inputs
                inputs = {"video": file_identity(self.video), "package": tree_identity(package),
                          "trace": file_identity(trace)}
                if stage0 is not None:
                    inputs["stage0"] = file_identity(stage0)
                outputs = ["four_views.mp4", "source_and_sim.mp4", "robot_head.mp4",
                           "robot_wrist.mp4", "camera_poses.npz"]
                if self.source_cameras is not None:
                    inputs["source_cameras"] = file_identity(self.source_cameras)
                if self.registered_cameras is not None or self.source_cameras is not None:
                    inputs["spatial_contract"] = file_identity(STAGE0 / "stage0_spatial.py")
                    outputs.append("camera_heading.csv")
                if self.registered_cameras is not None:
                    inputs["registered_cameras"] = file_identity(self.registered_cameras)
                    outputs += ["source_camera_sim.mp4", "source_camera_sync.mp4", "camera_follow.mp4",
                                "source_camera_sim_frames.csv"]
                verdict = self.out / "physics" / "verdict.json"
                if verdict.is_file():
                    inputs["verdict"] = file_identity(verdict)
                inputs["renderer_code"] = file_identity(STAGE2 / "render_multicontact.py")
                return plan(stage, inputs, {"head_camera": "zed_link", "wrist_camera": "right_realsense_link"},
                            STAGE2 / "render_multicontact.py",
                            [self.out / "physics" / name for name in outputs])
            if self.source_cameras is not None:
                return None
            four_views = self.out / "physics" / "four_views.mp4"
            if not four_views.is_file():
                return None
            trace = find_physics_trace(self.out / "physics")
            inputs = {"video": file_identity(self.video), "four_views": file_identity(four_views)}
            if trace:
                inputs["trace"] = file_identity(trace)
            return plan(stage, inputs, {"trace_mode": bool(trace)},
                        STAGE2 / "render_source_and_sim.py",
                        [self.out / "physics" / "source_and_sim.mp4"])
        if stage == "report":
            pair = (self.package / "paired_targets.npz" if self.package is not None
                    else self.out / "pair" / "paired_targets.npz")
            if not pair.is_file() or find_physics_trace(self.out / "physics") is None:
                return None
            inputs = {"pair": file_identity(pair),
                      "trace": file_identity(find_physics_trace(self.out / "physics"))}
            stage0_trace = self.stage0
            if stage0_trace.is_file():
                inputs["stage0_trace"] = file_identity(stage0_trace)
            csv = self.out / "stage0" / "render" / "stage0_frame_errors.csv"
            if csv.is_file():
                inputs["stage0_csv"] = file_identity(csv)
            ik = self.out / "physics" / "ik_plan.npz"
            if ik.is_file():
                inputs["ik"] = file_identity(ik)
            return plan(stage, inputs, {}, STAGE2 / "unified_trajectory_report.py",
                        [self.out / "report" / "metrics.json"])
        raise ValueError(f"unknown stage {stage}")

    def _blocked_reason(self, stage):
        if stage in ("ef3r", "vidihand2", "ras_map", "ras_mainv3", "register", "compose", "stage0_render") and self.video is None:
            return "no --video given"
        env_requirements = {"ef3r": ("EF3R_ROOT", "EF3R_PY"), "ras_map": ("RAS_ROOT", "RAS_PY", "RAS_MAP_SCRIPT", "RAS_CHECKPOINT"),
                            "ras_mainv3": ("RAS_ROOT", "RAS_PY", "RAS_VLM")}
        if stage in env_requirements:
            missing = [name for name in env_requirements[stage] if not os.environ.get(name)]
            if missing:
                return f"waiting for environment: {', '.join(missing)}"
            if stage == "ras_mainv3" and not (Path(os.environ["RAS_ROOT"]) / "mainv3.py").is_file():
                return f"{os.environ['RAS_ROOT']}: no mainv3.py (ReplicateAnyScene submodule not initialised)"
        if stage == "vidihand2":
            if not (self.out / "ef3r" / "inference_output.pt").is_file():
                return "waiting for same-video EgoFound3R inference_output.pt"
            return f"waiting for ViDiHand2 source and V2 checkpoints at {self.vidihand_root}"
        if stage == "register":
            return "waiting for EgoFound3R, RAS alignment and the selected hand observations"
        if stage == "stage0_trace" and self.config is None:
            return (f"waiting for the sample input configuration at {self.out / 'sample_config.json'} "
                    "(frames, object, supports, stance, grasp); pass --config or SAMPLE_CONFIG")
        if stage == "merge_pair":
            if self.handoff and (self.video is None or not self.stage0.is_file()):
                return f"waiting for source video and frozen Stage 0 at {self.stage0}"
            if not self.windows.is_file():
                return "waiting for registered object tracks and native AGILE contact-window results (agile_windows.json)"
            return "waiting for the original retarget pair (retarget/paired_targets.npz)"
        if stage == "physics":
            if not ((self.package or self.out / "pair") / "paired_targets.npz").is_file():
                return ("waiting for the retarget pair; pass --package or provide "
                        "retarget/ + agile_windows.json for the merge_pair stage")
            return f"physics runner does not exist: {self.runner}"
        if stage == "audit":
            return "physics stage has no verdict.json yet"
        if stage == "compose":
            if self.source_cameras is not None:
                return "source cameras require the multicontact physics trace and its pair"
            return "physics stage produced no four_views.mp4"
        if stage == "report":
            return "physics stage has no trace yet (or no pair for the timeline)"
        return "required inputs are unavailable"

    def _stage_command(self, stage):
        env = dict(os.environ)
        env["R1_OUTPUT_DIR"] = str(self.out)
        env.update(PYTHONUNBUFFERED="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        # Same frozen-map export as run_video_to_r1.sh: RAS-side helpers read
        # $RAS_FROZEN_MAP to reuse the cached ras_raw.npz.
        env["RAS_FROZEN_MAP"] = str(self.out / "ras_map" / "ras_raw.npz")
        if stage == "ef3r":
            env.update(CUDA_VISIBLE_DEVICES=env.get("EF3R_GPU", env.get("CUDA_VISIBLE_DEVICES", "0")))
            return [os.environ["EF3R_PY"], "infer_marker_video.py", "--video-path", str(self.video),
                    "--output-dir", str(self.out / "ef3r"), "--device", "cuda",
                    "--checkpoint", str(Path(os.environ["EF3R_ROOT"]) / "checkpoints" / "EgoFound3R.pt")], \
                   os.environ["EF3R_ROOT"], env, False
        if stage == "vidihand2":
            env["PYTHONPATH"] = str(self.vidihand_root)
            if "VIDIHAND2_GPU" in env:
                env["CUDA_VISIBLE_DEVICES"] = env["VIDIHAND2_GPU"]
            env["HF_HUB_OFFLINE"] = "1"
            return [os.environ.get("VIDIHAND2_PY", self.r1_py), str(HAND / "run_vidihand2.py"),
                    "--video", str(self.video), "--ef3r", str(self.out / "ef3r" / "inference_output.pt"),
                    "--out", str(self.out / stage)], str(self.vidihand_root), env, False
        if stage == "ras_map":
            ras_root = os.environ["RAS_ROOT"]
            env.update(CUDA_VISIBLE_DEVICES=env.get("RAS_GPU", env.get("CUDA_VISIBLE_DEVICES", "0")),
                       PYTHONPATH=ras_root + (":" + env["RAS_PYTHONPATH"] if env.get("RAS_PYTHONPATH") else ""))
            return [os.environ["RAS_PY"], os.environ["RAS_MAP_SCRIPT"], "--video", str(self.video),
                    "--checkpoint", os.environ["RAS_CHECKPOINT"], "--output", str(self.out / "ras_map"),
                    "--max-frames", env.get("RAS_MAX_FRAMES", "50")], ras_root, env, False
        if stage == "ras_mainv3":
            ras_root = os.environ["RAS_ROOT"]
            prefix = subprocess.check_output(
                [os.environ["RAS_PY"], "-c", "import sys; print(sys.prefix)"], text=True).strip()
            env["CONDA_PREFIX"] = prefix
            env["PATH"] = str(Path(prefix) / "bin") + os.pathsep + env.get("PATH", "")
            if (Path(prefix) / "bin" / "nvcc").is_file():
                env.setdefault("CUDA_HOME", prefix)
            if env.get("CUDA_HOME"):
                cuda_home = Path(env["CUDA_HOME"])
                target = cuda_home / "targets" / "x86_64-linux"
                for key, paths in (
                    ("CPATH", [cuda_home / "include", target / "include"]),
                    ("LIBRARY_PATH", [cuda_home / "lib", target / "lib"]),
                ):
                    entries = [str(path) for path in paths if path.is_dir()]
                    if env.get(key):
                        entries.append(env[key])
                    if entries:
                        env[key] = os.pathsep.join(entries)
            env.update(CUDA_VISIBLE_DEVICES=env.get("RAS_GPU", env.get("CUDA_VISIBLE_DEVICES", "0")),
                       PYTHONPATH=ras_root + (":" + env["RAS_PYTHONPATH"] if env.get("RAS_PYTHONPATH") else ""))
            argv = [os.environ["RAS_PY"], "mainv3.py", "--input_video", str(self.video),
                    "--output_path", str(self.out / "ras"), "--vggt_model", "vggt_omega",
                    "--max_frames", env.get("RAS_MAX_FRAMES", "50"),
                    "--vlm_checkpoint", os.environ["RAS_VLM"]]
            if env.get("RAS_CATEGORIES"):
                argv += ["--category_path", str(Path(env["RAS_CATEGORIES"]).resolve())]
            return argv, ras_root, env, False
        if stage == "register":
            argv = [self.r1_py, str(HAND / "register_video_observations.py"),
                    "--video", str(self.video), "--ef3r", str(self.out / "ef3r" / "inference_output.pt"),
                    "--ras-map", str(self.out / "ras_map" / "ras_raw.npz"),
                    "--ras-alignment", str(self.out / "ras" / "coordinate_alignment.json"),
                    "--out", str(self.out / "registration")]
            if self.args.hand_source == "vidihand2":
                argv += ["--hand-observations", str(self.out / "vidihand2" / "hand_observations.npz")]
            return argv, str(REPO), env, False
        if stage == "stage0_trace":
            return [self.r1_py, str(STAGE0 / "stage0_trace.py"), "--config", str(self.config),
                    "--out", str(self.out / "stage0")], str(REPO), env, False
        if stage == "stage0_render":
            argv = [self.r1_py, str(STAGE0 / "stage0_render.py"),
                    "--trace", str(self.stage0),
                    "--video", str(self.video), "--config", str(self.config),
                    "--out", str(self.out / "stage0" / "render")]
            spatial = self.stage0.parent / "spatial_assets"
            if spatial.is_dir():
                argv += ["--package", str(spatial)]
            return argv, str(REPO), env, False
        if stage == "merge_pair":
            argv = [self.r1_py, str(STAGE1 / "merge_agile_contact_windows.py"),
                    str(self.retarget), str(self.windows), str(self.out / "pair")] + (
                        ["--stage0", str(self.stage0), "--video", str(self.video)] if self.handoff else [])
            if self.execution_events:
                argv += ["--execution-events", str(self.execution_events)]
            if (self.handoff or self.windows.name != "agile_windows.json") \
                    and self.corridor_policy is not None and self.corridor_policy.is_file():
                argv += ["--corridor-policy", str(self.corridor_policy)]
            return argv, str(REPO), env, False
        if stage == "physics":
            return [self.r1_py, str(self.runner), str(self.package or self.out / "pair"),
                    str(self.out / "physics")] + self.runner_args, str(REPO), env, False
        if stage == "audit":
            return [self.r1_py, str(STAGE2 / "audit_contact_replay.py"),
                    str(self.package or self.out / "pair"), str(self.out / "physics")], str(REPO), env, False
        if stage == "compose":
            render_inputs = self._multicontact_render_inputs()
            if render_inputs is not None:
                package, _, stage0 = render_inputs
                argv = [self.r1_py, str(STAGE2 / "render_multicontact.py"),
                        str(package), str(self.out / "physics"), "--source", str(self.video)]
                if stage0 is not None:
                    argv += ["--stage0", str(stage0)]
                if self.registered_cameras is not None:
                    argv += ["--registered-cameras", str(self.registered_cameras)]
                elif self.source_cameras is not None:
                    argv += ["--source-cameras", str(self.source_cameras)]
                return argv, str(REPO), env, False
            argv = [self.r1_py, str(STAGE2 / "render_source_and_sim.py"), "--source", str(self.video),
                    "--sim", str(self.out / "physics" / "four_views.mp4"),
                    "--out", str(self.out / "physics" / "source_and_sim.mp4")]
            trace = find_physics_trace(self.out / "physics")
            if trace:
                # Frame-matched composition: the replay starts at its own source
                # frame (e.g. ep4 at F531), so compose must follow the trace clock
                # instead of defaulting to source frame 0.
                argv += ["--trace", str(trace)]
            return argv, str(REPO), env, False
        if stage == "report":
            argv = [self.r1_py, str(STAGE2 / "unified_trajectory_report.py"),
                    "--pair", str(self.package / "paired_targets.npz" if self.package is not None
                                  else self.out / "pair" / "paired_targets.npz"),
                    "--physics", str(self.out / "physics"), "--out", str(self.out / "report")]
            if self.stage0.is_file():
                argv += ["--stage0-trace", str(self.stage0)]
            if (self.out / "stage0" / "render" / "stage0_frame_errors.csv").is_file():
                argv += ["--stage0-csv", str(self.out / "stage0" / "render" / "stage0_frame_errors.csv")]
            if (self.out / "physics" / "ik_plan.npz").is_file():
                argv += ["--ik", str(self.out / "physics" / "ik_plan.npz")]
            return argv, str(REPO), env, False
        raise ValueError(f"unknown stage {stage}")

    # ---------- execution ----------
    def check_source_video(self):
        """Same contract as run_video_to_r1.sh: a run directory belongs to one video."""
        if self.video is None:
            return
        current_hash = f"{sha256_file(self.video)}  {self.video}\n"
        marker = self.out / "source.sha256"
        if marker.is_file() and marker.read_text().partition("  ")[0] != current_hash.partition("  ")[0]:
            raise SystemExit("The run directory already belongs to another source video")
        self.out.mkdir(parents=True, exist_ok=True)
        marker.write_text(current_hash)

    def register_cache(self):
        """--register-cache stage=dir: admit an existing output into the cache index."""
        import shutil
        for spec in self.args.register_cache or []:
            stage, _, produced = spec.partition("=")
            if stage not in STAGES or not produced:
                raise SystemExit(f"--register-cache expects stage=directory, got {spec!r}")
            plan = self._stage_identity(stage)
            if plan is None:
                raise SystemExit(f"--register-cache {spec}: stage inputs are not available/complete")
            identity = identity_key(plan["identity_payload"])
            produced_dir = Path(produced).resolve()
            if stage in ("ef3r", "vidihand2", "ras_map", "ras_mainv3", "register"):
                receipt = self._load_json(produced_dir.parent / ".pipeline" / f"{stage}.identity.json", {})
                outputs = [produced_dir / path.name for path in plan["key_outputs"]]
                if (receipt.get("identity") != identity or not all(path.is_file() for path in outputs)
                        or receipt.get("outputs") != self._record_outputs(outputs)):
                    raise SystemExit(f"--register-cache {spec}: outputs or stage identity do not match")
            files = {p.relative_to(produced_dir).as_posix(): file_identity(p, strong=(stage, p.name) in (("ef3r", "inference_output.pt"), ("ras_map", "ras_raw.npz")))
                     for p in sorted(produced_dir.rglob("*")) if p.is_file()}
            if stage == "physics":
                files = {rel: recorded for rel, recorded in files.items()
                         if Path(rel).name not in AUDIT_OUTPUTS}
            entry = {"stage": stage, "identity": identity, "source_dir": str(produced_dir),
                     "files": files, "output_identities": self._record_outputs([produced_dir]),
                     "producer_code_at_registration": plan["code"],
                     "provenance": {"registered_by": "run_pipeline.py --register-cache",
                                    "pipeline_version": PIPELINE_VERSION}}
            self.cache_index = [e for e in self.cache_index
                                if not (e.get("stage") == stage and e.get("identity") == identity)]
            self.cache_index.append(entry)
            self.cache_index_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_index_path.write_text(json.dumps(self.cache_index, indent=2) + "\n")
            self.status[f"register_cache:{stage}"] = {
                "state": "registered", "identity": identity, "source_dir": str(produced_dir),
                "files": len(files), "cache_index": str(self.cache_index_path)}
            print(f"[cache] registered {stage} identity {identity[:16]}… from {produced_dir} "
                  f"({len(files)} files)")

    def _audit_hands(self, checkpoint, stage):
        """A producer, a restored cache and a directly selected consumer share one receipt."""
        hand_run = self.out if stage in ("ef3r", "vidihand2", "register") else self.agent2_run
        trace = self.out / "stage0/stage0_trace.npz" if stage == "stage0_trace" else self.stage0
        check_key = (hand_run, checkpoint, trace if checkpoint in ("stage0", "windows") else None)
        if check_key in self.checked_hand_inputs:
            return True
        out = self.pipeline_dir / "hand_checks"
        command = [os.environ.get("EF3R_PY") or self.r1_py, str(HAND / "handoff_checks.py"),
                   "--stage", checkpoint, "--run", str(hand_run), "--video", str(self.video),
                   "--hand-source", self.args.hand_source, "--report-dir", str(out)]
        if self.hand_reference is not None:
            command += ["--reference", str(self.hand_reference)]
        if checkpoint in ("stage0", "windows"):
            command += ["--trace", str(trace)]
        if checkpoint == "windows" or (checkpoint == "stage0" and self.windows.is_file()):
            command += ["--windows", str(self.windows)]
        receipt = out / (checkpoint + ".json")
        receipt.unlink(missing_ok=True)
        try:
            code = self._run("check_" + checkpoint, command)
        except OSError as exc:
            self.status[stage] = {"state": "failed", "checkpoint": checkpoint, "reason": str(exc)}
            return False
        report = self._load_json(receipt, {})
        if receipt.is_file():
            self.hand_checks[checkpoint] = str(receipt)
        if code or report.get("status") != "passed":
            self.status.pop("check_" + checkpoint, None)
            self.status[stage] = {"state": "blocked" if report.get("status") == "blocked" else "failed",
                                  "checkpoint": report.get("first_failed_stage", checkpoint),
                                  "reason": report.get("reason", f"hand check exited {code}")}
            return False
        self.checked_hand_inputs.add(check_key)
        return True

    def run(self):
        prior_merge = self._load_json(self._identity_file("merge_pair"), {})
        bound_hands = (self.hand_source_file.exists() or self.hand_reference is not None or self.args.agent2_run is not None
                       or any((self.agent2_run / name).is_dir() for name in ("ef3r", "vidihand2", "registration"))
                       or bool({"register", "vidihand2", "ef3r"} & set(self.args.stages or STAGES)))
        if not bound_hands and not self.handoff and "stage0" in prior_merge.get("inputs", {}).get("windows_refs", {}):
            raise SystemExit("This run contains a Stage 0 handoff; supply its inputs or use a fresh directory")
        self.check_source_video()
        if bound_hands:
            self.pipeline_dir.mkdir(parents=True, exist_ok=True)
            binding = {"run": os.path.relpath(self.agent2_run, self.out)}
            if self.hand_reference is not None:
                binding.update(reference=os.path.relpath(self.hand_reference, self.out),
                               reference_sha256=sha256_file(self.hand_reference))
            self.hand_source_file.write_text(json.dumps(binding) + "\n")
        selected = [s for s in STAGES if not self.args.stages or s in self.args.stages]
        if self.args.hand_source == "egofound3r":
            selected = [s for s in selected if s != "vidihand2"]
        unknown = set(self.args.stages or []) - set(STAGES)
        if unknown:
            raise SystemExit(f"unknown stages: {sorted(unknown)}; known: {STAGES}")
        raw_stages = {"ef3r": "contacts", "vidihand2": "observation", "register": "registration"}
        downstream = ("merge_pair", "physics", "audit", "compose", "report")
        for stage in selected:
            if bound_hands and stage in downstream:
                self.handoff = True
                if stage != "merge_pair" and self.package is not None and self.package != self.out / "pair":
                    self.status[stage] = {"state": "failed", "reason": "original-video execution must use the newly checked pair in this run"}
                    break
            if stage in ("stage0_trace", "stage0_render", *downstream) and bound_hands:
                if self.video is None:
                    self.status[stage] = {"state": "blocked", "reason": "original-video handoff requires --video"}
                    continue
                if self.status.get("register", {}).get("state") == "blocked":
                    self.status[stage] = {"state": "blocked", "reason": "Agent 2 world registration blocked"}
                    continue
                required = ("registration" if stage == "stage0_trace" else
                            "stage0" if stage == "stage0_render" else "windows")
                if not self._audit_hands(required, stage):
                    break
                if self.registered_cameras is not None:
                    checked_camera = self.agent2_run / "registration/registered_cameras.npz"
                    if not self.registered_cameras.is_file() or sha256_file(self.registered_cameras) != sha256_file(checked_camera):
                        self.status[stage] = {"state": "failed", "checkpoint": "registration",
                                              "reason": "supplied registered camera differs from the audited world frame"}
                        break
            if stage == "register" and self.status.get("vidihand2", {}).get("state") == "blocked":
                self.status[stage] = {"state": "blocked", "reason": "ViDiHand2 observations unavailable"}
                continue
            if self.handoff and stage in ("physics", "audit", "compose", "report"):
                manifest = self.out / "pair" / "agile_pair_manifest.json"
                data = self._load_json(manifest, {})
                candidate = self.out / "pair" / "paired_targets.npz"
                merge_plan = self._stage_identity("merge_pair")
                if (not merge_plan or not self._existing_identity("merge_pair", identity_key(merge_plan["identity_payload"]))
                    or not candidate.is_file() or data.get("pair_sha256") != sha256_file(candidate)
                    or not self.stage0.is_file() or data.get("stage0_sha256") != sha256_file(self.stage0)
                    or not self.windows.is_file() or data.get("window_spec_sha256") != sha256_file(self.windows)
                    or self.video is None or data.get("source_video_sha256") != sha256_file(self.video)):
                    self.status[stage] = {"state": "blocked", "reason": "missing or mismatched Stage 0 merge receipt"}
                    continue
                if self.execution_events:
                    record = self._load_json(self._identity_file("merge_pair"), {}).get("outputs", {})
                    if (not data.get("execution_handoff") or
                            any(not path.is_file() or file_identity(path) != record.get(path.name)
                                for path in merge_plan["key_outputs"])):
                        self.status[stage] = {"state": "blocked", "reason": "registered execution handoff is missing or has changed"}
                        continue
                if stage != "physics" and not loaded_handoff_pair(self.out / "physics", data["pair_sha256"]):
                    self.status[stage] = {"state": "blocked", "reason": "physics has no matching R1 load receipt"}
                    continue
            plan = self._stage_identity(stage)
            if plan is None:
                reason = self._blocked_reason(stage)
                self.status[stage] = {"state": "blocked", "reason": reason}
                print(f"[{stage}] BLOCKED: {reason}")
                continue
            input_check = {"vidihand2": "contacts", "register": (
                "observation" if self.args.hand_source == "vidihand2" else "contacts")}.get(stage)
            if input_check and not self._audit_hands(input_check, stage):
                break
            output_check = raw_stages.get(stage) or ("stage0" if bound_hands and stage == "stage0_trace" else None)
            identity = identity_key(plan["identity_payload"])
            matched = self._existing_identity(stage, identity)
            if self.handoff and stage in ("merge_pair", "physics", "audit", "compose", "report"):
                recorded = self._load_json(self._identity_file(stage), {}).get("outputs", {})
                complete = all(path.is_file() and file_identity(path) == recorded.get(path.name)
                               for path in plan["key_outputs"])
                if matched and complete and stage == "physics":
                    complete = loaded_handoff_pair(self.out / "physics", data["pair_sha256"])
                if (matched or any(path.exists() for path in plan["key_outputs"])) and not (matched and complete):
                    self.status[stage] = {"state": "failed", "reason": "stale or incomplete handoff run; use a fresh output directory"}
                    break
            strict_resume = (bound_hands and stage in ("stage0_trace", "stage0_render")
                             or stage in ("ras_map", "ras_mainv3", "vidihand2", "register")
                             or stage in ("physics", "audit", "compose", "report")
                             and (self.registered_cameras is not None or self.source_cameras is not None
                                  or "head-camera-track" in parse_runner_args(self.runner_args)))
            if matched and strict_resume:
                recorded = self._load_json(self._identity_file(stage), {}).get("outputs", {})
                checked = self._record_outputs(plan["key_outputs"])
                matched = all(path.name in checked and checked[path.name] == recorded.get(path.name)
                              for path in plan["key_outputs"])
            if matched:
                if output_check and not self._audit_hands(output_check, stage):
                    break
                self.status[stage] = {"state": "skipped_identity_match", "identity": identity}
                print(f"[{stage}] SKIP: identity matches ({identity[:16]}…)")
                continue
            if not strict_resume and all(path.is_file() for path in plan["key_outputs"]):
                if output_check and not self._audit_hands(output_check, stage):
                    break
                self.status[stage] = {"state": "skipped_preexisting",
                                      "note": "outputs exist but no matching identity record; "
                                              "treated like run_video_to_r1.sh existence checks",
                                      "identity": identity}
                print(f"[{stage}] SKIP: outputs exist without an identity record (pre-existing)")
                continue
            entry = None if self.handoff else self._lookup_cache(stage, identity)
            if entry is not None:
                ok, message = self._restore_from_cache(stage, entry)
                if ok:
                    if output_check and not self._audit_hands(output_check, stage):
                        break
                    self.status[stage] = {"state": "restored_from_cache", "identity": identity,
                                          "note": message}
                    print(f"[{stage}] CACHE HIT {identity[:16]}…: {message}")
                    continue
                print(f"[{stage}] cache entry unusable ({message}); recomputing")
            argv, cwd, env, shell = self._stage_command(stage)
            print(f"[{stage}] RUN identity {identity[:16]}…")
            try:
                code = self._run(stage, argv, cwd=cwd, env=env, shell=shell)
            except OSError as exc:
                self.status[stage] = {"state": "failed", "reason": str(exc),
                                      "log": str(self.out / f"{stage}.log")}
                print(f"[{stage}] {exc}", file=sys.stderr)
                code = 1
            if code:
                self.status[stage]["identity"] = identity
                for remaining in selected[selected.index(stage) + 1:]:
                    self.status[remaining] = {"state": "not_run", "reason": f"{stage} failed"}
                break
            if self.handoff and stage == "physics":
                if not loaded_handoff_pair(self.out / "physics", data["pair_sha256"]):
                    self.status[stage] = {"state": "failed", "reason": "runner did not attest the merged pair and produce a trace"}
                    break
            recorded = list(plan["key_outputs"])
            if strict_resume and not all(path.is_file() for path in recorded):
                self.status[stage] = {"state": "failed", "reason": "expected stage outputs are missing"}
                break
            if stage == "physics":
                recorded.append(find_physics_trace(self.out / "physics")
                                or self.out / "physics" / "multicontact_trace.npz")
            outputs = self._record_outputs(recorded)
            # Record the actual producer before opening its legacy payload in the numerical audit.
            self._write_identity(stage, plan, identity, outputs, "produced by this pipeline run")
            if output_check and not self._audit_hands(output_check, stage):
                self._identity_file(stage).unlink(missing_ok=True)
                break
            self.status[stage] = {"state": "ran", "identity": identity,
                                  "outputs": sorted(outputs)}
        blocked = [name for name, info in self.status.items() if info["state"] == "blocked"]
        failed = [name for name, info in self.status.items() if info["state"] == "failed"]
        if failed or blocked:
            cause = failed[-1] if failed else blocked[-1]
            for name in selected:
                self.status.setdefault(name, {"state": "not_run", "reason": f"{cause} {self.status[cause]['state']}"})
        summary = {"pipeline_version": PIPELINE_VERSION, "stages": self.status,
                   "agent2_handoff": {"source": "original_video" if bound_hands else "external_or_frozen",
                                      "checks": self.hand_checks},
                   "run_identity": None if failed else self._run_identity(selected),
                   "cache_index": str(self.cache_index_path),
                   "blocked": blocked, "failed": failed}
        self.pipeline_dir.mkdir(parents=True, exist_ok=True)
        (self.pipeline_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({"summary": {name: info["state"] for name, info in self.status.items()},
                          "blocked": blocked, "failed": failed}, indent=2))
        if failed:
            raise SystemExit(1)
        if blocked and not self.args.allow_blocked:
            raise SystemExit(3)

    def _run_identity(self, selected):
        """Whole-run input identity: input identities of every selected stage."""
        components = {}
        for stage in selected:
            plan = self._stage_identity(stage)
            components[stage] = identity_key(plan["identity_payload"]) if plan else None
        return identity_key({"pipeline_version": PIPELINE_VERSION, "stages": components})


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, help="original source video (optional for "
                        "partial resumes that start from an existing pair package)")
    parser.add_argument("--out", type=Path, required=True, help="run directory")
    parser.add_argument("--hand-reference", type=Path, help="Independent same-source OpenPose hands in camera metres (optional)")
    parser.add_argument("--agent2-run", type=Path,
                        help="Use this completed original-video Agent 2 run to audit downstream Stage 0 and contact windows")
    parser.add_argument("--hand-source", choices=("vidihand2", "egofound3r"),
                        default="vidihand2", help="hand 3D provider for original-video registration")
    parser.add_argument("--config", type=Path, help="sample input configuration JSON "
                        "(default SAMPLE_CONFIG env or <out>/sample_config.json)")
    parser.add_argument("--package", type=Path, help="pair package directory (paired_targets.npz "
                        "+ geometry.json); default <out>/pair after the merge_pair stage")
    parser.add_argument("--follow-camera", action="store_true",
                        help="Apply external camera IK to a frozen execution pair; default measures the mounted head")
    parser.add_argument("--registered-cameras", type=Path,
                        help="registered same-video camera poses in this run's world frame "
                             "(Stage 2 IK and same-camera rendering)")
    parser.add_argument("--source-cameras", type=Path,
                        help="Use same-video RAS camera rotation for IK and rendering; prefer a registered track if supplied")
    parser.add_argument("--runner", type=Path, help="R1 runner (default R1_RUNNER env or Agent 3 Stage 2)")
    parser.add_argument("--handoff-stage0", type=Path, help="frozen Stage 0 trace on the source timeline")
    parser.add_argument("--retarget-package", type=Path, help="R1 task labels and geometry registered to Stage 0")
    parser.add_argument("--contact-windows", type=Path, help="source-bound AGILE windows and registration evidence")
    parser.add_argument("--execution-events", type=Path, help="reviewed source events to generate the execution seed and collision-mesh grasp")
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--contact-windows-only", action="store_true",
                        help="Merge reviewed contact windows without approach or departure extensions")
    policy.add_argument("--corridor-policy", type=Path,
                        help="shared Stage 1 corridor/transition policy JSON (default "
                             "configs/mobile/mobile_stage1_corridor.json)")
    parser.add_argument("--runner-args", default="", help="extra options for the physics runner")
    parser.add_argument("--stages", nargs="*", choices=STAGES, help="run only these stages "
                        "(default: all)")
    parser.add_argument("--r1-py", help="interpreter for repo scripts (default R1_PY env or this "
                        "interpreter)")
    parser.add_argument("--cache-index", type=Path, help="resume-cache index JSON "
                        "(default <out>/.pipeline/cache_index.json)")
    parser.add_argument("--register-cache", action="append", metavar="STAGE=DIR",
                        help="admit an existing completed stage output into the cache index, "
                        "then reuse it when identities match (no timestamps in keys)")
    parser.add_argument("--allow-blocked", action="store_true",
                        help="do not exit 3 when some stages are blocked waiting for inputs")
    args = parser.parse_args()
    if args.execution_events and not (args.handoff_stage0 and args.video):
        parser.error("--execution-events requires --video and --handoff-stage0")
    if args.package and (args.handoff_stage0 or args.retarget_package or args.contact_windows):
        parser.error("handoff execution uses the newly merged package under --out/pair")
    if args.hand_source == "egofound3r" and "vidihand2" in (args.stages or ()):
        parser.error("the vidihand2 stage requires --hand-source vidihand2")
    pipeline = Pipeline(args)
    pipeline.register_cache()
    pipeline.run()


if __name__ == "__main__":
    main()
