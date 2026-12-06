#!/usr/bin/env bash
set -euo pipefail
root=$(pwd)
b=outputs/experiments/agent3-station-20261203/chairbottle/coord-physics
out=${1:?pass a new output directory}
case ${2:-on} in on) flag=(--coordinate-release-arms);; off) flag=();; *) exit 2;; esac
mkdir -p "$out"; test ! -e "$out/physics"
p=$(mktemp -d)
git archive 603cdf0 pipeline scripts/compat configs/mobile | tar -x -C "$p"
(cd "$p" && patch -s -p1 < "$root/outputs/experiments/chairbottle-episode-20261202/chairbottle/head-ab/restore_producer.patch" && patch -s -p1 < "$root/$b/coordination_on_frozen.patch")
cp pipeline/agent3/stage2/release_arm_coordination.py "$p/pipeline/agent3/stage2/"
cmp "$p/configs/mobile/mobile_physics_gates.json" "$b/policy.json"
source pipeline/portable_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PINK_PYTHON" -I -c 'import pink'
case "${3:-fresh}" in
archived)
probe="$root/$b/archived_contact_probe.npz"
echo "d204de19f80f71302a66fcaf86dba124b51eb39ff601ed11d17a59494eec7067  $probe" | sha256sum -c -
# The restored CLI consumes this through its original contact-policy code.
mkdir -p "$out/physics/contact_probe"
cp "$probe" "$out/physics/contact_probe/multicontact_trace.npz"
sed -i 's/^        replay(probe_args, probe_out, shared)$/        assert (probe_out \/ "multicontact_trace.npz").is_file()/' "$p/pipeline/agent3/stage2/replay_multicontact.py"
grep -q 'assert (probe_out' "$p/pipeline/agent3/stage2/replay_multicontact.py"
;;
fresh) ;;
*) exit 2;;
esac
f=inputs/frozen/chairbottle
"$R1_PY" "$p/pipeline/agent3/stage2/replay_multicontact.py" "$f/package" "$out/physics" --contact-policy --speed .5 --no-second-pass --carry-path source --settled-release --measured-lock-rejoin --pink-acquire-ik --acquire-clearance --no-head-ik --config "$b/policy.json" "${flag[@]}" > "$out/physics.log" 2>&1
stage=pipeline/agent3/stage2
"$R1_PY" "$stage/audit_contact_replay.py" "$f/package" "$out/physics" > "$out/audit.log"
"$R1_PY" "$stage/render_multicontact.py" "$f/package" "$out/physics" --source "$f/chairbottle.mp4" --stage0 "$f/stage0_trace.npz" --registered-cameras "$f/registered_cameras_37frames.npz" > "$out/render.log" 2>&1
"$R1_PY" pipeline/agent3/test/checks/audit_head_visibility.py "$f/package" "$out/physics" "$out/head_visibility.csv" > "$out/visibility.log"
bash "$b/export.sh" "$out"
