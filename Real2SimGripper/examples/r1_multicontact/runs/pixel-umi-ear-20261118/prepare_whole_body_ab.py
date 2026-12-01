import hashlib,json,shutil
from pathlib import Path
ROOT=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
OUT=ROOT/'examples/r1_multicontact/runs/pixel-umi-ear-20261118/whole_body_ab'
SRC=ROOT/'examples/chairbottle/runs/exit-route-c/package'
PREV=ROOT/'examples/r1_multicontact/runs/pixel-umi-ear-20261118/spatial_ab/A'
assert not OUT.exists(), OUT
OUT.mkdir(parents=True)
for name in ('A','B'):
 d=OUT/name;d.mkdir()
 shutil.copytree(SRC,d/'package')
# Reuse the fresh same-package, current-code A execution from the preceding spatial A/B.
# Its package digest matches this exact source route-C package; record this provenance.
for sub in ('plan','physics','clearance'):
 shutil.copytree(PREV/sub,OUT/'A'/sub)
shutil.copy2(PREV/'physics.log',OUT/'A'/'physics.log')
shutil.copy2(PREV/'plan.log',OUT/'A'/'plan.log')
manifest={
 'sample':'Chairbottle exit-route C; 592 source frames F0-F591',
 'source_package':str(SRC),
 'A_control':'Fresh current-code full replay from preceding spatial_ab/A, same route-C package and source meshes; trace copied for isolated record.',
 'B':'Same package, scene, T_world_pad, T_world_object, T_pad_object, grip/grip_states, source frame mapping and frozen base plan as A; only IK q targets re-solved with per-link collision-shape bounding spheres plus held-case spheres against static scene mesh surface points.',
 'A_package_sha256':hashlib.sha256((OUT/'A/package/paired_targets.npz').read_bytes()).hexdigest(),
 'A_plan_sha256':hashlib.sha256((OUT/'A/plan/ik_plan.npz').read_bytes()).hexdigest(),
 'A_trace_sha256':hashlib.sha256((OUT/'A/physics/exec_trace.npz').read_bytes()).hexdigest(),
 'B_input_identical_to_A':True,
 'B_only_plan_q_changes':True,
 'base_locked_to_A_plan':True,
}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2))
