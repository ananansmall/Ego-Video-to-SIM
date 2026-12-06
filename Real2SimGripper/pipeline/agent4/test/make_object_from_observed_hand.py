"""Make a collision-bearing cylinder and R1 replay package from an observed HOT3D right hand."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
import trimesh


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(source, out, grasp, release, fps, condition_grasp=False, base_yaw_step_deg=2.9):
    with np.load(source, allow_pickle=False) as data:
        joints = np.asarray(data["J"], dtype=float)
        frames = data["src_frames"]
    if joints.shape != (len(frames), 20, 3) or not np.isfinite(joints).all():
        raise ValueError("expected complete metric HOT3D toolkit landmarks")
    if not np.array_equal(frames, np.arange(len(frames))) or not 3 <= grasp < release < len(frames)-8:
        raise ValueError("expected a continuous right-hand clip with marked grasp and release")
    if release - grasp < 10 or fps <= 0:
        raise ValueError("expected a positive frame rate and a nontrivial carry window")

    # HOT3D toolkit indices are thumb tip 0, index tip 1 and wrist 5.
    thumb, index, wrist = np.moveaxis(joints[:, [0, 1, 5]], 1, 0)
    center = (thumb + index) / 2
    forward = center - wrist
    forward[:, 2] = 0
    if np.any(np.linalg.norm(forward, axis=1) < 1e-5):
        raise ValueError("hand has an undefined horizontal approach direction")
    yaw = gaussian_filter1d(np.unwrap(np.arctan2(forward[:, 1], forward[:, 0])), 1.2)
    world_yaw = -yaw[grasp]
    placement = Rotation.from_euler("z", world_yaw).as_matrix()
    translation = np.array([.61, 0., 1.06]) - placement @ center[grasp]
    pad = np.tile(np.eye(4), (len(frames), 1, 1))
    pad[:, :3, 3] = center @ placement.T + translation
    pad[:, :3, :3] = Rotation.from_euler("z", yaw + world_yaw).as_matrix()

    # Estimate only the opposed grasp dimension. Height and mass are fixture priors.
    lateral = Rotation.from_euler("z", yaw).as_matrix()[:, :, 1]
    widths = np.abs(np.einsum("ni,ni->n", index-thumb, lateral))
    diameter = float(np.median(widths[grasp-2:grasp+3]))
    if not .022 <= diameter <= .073:
        raise ValueError("inferred diameter leaves no opening allowance on the R1 jaw")
    height, mass = .085, .10
    obj = np.tile(np.eye(4), (len(frames), 1, 1))
    obj[:, :3, 3] = pad[:, :3, 3]
    obj[:grasp, :3, 3] = obj[grasp, :3, 3]
    obj[release:, :3, 3] = obj[release, :3, 3]
    obj[grasp:release+1, :3, :3] = pad[grasp:release+1, :3, :3]
    obj[release:, :3, :3] = obj[release, :3, :3]
    # The R1 internal opening calibration is -3.1 mm + 2q for symmetric fingers.
    close = (diameter - .004 + .0031)/2
    opened = min(.05, (diameter + .021 + .0031)/2)
    pattern = np.where((frames >= grasp) & (frames < release), close, opened)
    grip = np.repeat(pattern[:, None], 2, axis=1)
    grip_states = np.where(frames < grasp, 0, np.where(frames < release, 1, 2))
    base = np.column_stack((pad[:, :2, 3] - .61*pad[:, :2, 0], yaw+world_yaw))
    base[:grasp+1] = base[grasp]
    base[release:] = base[release]
    # Restrict the robot route, retaining the observed hand/object references.
    if not 0 < base_yaw_step_deg <= 2.9:
        raise ValueError("reference yaw step must be in (0, 2.9] degrees")
    step_limit = np.array([.017, .017, np.deg2rad(base_yaw_step_deg)])
    for i in range(1, len(base)):
        base[i] = base[i-1] + np.clip(base[i]-base[i-1], -step_limit, step_limit)
    supports = {}
    for name, row in (("pickup", grasp), ("placement", release)):
        xy = obj[row,:2,3] + .065*pad[row,:2,0]
        supports[name] = {
            "center": [*xy, float(obj[row,2,3]-height/2)],
            "half_extents": [.145, .13], "yaw": float(base[row,2]),
        }

    out.mkdir(parents=True)
    mesh = trimesh.creation.cylinder(radius=diameter/2, height=height, sections=32)
    mesh.export(out/"generated_cylinder.obj")
    world_from_source = np.eye(4)
    world_from_source[:3, :3], world_from_source[:3, 3] = placement, translation
    np.savez_compressed(out/"observed_hand.npz", src_frames=frames,
                        joints_world=joints @ placement.T + translation,
                        T_world_from_source=world_from_source, source_landmarks_sha256=digest(source))
    geometry = dict(
        objects={"generated_cylinder": {"mesh":"generated_cylinder.obj", "collision_mesh":"generated_cylinder.obj",
                                        "mass_kg":mass}},
        supports=supports, support_height_m=.04, release_support_fraction=.5,
        provenance={"source_landmarks_sha256": digest(source), "contact_frames": [grasp, release],
                    "object_model": "cylinder proxy generated from right-hand grip width; no object annotations",
                    "diameter_m":diameter, "height_prior_m":height, "mass_prior_kg":mass,
                    "world_from_observed_hand":world_from_source.tolist()})
    (out/"geometry.json").write_text(json.dumps(geometry, indent=2)+"\n")
    source_reference = out/"source_hand_reference.npz"
    np.savez_compressed(source_reference, src_frames=frames, T_world_pad=pad)
    if condition_grasp:
        # Use a two-leg pregrasp: align outside the fingers' sweep, then advance
        # on the generated cylinder's approach axis to the same observed contact.
        start, entry = grasp-17, grasp-8
        if start < 0:
            raise ValueError("the first contact needs at least 17 observed approach rows")
        goal = pad[grasp, :3, 3].copy()
        pregrasp = goal - .11*pad[grasp, :3, 0]
        waypoint_pos = [pad[start, :3, 3].copy(), pregrasp, goal]
        for idx,(lo,hi) in enumerate(((start,entry),(entry,grasp))):
            t = np.linspace(0.,1.,hi-lo+1)
            progress = t*t*(3-2*t)
            pad[lo:hi+1,:3,3] = (1-progress[:,None])*waypoint_pos[idx] + progress[:,None]*waypoint_pos[idx+1]
        t = np.linspace(0.,1.,entry-start+1)
        pad[start:entry+1,:3,:3] = Rotation.from_euler(
            "z", (1-t)*(yaw[start]+world_yaw)).as_matrix()
        pad[entry:grasp,:3,:3] = pad[grasp,:3,:3]
    pair = out/"paired_targets.npz"
    np.savez_compressed(pair, src_frames=frames, video_fps=np.array(fps),
                        T_world_pad=pad, grip=grip, grip_states=grip_states, T_world_object=obj,
                        object_ids=np.repeat("generated_cylinder",len(frames)),
                        support_ids=np.where(frames<release-7,"pickup","placement"),
                        base_reference_se2=base, base_yaw_convention=np.array("world"))
    pair_hash = digest(pair)

    pipeline = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(pipeline/"shared"), str(pipeline/"agent3/stage2")]
    from cb_large_range_sim import _build_scene

    _, robot = _build_scene(planar_base=True)
    joint_names = [joint.get_name() for joint in robot.get_active_joints()]
    arm_indices = [joint_names.index(f"{chain}_joint{i}")
                   for chain, count in (("right_arm",6), ("torso",4))
                   for i in range(1,count+1)]
    seed = out/"execution_seed.npz"
    np.savez_compressed(seed, source_frames=frames, base_world_se2=base,
                        arm_joints_rad=np.broadcast_to(robot.get_qpos()[arm_indices], (len(frames),10)))
    manifest = {
        "pair_sha256":pair_hash, "stage0_sha256":digest(source_reference), "source_video_sha256":None,
        "windows":[{"window_id":"observed_grasp", "kind":"grasp", "source_frames":[grasp, grasp+6],
                    "provenance":"annotated against measured 3D hand trajectory"}],
        "execution_handoff":{"pair_sha256":pair_hash, "stage0_sha256":digest(source_reference),
                             "object_id":"generated_cylinder", "target_support":"placement",
                             "seed_sha256":digest(seed),
                             "grasp_frame":grasp, "release_frame":release,
                             "closed_width_m":close, "open_width_m":opened,
                             "anchor_source":"right_hand_generated_grasp"},
    }
    (out/"agile_pair_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({"pair_sha256":pair_hash,"source_rows":len(frames),"object_diameter_mm":diameter*1000, "condition_grasp":condition_grasp,
                      "lift_in_hand_reference_mm":float(1000*(obj[:,2,3].max()-obj[0,2,3]))},indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--grasp-frame",type=int,required=True)
    p.add_argument("--release-frame",type=int,required=True)
    p.add_argument("--fps",type=float,default=30.)
    p.add_argument("--condition-grasp", action="store_true")
    p.add_argument("--base-yaw-step-deg", type=float, default=2.9)
    a = p.parse_args()
    generate(a.source,a.out,a.grasp_frame,a.release_frame,a.fps,a.condition_grasp,a.base_yaw_step_deg)
