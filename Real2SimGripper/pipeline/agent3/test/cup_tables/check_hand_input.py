"""Verify that an observed cup pair reproduces the hand observations it cites."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "pipeline/agent3/stage0"))
from hand_landmark_retarget import fingertip_grasp_reference


def check(raw, package, output):
    geometry = json.loads((package/"geometry.json").read_text())
    mapping = geometry["provenance"]["hand_mapping"]
    assert mapping["input_kind"] == "metric_3d_hand_landmarks"
    assert mapping["hand_sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    with np.load(raw, allow_pickle=False) as file, np.load(package/"paired_targets.npz", allow_pickle=False) as pair:
        hand = dict(file)
        assert not {"T_world_pad", "base_reference_se2", "grip_aperture_m",
                    "right_start_rad", "qpos", "arm_joints_rad"}.intersection(hand)
        pad, aperture = fingertip_grasp_reference(hand)
        source_row = pair["hand_source_row"]
        observed = source_row >= 0
        np.testing.assert_array_equal(source_row[observed], np.arange(len(pad)))
        np.testing.assert_allclose(pair["T_world_pad"][observed], pad, atol=1e-12)
        np.testing.assert_allclose(pair["grip"][observed], np.repeat(aperture[:,None]/2, 2, axis=1))

    # A changed observed thumb must move the derived pinch centre and jaw opening.
    row = int(np.flatnonzero(hand["phase"] == "hold")[0])
    displacement = .006*pad[row,:3,1]
    hand["thumb_tip"][row] += displacement
    changed_pad, changed_aperture = fingertip_grasp_reference(hand)
    np.testing.assert_allclose(changed_pad[row,:3,3]-pad[row,:3,3], displacement/2, atol=1e-12)
    np.testing.assert_allclose(changed_aperture[row]-aperture[row], .006, atol=1e-12)
    output.write_text(json.dumps({
        "hand_mapping_pass": True, "input_kind": mapping["input_kind"],
        "hand_sha256": mapping["hand_sha256"], "observed_rows": int(observed.sum()),
        "generated_approach_rows": int((~observed).sum()), "thumb_perturbation_mm": 6,
        "derived_target_shift_mm": 3, "derived_aperture_change_mm": 6,
    }, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "package", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    check(args.raw, args.package, args.output)
