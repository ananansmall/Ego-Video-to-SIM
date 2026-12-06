"""CPU smoke test for two independent frozen source videos. Run as a Python script."""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from placement_variant import ROOT, build, digest


def check(case, folder):
    evidence = ROOT / "outputs/regression/five-intake-20261202" / case / "episode/evidence"
    source = ROOT / "inputs/frozen" / case / "package/paired_targets.npz"
    original_sha = digest(source)
    with np.load(source, allow_pickle=False) as z:
        parent = dict(z)
    records = []
    for label, dx in (("base", 0.), ("negative", -25.), ("positive", 25.)):
        output = folder / case / label
        r = build(case, evidence, [dx, 0.], output)
        assert r["pair_sha256"] == digest(output / "paired_targets.npz")
        assert (r["pair_sha256"] == original_sha) == (dx == 0)
        with np.load(output / "paired_targets.npz", allow_pickle=False) as child:
            assert set(child.files) == set(parent)
            for k in set(parent) - set(r["transformed_pose_fields"]):
                np.testing.assert_array_equal(child[k], parent[k])
            for k in r["transformed_pose_fields"]:
                poses = child[k]
                np.testing.assert_array_equal(poses[:, :3, :3], parent[k][:, :3, :3])
                pre = parent["src_frames"] <= r["first_carry_source_frame"]
                np.testing.assert_array_equal(poses[pre], parent[k][pre])
                shifts = poses[:, :3, 3] - parent[k][:, :3, 3]
                settled = parent["src_frames"] >= r["start_lowering_source_frame"]
                np.testing.assert_allclose(shifts[settled] - r["shift_world_m"], 0., atol=1e-7)
                assert np.all(np.diff(np.linalg.norm(shifts, axis=1)) >= -1e-7)
        records.append(r)
    assert len({r["pair_sha256"] for r in records}) == 3
    assert digest(source) == original_sha
    return records[0]["source_video_sha256"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        assert len({check(case, folder) for case in ("hoi4d", "ep4")}) == 2
        wrong = ROOT / "outputs/regression/five-intake-20261202/ep4/episode/evidence"
        try:
            build("hoi4d", wrong, [25., 0.], folder / "wrong")
        except ValueError as error:
            assert "identity mismatch" in str(error), error
        else:
            raise AssertionError("Accepted another video's receipt")
        assert not (folder / "wrong").exists()
    print("PASS: two source videos, exact zero-offset controls, four distinct derived targets, mismatched evidence rejected")
