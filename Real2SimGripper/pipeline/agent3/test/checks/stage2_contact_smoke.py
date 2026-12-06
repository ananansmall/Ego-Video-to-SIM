"""Runnable checks for Stage2 sampled/dense source windows and provenance."""
from copy import deepcopy

import sys
from pathlib import Path

import numpy as np

agent3 = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(agent3 / "stage1"), str(agent3 / "stage2")]

from compile_stage2_contact_windows import apply
from contact_replay_policy import (anchored_carry_reference, bounded_pad_step, bounded_release_rejoin,
                                   independent_rest_window, measured_jaw_opening, passive_release_bounds, retarget_station, source_carry_phase)
from merge_agile_contact_windows import merge


def check_raises(reference, windows, expected):
    try:
        apply(reference, windows)
    except ValueError as error:
        assert expected in str(error), f"Unexpected error: {error}"
    else:
        raise AssertionError(f"Expected failure containing {expected}")


def check_measured_opening():
    before = np.array([.00465, .050])
    assert measured_jaw_opening(np.array([.045, .050]), before, .045)
    assert not measured_jaw_opening(before, before, .045)
    assert not measured_jaw_opening(np.array([.045, .004]), before, .045)
    closed = np.array([.005, .005])
    assert measured_jaw_opening(np.array([.020, .020]), closed, .045)
    assert not measured_jaw_opening(np.array([.045, .005]), closed, .045)


def check_post_release_rejoin():
    steps = np.full(25, 10)
    positions = np.zeros((25, 3))
    supported = np.ones(25, bool)
    assert independent_rest_window(steps[:-1], supported[:-1], positions[:-1], .005) is None
    assert independent_rest_window(steps, supported, positions, .005) == (0, 25)
    supported[4] = False
    assert independent_rest_window(steps, supported, positions, .005) is None
    desired = np.eye(4)
    desired[0, 3] = .581
    desired[:3, :3] = np.diag([-1., -1., 1.])
    step = bounded_pad_step(np.eye(4), desired, .017, np.deg2rad(3))
    np.testing.assert_allclose(step[:3, 3], [.017, 0., 0.])
    np.testing.assert_allclose(np.arctan2(step[1, 0], step[0, 0]), np.deg2rad(3))

    current = np.eye(4)
    current[0, 3] = -1.
    goal = np.eye(4)
    goal[0, 3] = 1.
    first = bounded_release_rejoin(current, current, goal, np.zeros(3), .95, .2, .1)
    np.testing.assert_allclose(first[:3, 3], [-1., 0., .2])
    for _ in range(35):
        candidate = bounded_release_rejoin(current, current, goal, np.zeros(3), .95, .2, .1)
        assert candidate is not None
        assert np.linalg.norm(candidate[:3, 3] - current[:3, 3]) <= .2 + 1e-9
        current = candidate
    np.testing.assert_allclose(current, goal, atol=1e-7)
    assert bounded_release_rejoin(np.eye(4), np.eye(4), goal, np.zeros(3), .95, .2, .1) is None


def check_local_carry_clearance():
    from release_clearance import carry_support_clearance

    # Descend from a high support to a lower one while sweeping across its edge.
    vertices = np.array([[-.02, -.02, -.03], [.02, .02, .03]])
    supports = {"high": dict(center=[0., 0., .4], half_extents=[.18, .1]),
                "low": dict(center=[.6, 0., .1], half_extents=[.2, .1])}
    gap = carry_support_clearance(vertices, supports, .045)
    poses = np.repeat(np.eye(4)[None], 21, axis=0)
    poses[:, 0, 3] = np.linspace(0., .6, len(poses))
    poses[:, 2, 3] = np.linspace(.49, .18, len(poses))
    args = (poses[0], poses[-1], np.eye(4), np.zeros(3), np.array([.6, 0., 0.]),
            vertices, .4, 50., 20, 2)
    historical, _, _ = anchored_carry_reference(*args, source_objects=poses)
    travel, _, _ = anchored_carry_reference(*args, source_objects=poses, local_clearance=gap)
    assert np.array_equal(historical[:20, :2, 3], travel[:20, :2, 3])
    assert np.isclose(travel[19, 2, 3], .18) and historical[19, 2, 3] > .48
    for previous, current in zip(np.concatenate(([poses[0]], travel[:19])), travel[:20]):
        assert gap(current, previous) >= 50. - 1e-6


def check_frozen_carry_path_interior():
    source = np.broadcast_to(np.eye(4), (5, 4, 4)).copy()
    source[:, :3, 3] = [[0., 0., .6], [.2, .1, .6], [.4, .05, .6], [.6, 0., .6], [.8, .1, .6]]
    start, end = source[[0, -1]].copy()
    start[0, 3] -= .016
    end[2, 3] += .050
    footprint = np.array([[-.02, -.02, -.03], [.02, .02, .03]])
    args = (start, end, np.eye(4), np.zeros(3), np.zeros(3), footprint, .4, 50., 100, 5)
    historical, _, _ = anchored_carry_reference(*args, source_objects=source)
    localized, pads, _ = anchored_carry_reference(
        *args, source_objects=source, preserve_source_geometry=True)
    sample = source_carry_phase(100)
    middle = (sample > .25) & (sample < .75)
    expected = np.column_stack([np.interp(sample, np.linspace(0., 1., len(source)), axis)
                                for axis in source[:, :3, 3].T])
    np.testing.assert_allclose(localized[:100, :3, 3][middle], expected[middle])
    assert np.max(np.abs(historical[:100, 2, 3][middle] - expected[middle, 2])) > .02
    np.testing.assert_allclose(localized[99], end)
    np.testing.assert_array_equal(localized, pads)


def check_local_height_uses_swept_support():
    source = np.broadcast_to(np.eye(4), (101, 4, 4)).copy()
    source[:, 0, 3] = np.linspace(0., 1., len(source))
    source[:, 2, 3] = .5
    end = source[-1].copy()
    end[2, 3] = .55
    vertices = np.array([[-.01, -.01, -.01], [.01, .01, .01]])

    def clearance(pose, previous=None):
        top = .49 if pose[0, 3] >= .95 else 0.
        bottom = pose[2, 3] if previous is None else min(previous[2, 3], pose[2, 3])
        return (bottom - .01 - top) * 1000.

    args = (source[0], end, np.eye(4), np.zeros(3), np.zeros(3), vertices, 0., 50., 100, 6)
    old, _, _ = anchored_carry_reference(
        *args, source_objects=source, local_clearance=clearance, preserve_source_geometry=True)
    new, _, _ = anchored_carry_reference(
        *args, source_objects=source, local_clearance=clearance,
        preserve_source_geometry=True, local_height_step_m=.015)
    on_support = new[:100, 0, 3] >= .95
    assert new[:100, 2, 3][on_support].max() < old[:100, 2, 3][on_support].max()
    assert np.max(np.abs(np.diff(new[:100, 2, 3]))) <= .015 + 1e-8
    for last, pose in zip(np.concatenate((source[:1], new[:99])), new[:100]):
        assert clearance(pose, last) >= 50 - 1e-6
    np.testing.assert_allclose(old[:, :2, 3], new[:, :2, 3])
    np.testing.assert_allclose(new[99], end)


def check_retimed_base_route():
    from large_range_track import solve_wbc_track

    robot = type("KinematicBase", (), {"set_root_pose": lambda self, pose: None})()
    xy = np.array([0., .048, .048, .048, .048])
    yaw = np.radians([0., 7., 7., 7., 7.])
    targets = [(np.zeros(3), np.eye(3))] * len(xy)
    base, *_ = solve_wbc_track(
        robot, "right", [0], np.array([[-1., 1.]]), xy, np.zeros_like(xy), targets,
        np.zeros((len(xy), 3)), lambda *args: args, lambda *args: targets[0],
        ref_yaw=yaw, freeze_base_offsets=True, optimize_continuity=True,
        base_step_max=.025, yaw_step_max=3., joint_step_max=10.,
        initial_seed=np.zeros(4), n_local=0, n_rand=0, max_nfev=2)
    assert np.max(np.linalg.norm(np.diff(base[:, :2], axis=0), axis=1)) <= .025
    assert np.max(np.abs(np.diff(base[:, 2]))) <= np.deg2rad(3.) + 1e-9
    np.testing.assert_allclose(base[-1], [xy[-1], 0., yaw[-1]])


def check_station_splice():
    route = np.repeat([[0., .1, np.deg2rad(179.)]], 12, axis=0)
    station = np.array([.1, -.1, np.deg2rad(-179.)])
    adjusted, offset, progress = retarget_station(route, 9, station)
    np.testing.assert_array_equal(adjusted[0], route[0])
    np.testing.assert_allclose(adjusted[-1, :2], station[:2])
    np.testing.assert_allclose(offset[2], np.deg2rad(2.))
    np.testing.assert_array_equal(adjusted[8:], np.repeat(adjusted[-1:], 4, axis=0))
    assert progress[0] == 0 and progress[-1] == 1 and np.all(np.diff(progress) >= 0)


def check_passive_release_headroom():
    limits = np.array([[0., 1.], [-1., 1.]])
    lo, hi, reserve = passive_release_bounds(limits, np.array([1., 0.]), np.array([1.001, -.04]), .1, 10)
    np.testing.assert_allclose(reserve, [.01, .04])
    np.testing.assert_allclose(lo, [.9, -.1])
    np.testing.assert_allclose(hi, [.99, .1])
    np.testing.assert_array_equal(limits, [[0., 1.], [-1., 1.]])


def main():
    check_passive_release_headroom()
    check_station_splice()
    check_retimed_base_route()
    check_local_carry_clearance()
    check_frozen_carry_path_interior()
    check_local_height_uses_swept_support()
    check_measured_opening()
    check_post_release_rejoin()
    frames = np.arange(20, 84, 4)
    count = len(frames)
    bottle = np.broadcast_to(np.eye(4), (count, 4, 4)).copy()
    bottle[:, 0, 3] = np.linspace(0., 3., count)
    pad = bottle.copy()
    pad[:, 1, 3] += .07
    grip = np.full((count, 2), .03)
    reference = dict(src_frames=frames, T_world_object=bottle, T_world_pad=pad,
                     T_world_pad_retarget=pad, grip=grip, grip_retarget=grip,
                     base_reference_se2=np.c_[bottle[:, 0, 3], np.zeros((count, 2))],
                     object_ids=np.full(count, "bottle0"), hand_observed=np.ones(count, bool),
                     object_observed=np.ones(count, bool))
    local = np.eye(4)
    local[:3, 3] = [0., .04, .02]
    windows = [dict(window_id=f"event_{i}", status="accepted", consumable=True, object_id="bottle0",
                    source_frames=frames[i:i+5], contact_evidence_frames=frames[i+2:i+3],
                    grip=[.017, .017], T_object_pad=local) for i in (2, 9)]
    output, audit = apply(reference, windows)
    assert audit["source_contiguous"] is False
    assert audit["physical_replay_verified"] is False
    changed = np.flatnonzero(np.any(output["T_world_pad"] != pad, axis=(1,2)))
    assert changed.tolist() == [3, 4, 5, 10, 11, 12]
    assert np.array_equal(output["base_reference_se2"], reference["base_reference_se2"])
    assert np.array_equal(output["T_world_object"], bottle)
    outside = np.setdiff1d(np.arange(count), changed)
    assert np.array_equal(output["T_world_pad"][outside], pad[outside])
    assert np.array_equal(output["grip"][outside], grip[outside])
    assert np.allclose(np.linalg.solve(bottle[4], output["T_world_pad"][4]), local)
    assert np.allclose(output["T_world_pad"] @ output["T_pad_object"], bottle)

    unlabeled = deepcopy(windows)
    unlabeled[1]["status"] = "proposed"
    preview, audit = apply(reference, unlabeled)
    assert audit["status"] == "contact_review_partial"
    assert audit["windows_pending"] == [unlabeled[1]["window_id"]]
    assert np.array_equal(preview["T_world_pad"][9:], pad[9:])
    unlabeled[0]["status"] = "proposed"
    assert apply(reference, unlabeled)[0] is None
    unlabeled[1]["status"] = "accepted"
    del unlabeled[1]["consumable"]
    assert apply(reference, unlabeled)[0] is None
    unlabeled[1]["consumable"] = False
    assert apply(reference, unlabeled)[0] is None
    unlabeled[1]["event_type"] = "carry_continuation"
    unlabeled[0]["status"] = "accepted"
    assert apply(reference, unlabeled)[1]["status"] == "contact_targets_compiled"
    wrong_id = deepcopy(windows)
    wrong_id[0]["object_id"] = "bottle1"
    check_raises(reference, wrong_id, "object identity")
    wrong_id[0]["object_id"] = "bottle0"
    wrong_id[0]["contact_evidence_frames"] = [frames[4] + 1]
    check_raises(reference, wrong_id, "exact source frames")
    reference["hand_observed"][4] = False
    check_raises(reference, windows, "missing observations")
    try:
        merge(reference, [])
    except ValueError as error:
        assert "contiguous" in str(error)
    else:
        raise AssertionError("Native merge accepted a sampled timeline without opt-in")
    print("Stage2 passed: two windows; frozen object/base/outside; review block; identity/observation guards; asymmetric jaw readback.")


if __name__ == "__main__":
    main()
