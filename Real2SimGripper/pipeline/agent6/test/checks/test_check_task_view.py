from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_task_view import centers_in_view, phase_masks, project_centers, validate_visibility


def check():
    camera = np.repeat(np.eye(4)[None, :, :], 2, axis=0)
    objects = camera.copy()
    objects[0, 0, 3] = 2.0
    objects[1, 0, 3] = 3.0
    intrinsic = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]])
    uv, forward = project_centers(camera, objects, intrinsic)
    np.testing.assert_allclose(uv, [[50.0, 40.0], [50.0, 40.0]])
    np.testing.assert_allclose(forward, [2.0, 3.0])
    np.testing.assert_array_equal(centers_in_view(uv, forward, 100, 80), [True, True])

    edge_objects = camera.copy()
    edge_objects[1, 0, 3] = -2.0
    edge_uv, edge_forward = project_centers(camera, edge_objects, intrinsic)
    assert np.isnan(edge_uv[0]).all()
    np.testing.assert_allclose(edge_uv[1], [50.0, 40.0])
    np.testing.assert_allclose(edge_forward, [0.0, -2.0])
    np.testing.assert_array_equal(centers_in_view(edge_uv, edge_forward, 100, 80), [False, False])

    episode = {
        "rows": np.array([0, 1]),
        "frames": np.array([31, 32]),
        "uv": uv,
        "forward": forward,
        "center_in_view": np.array([True, True]),
        "trace_sha256": "trace",
        "object_id": "carton",
    }
    rows = [
        {"row": "0", "execution_frame": "31", "center_u": "50", "center_v": "40",
         "center_forward_m": "2", "center_in_view": "1", "visible_object_pixels": "3"},
        {"row": "1", "execution_frame": "32", "center_u": "50", "center_v": "40",
         "center_forward_m": "3", "center_in_view": "1", "visible_object_pixels": "0"},
    ]
    matched = validate_visibility(rows, episode)
    assert matched["status"] == "matched"
    assert matched["convention_status"].startswith("missing")
    assert matched["visible_pixels_available"]

    wrong_run = [dict(row) for row in rows]
    wrong_run[1]["center_u"] = "150"
    refused = validate_visibility(wrong_run, episode)
    assert refused["status"] == "rejected"
    assert refused["first_mismatch"]["row"] == 1
    assert "projected center differs" in refused["reason"]

    phase_episode = {
        "rows": np.arange(3),
        "terminal": np.array([False, False, True]),
        "events": {
            "authorized_release": np.array([False, True, False]),
            "bilateral_substeps": np.array([1, 0, 0]),
            "regrasp_contact": np.array([False, False, True]),
            "transport_confirmed_rows": np.array([False, True, True]),
        },
    }
    phases, _ = phase_masks(phase_episode)
    np.testing.assert_array_equal(phases["contact"][0], [True, False, True])
    np.testing.assert_array_equal(phases["release"][0], [False, True, False])
    np.testing.assert_array_equal(phases["transport"][0], [False, True, True])
    np.testing.assert_array_equal(phases["terminal"][0], [False, False, True])


if __name__ == "__main__":
    check()
    print("check_task_view self-check passed")
