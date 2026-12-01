import numpy as np
from pathlib import Path

r = Path(__file__).resolve().parent
with np.load(r/"ep4_pose_ori10/physics/multicontact_trace.npz") as a, \
     np.load(r/"ep4_pose10_confirm/physics/multicontact_trace.npz") as b:
    assert set(a.files) == set(b.files)
    for k in a.files:
        assert np.array_equal(a[k], b[k]), k
    print(len(a.files), "identical arrays in half-speed orientation replay through production CLI")
