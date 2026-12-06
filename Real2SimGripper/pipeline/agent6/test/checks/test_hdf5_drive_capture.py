"""Reject an edited command before advancing a SAPIEN scene."""
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory

import h5py

from replay_issued_drive import ROOT, replay

sys.path.insert(0, str(ROOT / "pipeline/agent5/test/robotwin"))
from issued_drive_episode import attach


def main():
    fixture = ROOT / "outputs/experiments/cup-waypoint-motion-20261204"
    with TemporaryDirectory() as temp:
        episode = Path(temp) / "changed.hdf5"
        output = Path(temp) / "replay"
        copyfile(fixture / "a5a6/issued_drive_episode.hdf5", episode)
        with h5py.File(episode, "r+") as capture:
            capture["commands/issued_drive_targets"][0, 0] += 0.125
        try:
            replay(fixture / "package", episode, output)
        except ValueError as error:
            assert "captured command digest" in str(error), error
        else:
            raise AssertionError("replay accepted a modified command")
        assert not output.exists()

        hot3d = ROOT / "outputs/experiments/observed-hand-object-20261204/neighbor-ik-ab"
        observations = hot3d / "physics-b/episode.hdf5"
        combined = Path(temp) / "combined.hdf5"
        try:
            attach(observations, fixture / "a5a6/issued_drive_episode.hdf5", combined)
        except ValueError as error:
            assert "same pair and physical trace" in str(error), error
        else:
            raise AssertionError("attached drives from a different episode")
        assert not combined.exists()
        report = attach(observations, hot3d / "a5a6/issued_drive_episode.hdf5", combined)
        assert report["control_rows"] == 344 and report["drive_substeps"] == 6715
        with h5py.File(combined, "r") as verified:
            assert verified.attrs["trace_sha256"] == verified["issued_drives"].attrs["source_trace_sha256"]


if __name__ == "__main__":
    main()
