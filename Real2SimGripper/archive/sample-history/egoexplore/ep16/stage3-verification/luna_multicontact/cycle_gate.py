"""Per-object/support release authorization for continuous video replay."""

from dataclasses import dataclass


@dataclass
class ReleaseGate:
    """Call once per video frame with accumulated support impulse."""

    stable_frames: int = 3
    state: object = None
    width: float = 0.0
    request_window_frames: int = 2
    edge_frame: object = None
    pending: bool = False
    authorized: bool = False
    supported_frames: int = 0
    support_id: object = None
    last_frame: int = -1
    withdrawn: bool = False

    def update(self, frame, state, width, support_id, support_impulse,
               support_threshold, bilateral, withdrawal_clear):
        if frame != self.last_frame + 1:
            self.supported_frames = 0
        self.last_frame = frame
        state_changed = self.state is not None and state != self.state
        if state_changed:
            self.edge_frame = frame
        opening = width > self.width
        edge_recent = (self.edge_frame is not None
                       and frame-self.edge_frame < self.request_window_frames)
        if not self.pending and edge_recent and opening and not self.withdrawn:
            self.pending = True
            self.edge_frame = None
            self.support_id = support_id
            self.supported_frames = 0
        if self.pending and not self.authorized and width < self.width:
            self.pending = False
            self.supported_frames = 0
        if self.pending and not self.authorized:
            supported = (support_id == self.support_id and bilateral
                         and support_impulse >= support_threshold)
            self.supported_frames = self.supported_frames + 1 if supported else 0
            self.authorized = self.supported_frames >= self.stable_frames
        release = self.authorized and not withdrawal_clear
        if self.authorized and withdrawal_clear:
            self.pending = self.authorized = False
            self.withdrawn = True
            self.supported_frames = 0
        elif self.withdrawn and width < self.width:
            self.withdrawn = False
        self.state, self.width = state, width
        return release


class CycleGates:
    """Maintain independent release history for each object/support pair."""

    def __init__(self, stable_frames=3):
        self.stable_frames = stable_frames
        self.gates = {}

    def update(self, object_id, support_id, frame, state, width,
               support_impulse, support_threshold, bilateral, withdrawal_clear):
        key = (object_id, support_id)
        gate = self.gates.setdefault(key, ReleaseGate(self.stable_frames))
        return gate.update(frame, state, width, support_id, support_impulse,
                           support_threshold, bilateral, withdrawal_clear)


class PairReleaseAdapter:
    """Bind pair rows to physical support-contact summaries.

    Pair fields: grip_states[N], grip[N,2], object_ids[N], support_ids[N].
    Contact maps use (object_id, support_id) keys.
    """

    def __init__(self, targets, stable_frames=3):
        for field in ("grip_states", "grip", "object_ids", "support_ids"):
            if field not in targets:
                raise ValueError("pair is missing " + field)
        n = len(targets["grip_states"])
        if any(len(targets[field]) != n for field in
               ("grip", "object_ids", "support_ids")):
            raise ValueError("pair cycle fields must have equal frame counts")
        self.targets = targets
        self.gates = CycleGates(stable_frames)

    def update(self, frame, support_impulses, support_thresholds, bilateral,
               withdrawal_clear):
        object_id = self.targets["object_ids"][frame].item()
        support_id = self.targets["support_ids"][frame].item()
        if support_id in ("", None):
            return False
        key = (object_id, support_id)
        return self.gates.update(
            object_id, support_id, frame, self.targets["grip_states"][frame].item(),
            float(max(self.targets["grip"][frame])),
            support_impulses.get(key, 0.0), support_thresholds[key],
            bilateral.get(key, False), withdrawal_clear)


def self_check():
    # A one-frame delay between the state edge and opening target is valid.
    gate = ReleaseGate(stable_frames=3)
    assert not gate.update(0, 1, .01, 1, 0., 1., False, False)
    assert not gate.update(1, 2, .01, 1, .8, 1., True, False)
    assert not gate.update(2, 2, .02, 1, .8, 1., True, False)
    assert not gate.update(3, 2, .02, 1, 1.1, 1., True, False)
    assert not gate.update(4, 2, .02, 1, 1.1, 1., True, False)
    assert gate.update(5, 2, .02, 1, 1.1, 1., True, False)

    # A stale candidate expires instead of authorizing an unrelated late open.
    gate = ReleaseGate(stable_frames=3)
    assert not gate.update(0, 1, .01, 1, 0., 1., False, False)
    assert not gate.update(1, 2, .01, 1, 1.2, 1., True, False)
    assert not gate.update(2, 2, .01, 1, 1.2, 1., True, False)
    assert not gate.update(3, 2, .02, 1, 1.2, 1., True, False)
    assert not gate.update(4, 2, .02, 1, 1.2, 1., True, False)

    # A same-frame transition/opening waits for three consecutive
    # frames of bilateral object contact and sufficient support impulse.
    gate = ReleaseGate(stable_frames=3)
    assert not gate.update(0, 1, .01, 1, 0., 1., False, False)
    assert not gate.update(1, 2, .02, 1, 1.2, 1., True, False)
    assert not gate.update(2, 2, .02, 1, 1.2, 1., True, False)
    assert gate.update(3, 2, .02, 1, 1.2, 1., True, False)
    assert gate.update(4, 2, .02, 1, 1.2, 1., True, False)
    assert not gate.update(5, 2, .02, 1, 0., 1., False, True)

    # A support gap breaks accumulation; no support never authorizes.
    gate = ReleaseGate(stable_frames=3)
    assert not gate.update(0, 1, .01, 1, 0., 1., False, False)
    assert not gate.update(1, 2, .02, 1, 1.2, 1., True, False)
    assert not gate.update(2, 2, .02, 1, 0., 1., True, False)
    assert not gate.update(3, 2, .02, 1, 1.2, 1., True, False)
    assert not gate.update(4, 2, .02, 1, 1.2, 1., True, False)
    assert gate.update(5, 2, .02, 1, 1.2, 1., True, False)
    assert not gate.update(6, 2, .01, 1, 0., 1., False, True)

    # Support identity is bound at request time.
    gate = ReleaseGate(stable_frames=3)
    assert not gate.update(0, 1, .01, 1, 0., 1., False, False)
    assert not gate.update(1, 2, .02, 1, 1.2, 1., True, False)
    assert not gate.update(2, 2, .02, 2, 1.2, 1., True, False)
    assert not gate.update(3, 2, .02, 2, 1.2, 1., True, False)
    assert not gate.update(4, 2, .02, 2, 1.2, 1., True, False)
    assert not gate.update(5, 2, .02, 1, 1.2, 1., True, False)
    assert not gate.update(6, 2, .02, 1, 1.2, 1., True, False)
    assert gate.update(7, 2, .02, 1, 1.2, 1., True, False)


if __name__ == "__main__":
    self_check()
    print("cycle gate self-check passed")

