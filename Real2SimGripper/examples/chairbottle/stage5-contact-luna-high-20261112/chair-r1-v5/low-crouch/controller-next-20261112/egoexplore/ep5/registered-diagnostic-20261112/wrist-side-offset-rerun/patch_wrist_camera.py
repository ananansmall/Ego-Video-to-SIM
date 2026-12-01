from pathlib import Path
src=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5/registered-diagnostic-20261112/wrist-render-rerun/cb_large_range_sim_wrist.py")
out=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch/controller-next-20261112/egoexplore/ep5/registered-diagnostic-20261112/wrist-side-offset-rerun")
out.mkdir(parents=True,exist_ok=True)
s=src.read_text()
old="        _wr = Rot.from_quat([_wp.q[1], _wp.q[2], _wp.q[3], _wp.q[0]])\n        wrist.entity.set_pose(rg.look_at_pose(_wp.p + _wr.apply([-0.12, 0.0, 0.025]),\n                                              _wp.p + _wr.apply([0.26, 0.0, 0.025])))"
new="        _local_wrist = rg.look_at_pose([0.005, -0.095, 0.085], [rg.PAD_FWD, 0.0, -0.012])\n        wrist.entity.set_pose(_wp * _local_wrist)"
assert old in s
(out/"cb_large_range_sim_wrist.py").write_text(s.replace(old,new))
print(out)

