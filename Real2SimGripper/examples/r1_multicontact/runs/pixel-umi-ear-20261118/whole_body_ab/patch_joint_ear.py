from pathlib import Path
p=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/r1_multicontact/runs/pixel-umi-ear-20261118/whole_body_ab/ear_joint_plan.py')
t=p.read_text()
old="    for x,y in zip(target,pair):\n        if not np.allclose(x@y,a['T_world_object'][len(np.where(np.all(target==x,axis=(1,2)))[0][0])],atol=1e-8):\n            break\n"
new="    if not np.allclose(target@pair,a['T_world_object'],atol=1e-8):\n        raise ValueError('frozen pad/object relation is inconsistent')\n"
assert old in t
t=t.replace(old,new)
p.write_text(t)
print('patched')
