import json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pipeline.agent3.stage2.replay_multicontact import bp,rg,_build_scene,add_supports,resolved_supports

pkg=Path(sys.argv[1]); data=json.load(open(sys.argv[2]))
geom=json.loads((pkg/'geometry.json').read_text()); select=data['selected']
scene,robot=_build_scene()
support=resolved_supports(pkg,geom['supports'])
mat=scene.create_physical_material(1.,.9,0.)
add_supports(scene,support,mat,geom.get('support_height_m',.045))
yaw=Rotation.from_quat(np.asarray(rg.R1_BASE_Q)[[1,2,3,0]]).as_euler('xyz')[2]
robot.set_root_pose(bp.se2_pose(*(np.asarray(select['world_se2'])-np.r_[rg.R1_BASE_P[:2],yaw])))
joints=robot.get_active_joints()
cols=[data['joint_names'].index(j.get_name()) for j in joints]
names={link.get_name() for link in robot.get_links()}
rows=[]
for waypoint,target in zip(select['waypoints'],data['lower_world_pad']):
    q=np.asarray(waypoint['q_rad'])[cols]
    robot.set_qpos(q)
    robot.set_qvel(np.zeros(len(q)))
    for j,v in zip(joints,q):
        j.set_drive_property(stiffness=35000.,damping=3000.,force_limit=5000.)
        j.set_drive_target(v)
    link=robot.find_link_by_name('right_gripper_link')
    pad=link.get_pose().to_transformation_matrix()
    pad[:3,3]+=rg.PAD_FWD*pad[:3,0]
    np.testing.assert_allclose(pad,np.asarray(target),atol=2e-5,rtol=0)
    scene.step()
    def implicated(contact):
        pair=[body.get_entity().get_name() for body in contact.bodies]
        if not all(a in names for a in pair) and any(a in support for a in pair):
            if any(a in names for a in pair) and any(np.linalg.norm(p.impulse)>1e-6 for p in contact.points):
                return pair
        if all(a in names for a in pair) and any(np.linalg.norm(p.impulse)>1e-6 for p in contact.points):
            if not all('finger_link' in n for n in pair):
                return pair
    hits=[implicated(c) for c in scene.get_contacts()]
    rows.append([v for v in hits if v is not None])
print(json.dumps({'samples':len(rows),'contact_link_pairs':rows,'passed':not any(rows)},indent=2))
