"""Compute URDF-mass COM and actual three-wheel support hull for low-crouch candidates."""
import hashlib, json, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

REPO=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper')
OUT=REPO/'examples/chairbottle/stage5-contact-luna-high-20261112/chair-r1-v5/low-crouch'
MAN=OUT/'independent_native_fk_candidates.json'

def pose_from_origin(node):
    if node is None:
        return np.eye(4)
    xyz=np.fromstring(node.get('xyz','0 0 0'),sep=' ')
    rpy=np.fromstring(node.get('rpy','0 0 0'),sep=' ')
    T=np.eye(4); T[:3,:3]=Rotation.from_euler('xyz',rpy).as_matrix(); T[:3,3]=xyz
    return T

def transform_points(T,P): return (T[:3,:3]@P.T).T+T[:3,3]

def main():
    manifest=json.loads(MAN.read_text()); urdf=Path(manifest['robot_urdf_path']); root=ET.parse(urdf).getroot()
    links={l.get('name'):l for l in root.findall('link')}
    masses={}; inertial={}; wheel_mesh={}
    for name,node in links.items():
        it=node.find('inertial')
        if it is not None:
            masses[name]=float(it.find('mass').get('value'))
            inertial[name]=pose_from_origin(it.find('origin'))
        if name.startswith('wheel_motor_link'):
            col=node.find('collision'); geo=col.find('geometry'); mesh=geo.find('mesh')
            path=(urdf.parent/mesh.get('filename')).resolve()
            m=trimesh.load(path,force='mesh',process=False)
            scale=np.fromstring(mesh.get('scale','1 1 1'),sep=' '); m.vertices*=scale
            Tcol=pose_from_origin(col.find('origin'))
            wheel_mesh[name]=(m.vertices.copy(),Tcol,path)
    report=[]
    for c in manifest['candidates']:
        linkT={n:np.asarray(T,float) for n,T in c['link_world_transforms'].items()}
        com_pts=[]; com_mass=[]
        for name,mass in masses.items():
            if name not in linkT: continue
            T=linkT[name]@inertial[name]
            com_pts.append(T[:3,3]); com_mass.append(mass)
        com_pts=np.asarray(com_pts); com_mass=np.asarray(com_mass)
        robot_com=(com_pts*com_mass[:,None]).sum(0)/com_mass.sum()
        payload=np.asarray(c['target_pad_world_position_m'],float)-np.array([0.,0.,.055])
        total_com=(robot_com*com_mass.sum()+payload*.08)/(com_mass.sum()+.08)
        contact_xy=[]; wheel_z={}; wheel_hash={}
        for name,(verts,Tcol,path) in wheel_mesh.items():
            T=linkT[name]@Tcol; world=transform_points(T,verts)
            zmin=float(world[:,2].min()); wheel_z[name]=zmin; wheel_hash[name]=hashlib.sha256(path.read_bytes()).hexdigest()
            contact_xy.extend(world[world[:,2]<=zmin+.0015,:2].tolist())
        hull=ConvexHull(np.asarray(contact_xy)); eq=hull.equations
        signed=-(eq[:,:2]@total_com[:2]+eq[:,2])/np.linalg.norm(eq[:,:2],axis=1)
        pt=np.asarray(c['target_pad_world_position_m'],float)
        report.append(dict(candidate_id=c['candidate_id'],support=c['support'],frame=c['source_frame'],
            robot_mass_kg=float(com_mass.sum()),robot_com_world_m=robot_com.tolist(),
            payload_assumption_kg=.08,payload_center_world_m=payload.tolist(),
            total_com_world_m=total_com.tolist(),wheel_contact_hull_xy_m=np.asarray(contact_xy)[hull.vertices].tolist(),
            com_min_signed_margin_with_payload_m=float(signed.min()),wheel_bottom_z_m=wheel_z,
            link_transform_names_match=sorted(set(masses)-set(linkT))==[],
            pad_z_residual_mm=float((c['actual_pad_position_m'][2]-pt[2])*1000),
            torso_absolute_deg=c['torso_absolute_deg'],torso_caps_deg=c['torso_abs_pitch_limits_deg'],
            wheel_mesh_sha256=wheel_hash))
    path=OUT/'support_com_audit.json'; path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
