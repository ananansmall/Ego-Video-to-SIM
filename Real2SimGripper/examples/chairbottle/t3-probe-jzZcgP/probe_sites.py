import json, numpy as np, trimesh
from pathlib import Path
from scipy.spatial.transform import Rotation
base=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/ras-r1.rdYfGP")
out=Path(__file__).resolve().parent
manifest=json.loads((base/"ras/source_manifest.json").read_text())
ids=np.array(manifest["extrinsic_source_frames"])
assert np.array_equal(np.load(base/"ras_map/ras_raw.npz")["source_frames"],ids), "map frame pairing mismatch"
ext=np.array([np.loadtxt(base/f"ras/extrinsics/{i}.txt") for i in range(len(ids))])
# Confirm world->camera metadata agrees with frozen map transforms.
raw=np.load(base/"ras_map/ras_raw.npz"); w2c=raw["w2c"]
A=np.array(json.loads((base/"ras/coordinate_alignment.json").read_text())["R"]); expected=np.einsum("nij,jk->nik",w2c[:,:3,:3],A.T); print("pairing n",len(ids),"exact source frame ids",np.array_equal(ids,raw["source_frames"]),"rot relation max abs",float(np.max(np.abs(ext[:,:3,:3]-expected))))
# Scene geometry and coordinate alignment.
scene=trimesh.load(base/"ras/final_scene.glb",force="scene",process=False)
cal=json.loads((base/"ras/coordinate_alignment.json").read_text()); A=np.array(cal["R"]); t=np.array(cal["t"])
meshes={}
for node in scene.graph.nodes_geometry:
 pose,name=scene.graph[node]; mesh=scene.geometry[name]
 if isinstance(mesh,trimesh.Trimesh):
  m=mesh.copy().apply_transform(pose); m.apply_transform(np.block([[A,t[:,None]],[np.zeros((1,3)),np.ones((1,1))]])); meshes[node]=m
for n,m in meshes.items(): print("AABB",n,"lo",np.round(m.bounds[0],3),"hi",np.round(m.bounds[1],3),"extent",np.round(m.extents,3))
# RAS bottle object observations by frame are encoded in map points at visible RGB pixels; fit scene bottle projected silhouette center/extent against image only is not possible without masks, so use AGILE hand positions as independent pick and release anchors after camera trajectory similarity is exposed as free-scale.
ef=np.load("/cto_studio/linzhengan/mano_ws/EgoFound3R/outputs/chairbottle/camera/traj_c2w.npy")
ag=np.load("/cto_studio/linzhengan/mano_ws/AGILE/output/chairbottle_v2/agile_right_targets_592.npz")
# Report local pick fit and held-out multi-site errors, documenting global similarity is not metric.
C=np.linalg.inv(ext)[:,:3,3]
# RAS camera centers from w2c; c2w translation
C=np.array([-e[:3,:3].T@e[:3,3] for e in ext]); Ef=ef[ids,:3,3]
def fit(X,Y):
 xm=X.mean(0); ym=Y.mean(0); U,S,V=np.linalg.svd((X-xm).T@(Y-ym)); d=np.linalg.det(V.T@U.T); R=V.T@np.diag([1,1,np.sign(d)])@U.T
 s=np.sum((R@(X-xm).T).T*(Y-ym))/np.sum((X-xm)**2); b=ym-s*R@xm
 return s,R,b,np.linalg.norm(s*(R@X.T).T+b-Y,axis=1)
# Separate train/holdout: map-derived camera centers fit to ef3r on early varied frames; evaluate unseen later frames.
train=np.isin(ids,[0,20,40,60,80,100,120,140,160,180,200,220,240,260,280,300,320,340,360,380,400,420,440,460,480,500])
test=~train
s,R,b,_=fit(C[train],Ef[train]); e=np.linalg.norm(s*(R@C[test].T).T+b-Ef[test],axis=1)
print("camera similarity early25 train scale",s,"holdout n",len(e),"pos p50/p95 mm",np.round(np.quantile(e,[.5,.95])*1000,1).tolist())
# Site regions: pick bottle object held at hand grasp neighborhood, final chair seat actual mesh footprint.
for n,m in meshes.items():
 if "white plastic chair" in n: chair=m
 if "plastic bottle" in n: bottle=m
print("chair vertices z quantiles",np.round(np.quantile(chair.vertices[:,2],[0,.1,.2,.5,.9,1]),3))
print("bottle extents",np.round(bottle.extents,3),"bottom",round(float(bottle.bounds[0,2]),3))
# gravity axis evidence from RAS alignment only; report RAS floor plane spread stored, versus inferred up direction.
up=A@np.array([0.,0.,1.]); print("alignment maps z-up to",np.round(up,3),"floor area",cal["method_detail"]["floor_area"],"floor mean residual mm",round(cal["method_detail"]["floor_mean_distance"]*1000,1))
(out/"probe_result.json").write_text(json.dumps({"frames":ids.tolist(),"camera_scale_fit":float(s),"camera_holdout_p50_mm":float(np.quantile(e,.5)*1000),"camera_holdout_p95_mm":float(np.quantile(e,.95)*1000)},indent=2))
