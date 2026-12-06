import argparse
import csv
import hashlib
import json
import runpy
import subprocess
from pathlib import Path
from types import SimpleNamespace

import cv2
import imageio_ffmpeg
import numpy as np

ap = argparse.ArgumentParser(description='Render synchronized HOT3D source, SVD target, actual-Q FK and errors')
for name in ('repo','package','poses','rows','source','cameras','out'):
    ap.add_argument(name, type=Path)
ap.add_argument('--trails', action='store_true',
                help='draw same-camera right target (black) and actual-Q FK (red) paths')
a = ap.parse_args()
cv2.setNumThreads(1)
s = runpy.run_path(str(a.repo/'pipeline/agent3/stage0/stage0_render.py'))
scene,robot = s['_build_scene']()
geometry = a.package / 'geometry.json'
g = json.loads(geometry.read_text())
_, supports = s['build_world'](scene, SimpleNamespace(geometry=geometry,support_names=None,scene_asset_dir=None),None,None)
spec, = g['objects'].values()
actor = s['add_object'](scene,a.package/spec['mesh'],a.package/spec['texture'] if spec.get('texture') else None)
z = dict(np.load(a.poses))
c = dict(np.load(a.cameras))
with a.rows.open() as f:
    rows = list(csv.DictReader(f))
frames = z['frames']
np.testing.assert_array_equal(frames,c['source_frames'])
np.testing.assert_array_equal(frames,[int(row['source_frame']) for row in rows])
assert np.all(c['valid'])
if 'video_sha256' in c:
    assert hashlib.sha256(a.source.read_bytes()).hexdigest() == str(c['video_sha256'])
v = cv2.VideoCapture(str(a.source))
assert v.isOpened()
assert int(v.get(cv2.CAP_PROP_FRAME_COUNT)) == len(frames)
fps = v.get(cv2.CAP_PROP_FPS)
W,H = 704,512
S = H-72
cam = s['camera'](scene,'axis_detail',[0,0,1],[2,-1,1.7],W,H,49)
colors = [(75,105,255),(85,232,110),(245,175,56)]  # BGR
white=(251,250,245)
light=(205,213,228)
dark=(26,29,38)
muted=(110,126,145)
side_colors = {'left':(250,179,91),'right':(133,244,226)}

def txt(img, val, p, scale=.62, color=white, thickness=1):
    cv2.putText(img, val, p, cv2.FONT_HERSHEY_DUPLEX, scale, color, thickness, cv2.LINE_AA)

def header(img, val):
    cv2.rectangle(img,(0,0),(W,36),dark,-1)
    txt(img,val,(14,25),.66,white,1)

def source_project(i, points):
    T = c['T_world_camera'][i]
    local = (points - T[:3,3]) @ T[:3,:3]
    pix = local @ c['K'][i].T
    pixels = pix[:,:2] / np.maximum(1e-9,pix[:,2:])
    pixels *= S/H
    pixels += [(W-S)//2, 36]
    return pixels, local[:,2] > 1e-6

def plot_axes(img,M,project,side,length):
    p = M[:3,3]
    points = np.r_[p[None,:],p[None,:]+length*M[:3,:3].T]
    xy, valid = project(points)
    if not valid[0]:
        return
    xy = np.rint(xy).astype(int)
    center = tuple(xy[0])
    cv2.circle(img,center,7,(13,15,18),-1,cv2.LINE_AA)
    cv2.circle(img,center,4,side_colors[side],-1,cv2.LINE_AA)
    for j,color in enumerate(colors,1):
        if valid[j]:
            end = tuple(xy[j])
            cv2.arrowedLine(img,center,end,(20,20,25),6,cv2.LINE_AA,tipLength=.24)
            cv2.arrowedLine(img,center,end,color,3,cv2.LINE_AA,tipLength=.24)
    offset = -22 if side=='left' else 9
    point = center[0]+offset, center[1]-8
    txt(img,side[0].upper(),point,.55,(18,18,22),3)
    txt(img,side[0].upper(),point,.55,side_colors[side])

def strip(img,labels):
    cv2.rectangle(img,(0,H-36),(W,H),dark,-1)
    for val,x,col in labels:
        txt(img,val,(x,H-12),.52,col)

def plot_trail(img, transforms, valid, upto, project, color):
    points = np.asarray(transforms[:upto + 1, :3, 3], float)
    xy, inside = project(points)
    visible = np.asarray(valid[:upto + 1], bool) & inside & np.isfinite(xy).all(axis=1)
    for j in range(1, len(points)):
        if visible[j-1] and visible[j]:
            cv2.line(img, tuple(np.rint(xy[j-1]).astype(int)),
                     tuple(np.rint(xy[j]).astype(int)), color, 2, cv2.LINE_AA)

def trail_legend(img):
    cv2.rectangle(img,(0,H-36),(W,H),dark,-1)
    cv2.line(img,(14,H-13),(45,H-13),(238,240,244),6,cv2.LINE_AA)
    cv2.line(img,(14,H-13),(45,H-13),(0,0,0),3,cv2.LINE_AA)
    txt(img,'Right target',(54,H-9),.46,white)
    cv2.line(img,(176,H-13),(207,H-13),(0,0,255),3,cv2.LINE_AA)
    txt(img,'Right actual FK',(216,H-9),.46,white)
    txt(img,'Same camera  |  kinematic only',(405,H-9),.42,light)

def point_marker(canvas, xy):
    center=tuple(np.rint(xy).astype(int))
    cv2.circle(canvas,center,7,white,2,cv2.LINE_AA)

def chart(img, col, i, xy, y_max, color):
    x,y,w,h=xy
    values=np.array([float(r[col]) for r in rows])
    good=np.isfinite(values)
    points=np.stack([x+w*frames/(len(frames)-1),y+h-h*values/y_max],axis=1)
    for k in range(1,len(frames)):
        if good[k-1] and good[k]:
            cv2.line(img, tuple(points[k-1].astype(int)),tuple(points[k].astype(int)),color,2,cv2.LINE_AA)
    if good[i]:
        point_marker(img,points[i])

def details(i):
    r=rows[i]
    img=np.full((H,W,3),(32,37,47),np.uint8)
    header(img,'4   Target to actual FK  /  same source frame')
    txt(img,f"F{i:03d}  |  {r['phase']}  |  {'Selection' if i<120 else 'Same-clip holdout'}",(18,69),.9,white,2)
    txt(img,'Phase from source timing evidence',(19,96),.47,light)
    for y, side in [(143,'left'),(196,'right')]:
        valid=r[f'{side}_valid']=='True'
        txt(img,side.capitalize(),(18,y),.65,side_colors[side],2)
        if not valid:
            preposition = (side == 'left' and 'left_preposition_mask' in z
                           and bool(z['left_preposition_mask'][i]))
            txt(img,'Preposition only  |  unobserved  |  no contact' if preposition
                else 'Occluded / missing official observation',(100,y),.48 if preposition else .56,light)
            continue
        p=float(r[f'{side}_fk_pos_mm'])
        o=float(r[f'{side}_fk_orientation_deg'])
        x,y_err,zerr=[float(r[f'{side}_svd_to_fk_{axis}_deg']) for axis in ('entry','closure','normal')]
        txt(img,f'{p:5.1f} mm  |  {o:5.1f} deg',(103,y),.54)
        for cx,val,label,col in zip([349,464,582],[x,y_err,zerr],['Entry','Closure','Normal'],colors):
            txt(img,f'{label} {val:.0f} deg',(cx,y),.42,col)
        limit=r[f'{side}_closest_URDF_arm_joint'].rsplit('_',1)[1]
        margin=float(r[f'{side}_min_arm_URDF_margin_deg'])
        txt(img,f'Nearest mechanical limit   {limit}  |  {max(0.,margin):.2f} deg margin',(104,y+23),.46,light)
    txt(img,'Geodesic orientation error across the clip',(19,250),.55)
    x,y,w,h=61,270,615,155
    for deg in [0,30,60,90,120]:
        v=y+h-h*deg/120
        cv2.line(img,(x,int(v)),(x+w,int(v)),muted,1,cv2.LINE_AA)
        txt(img,str(deg),(16,int(v)+4),.43,light)
    t=x+w*i/(len(frames)-1)
    split=x+w*120/(len(frames)-1)
    cv2.line(img,(int(split),y),(int(split),y+h),(93,120,175),1,cv2.LINE_AA)
    cv2.line(img,(int(t),y),(int(t),y+h),white,1,cv2.LINE_AA)
    for side in ('left','right'):
        chart(img,f'{side}_fk_orientation_deg',i,(x,y,w,h),120,side_colors[side])
    txt(img,'F000',(x,y+h+25),.46,light)
    txt(img,'F120',(int(split)-18,y+h+25),.46,light)
    txt(img,'F149',(x+w-40,y+h+25),.46,light)
    strip(img,[('Axes:  X entry',14,colors[0]),('Y closure',171,colors[1]),('Z normal',306,colors[2]),
               ('Kinematics only',526,white)])
    return img

output = a.out
output.parent.mkdir(exist_ok=True,parents=True)
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
cmd=[ffmpeg,'-y','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{2*W}x{2*H}',
     '-r',f'{fps:g}','-i','-','-an','-c:v','libx264','-preset','fast','-crf','17','-pix_fmt','yuv420p',str(output)]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
    for i in frames:
        found, src = v.read()
        assert found and src.shape[:2] == (H,H),(i,src.shape if found else 'missing')
        src_panel=np.full((H,W,3),dark,np.uint8)
        src_panel[36:H-36,(W-S)//2:(W+S)//2]=cv2.resize(src,(S,S),interpolation=cv2.INTER_AREA)
        robot.set_root_pose(s['base_pose'](*z['base'][i]))
        robot.set_qpos(z['q'][i])
        actor.set_pose(s['pose'](z['object'][i]))
        pts=[z['object'][i,:3,3]]
        for side in ('left','right'):
            if z[f'{side}_valid'][i]:
                pts.extend([z[f'{side}_{kind}'][i,:3,3] for kind in ('target','fk')])
            elif side == 'left' and 'left_preposition_mask' in z and z['left_preposition_mask'][i]:
                pts.append(z['left_fk'][i,:3,3])
        center=np.mean(pts,axis=0)
        heading=np.r_[z['base'][i,:2],center[2]]-center
        heading=heading / np.linalg.norm(heading)
        flank=np.array([heading[1],-heading[0],0.])
        eye=center+.72*heading+.93*flank+np.array([0,0,.52])
        cam.entity.set_pose(s['rg'].look_at_pose(eye,center))
        scene.update_render()
        cam.take_picture()
        background=np.uint8(255*np.clip(cam.get_picture('Color')[:,:,:3],0,1))[:,:,::-1].copy()
        target=(.48*background+(.52*np.array([40,48,62]))).astype(np.uint8)
        actual=background
        project=lambda pts:s['project'](cam,pts)
        if a.trails:
            plot_trail(actual,z['right_target'],z['right_valid'],i,project,(0,0,0))
            plot_trail(actual,z['right_fk'],z['right_valid'],i,project,(0,0,255))
        for side in ('left','right'):
            if not z[f'{side}_valid'][i]:
                if side == 'left' and 'left_preposition_mask' in z and z['left_preposition_mask'][i]:
                    plot_axes(actual,z['left_fk'][i],project,side,.12)
                continue
            plot_axes(src_panel,z[f'{side}_source'][i],lambda pts:source_project(i,pts),side,.055)
            plot_axes(target,z[f'{side}_target'][i],project,side,.12)
            plot_axes(actual,z[f'{side}_fk'][i],project,side,.12)
        header(src_panel,'1   Original RGB upright  /  official MANO axes')
        strip(src_panel,[('214-1 rectified + CW90',14,light),('L and R label the source hands',383,light)])
        header(target,'2   Retarget  /  frozen weighted SVD pad axes')
        strip(target,[('Targets over a dimmed baseline scene',14,light),('Same world camera as FK',463,light)])
        header(actual,'3   Actual joint command  /  R1 pad FK axes' +
               (' + same-camera right-hand trails' if a.trails else ''))
        if a.trails:
            trail_legend(actual)
        else:
            strip(actual,[('SAPIEN forward kinematics',14,light),('No physics stepping',499,light)])
        frame=np.concatenate([np.concatenate([src_panel,target],axis=1),np.concatenate([actual,details(i)],axis=1)],axis=0)
        ff.stdin.write(frame.tobytes())
        if i in (0,12,28,29,85,110,117,118,130,149):
            cv2.imwrite(str(output.with_name(f'four_view_F{i:03d}.png')),frame)
    ff.stdin.close()
    assert ff.wait()==0
assert not v.read()[0]
v.release()
verify=cv2.VideoCapture(str(output))
n=0
while True:
    ok, image=verify.read()
    if not ok:
        break
    assert image.shape[:2]==(2*H,2*W)
    n+=1
assert n==len(frames),(n,len(frames))
print(f'{output} fully decoded {n} frames at {verify.get(cv2.CAP_PROP_FPS):g} fps, {2*W}x{2*H}')
