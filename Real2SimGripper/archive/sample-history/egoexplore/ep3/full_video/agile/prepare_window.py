import csv, json, hashlib, subprocess
from pathlib import Path
root=Path("/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/egoexplore/ep3/full_video/agile")
source=Path("/cto_studio/linzhengan/dataset/EgoExplorer/dataset/lerobot/videos/observation.images.camera_0/chunk-000/file-002.mp4")
start,end=107.0,126.5
contacts=[109.5,121.5]
pts=[float(row[0]) for row in csv.reader(open(root/"source_pts.csv")) if row and row[0].strip()]
selected=[(i,t) for i,t in enumerate(pts) if start <= t < end]
assert selected
first,last=selected[0][0],selected[-1][0]
out=root/"source_window.mp4"
subprocess.run(["/home/linzhengan/miniconda3/envs/hawor/bin/ffmpeg","-y","-v","error","-i",str(source),"-vf",f"select=between(n\\,{first}\\,{last})","-vsync","0","-an","-c:v","libx264","-preset","veryfast","-crf","18","-r","30000/1001",str(out)],check=True)
# run_ee_window subsamples every third 29.97-fps window frame before 10-fps ACE/SAM3.
sub=[(j,t) for j,(i,t) in enumerate(selected) if j%3==0]
contact_idx=[]
for c in contacts:
 k=min(range(len(sub)),key=lambda q:abs(sub[q][1]-c))
 contact_idx.append({"source_time_s":contacts[len(contact_idx)],"window_10fps_index":k,"source_frame_index":selected[sub[k][0]][0],"source_time_actual_s":sub[k][1]})
manifest={"source_video":str(source),"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"window_start_observed_s":start,"window_end_observed_s":end,"source_frame_first":first,"source_frame_last":last,"source_frame_indices":[i for i,_ in selected],"source_timestamps_s":[t for _,t in selected],"contact_events":contact_idx,"contact_index_provenance":"nearest 10fps sampled decoded source PTS to annotated contact onset; source video visually inspected"}
(root/"source_frame_map.json").write_text(json.dumps(manifest,indent=2)+"\\n")
print(json.dumps({k:v for k,v in manifest.items() if k not in ("source_frame_indices","source_timestamps_s")},indent=2))
