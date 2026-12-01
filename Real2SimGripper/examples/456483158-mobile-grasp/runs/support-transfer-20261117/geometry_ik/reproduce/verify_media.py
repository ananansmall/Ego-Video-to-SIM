import imageio.v2 as i
from pathlib import Path
p=Path('examples/456483158-mobile-grasp/runs/support-transfer-20261117/geometry_ik/gap_comp_7p57mm_corrected/render')
for n in ['four_views.mp4','robot_fpv.mp4','source_and_sim.mp4']:
 r=i.get_reader(p/n); print(n,r.get_meta_data(), 'frame0',r.get_data(0).shape,'last',r.get_data(r.count_frames()-1).shape,'count',r.count_frames());r.close()
