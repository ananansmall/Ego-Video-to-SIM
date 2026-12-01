from pathlib import Path
p=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/examples/chairbottle/chair-full-luna-20261116/replay_multicycle.py')
s=p.read_text()
old="ROOT = Path(__file__).resolve().parents[3]\nsys.path.insert(0, str(ROOT / 'scripts/compat'))"
new="ROOT = Path(__file__).resolve().parents[3]\nsys.path.insert(0, str(ROOT / 'examples/456483158-mobile-grasp/scene_agile'))\nsys.path.insert(0, str(ROOT / 'scripts/compat'))"
assert s.count(old)==1
p.write_text(s.replace(old,new))