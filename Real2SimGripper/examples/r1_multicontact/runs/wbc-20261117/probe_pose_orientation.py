from pathlib import Path
import sys
p=Path("examples/r1_multicontact/replay_multicontact.py").resolve()
sys.path.insert(0,str(p.parent))
s=p.read_text()
assert s.count("w_pos=42., w_ori=4.")==1
exec(compile(s.replace("w_pos=42., w_ori=4.","w_pos=42., w_ori=10."),str(p),"exec"),
    {"__file__":str(p),"__name__":"__main__"})
