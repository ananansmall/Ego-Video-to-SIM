"""Stage only the reviewed IK/Agent version and its experiment evidence."""
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'results/ik_agent_20261022'
checks=json.loads((OUT/'delivery_checks.json').read_text())
files=list(checks['source_sha256'])
files += ['results/'+name for name in ('agentic_optimize_cache.json','agentic_optimize_best.json','agentic_agent_best.json')]
index=json.loads((OUT/'frozen_source_index.json').read_text())
external={str(OUT/v['archive']) for k,v in index.items() if not Path(k).is_relative_to(ROOT)}
files += [str(p.relative_to(ROOT)) for p in OUT.rglob('*') if p.is_file()
          and p.suffix in ('.json','.md','.log','.txt','.ply','.py','.patch') and str(p) not in external]
files=sorted(set(files))
assert not any(p.startswith('work/') or 'hawor_to_traj' in p or 'large_range_track' in p for p in files)
existing=set(subprocess.check_output(['git','diff','--cached','--name-only','-z'],cwd=ROOT).decode().split('\0'))-{''}
assert existing <= set(files), 'Unrelated staged files must be preserved outside this commit'
subprocess.run(['git','add','-f','--',*files],cwd=ROOT,check=True)
# Raw logs/patch context and archived source retain exact bytes, including whitespace.
subprocess.run(['git','diff','--cached','--check','--',*checks['source_sha256']],cwd=ROOT,check=True)
staged=subprocess.check_output(['git','diff','--cached','--name-only','-z'],cwd=ROOT).decode().split('\0')
staged={p for p in staged if p}
assert staged <= set(files)
message='''fix(ik-agent): 接通 IK 档位并归档 GT 受控实验

验收默认恢复 16 seeds，agent 搜索默认 4；tuning.ik_seeds 接通三个求解调用。
隔离十条合成 knock 缓存，并按任务/GT、碰撞设置、代码与 seeds 隔离真实结果。
补全 GT 厘米误差与受控隐藏开关，修复邻域截断及重复/无效工具空转。
保留完整原始评测和负结果：未达 600s/0.077，两组 GT 输入最终同解。
增加醒目的阶段总结与下一步，冻结此版，不再追加昂贵实验。

验证：配置/缓存/循环回归，三组 15 次已存轨迹与 8 条 prompt 精确重放，
12 源码/9 资产冻结核对，物理 AST、最终缓存、diff 与补丁应用检查通过。
'''
(ROOT/'work/ik_agent_commit_message.txt').write_text(message)
(ROOT/'work/staged_version_files.json').write_text(json.dumps(sorted(staged),indent=2))
print('Staged',len(staged),'reviewed files;',sum((ROOT/p).stat().st_size for p in staged),'bytes')
print('External model service source omitted; unrelated working-tree changes retained')
