"""Create a review bundle with current sources, measured evidence and a checked patch."""
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results/ik_agent_20261022'
assert (OUT/'release_cache_migration.json').exists()
files = [
    'scripts/robotwin_r1_duck_grasp.py','scripts/task_config.py','scripts/pipeline.py',
    'scripts/agentic_optimize.py','scripts/agent_tools.py','scripts/agentic_agent.py',
    'scripts/collision_config.py','configs/duck_to_plate.json',
    'README.md','scripts/README.md','CHANGE_LOG.md','llm-agent-project-learnings.md',
    'docs/05_示范真值与创新点.md','docs/07_文件结构与职责.md','docs/08_IK与Agent受控实验.md',
    'docs/plans/2026-10-22-ik-agent.md',
    'docs/09_阶段总结与下一步.md',
]
files += ['scripts/analysis/'+name+'.py' for name in (
    'ik_benchmark','ik_convergence_probe','probe_pinocchio','quarantine_cache',
    'agent_gt_ab','coordinate_baseline','verify_agent_candidate','test_ik_agent',
    'replay_cache_identity')]
subprocess.run(['git','diff','--check','--',*files],cwd=ROOT,check=True)
chunks = []
with tempfile.TemporaryDirectory(prefix='ik_agent_patch_',dir=ROOT/'work') as temp:
    base = Path(temp)
    subprocess.run(['git','init','-q',temp],check=True)
    for rel in files:
        if rel=='scripts/robotwin_r1_duck_grasp.py':
            old = (OUT/'solver_before.py').read_text()
            exists = True
        else:
            got = subprocess.run(['git','show','HEAD:'+rel],cwd=ROOT,capture_output=True)
            old = got.stdout.decode() if got.returncode==0 else ''
            exists = got.returncode==0
        if exists:
            path = base/rel
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(old)
        new = (ROOT/rel).read_text()
        if old != new:
            chunks.append('diff --git a/'+rel+' b/'+rel+'\n')
            if not exists:
                chunks.append('new file mode 100644\n')
            for line in difflib.unified_diff(old.splitlines(keepends=True),new.splitlines(keepends=True),
                    fromfile='a/'+rel if exists else '/dev/null',tofile='b/'+rel):
                chunks.append(line if line.endswith('\n') else line+'\n\\ No newline at end of file\n')
    patch = OUT/'changes.patch'
    patch.write_text(''.join(chunks))
    subprocess.run(['git','apply','--check',str(patch)],cwd=base,check=True)

manifest = {rel:hashlib.sha256((ROOT/rel).read_bytes()).hexdigest() for rel in files}
(OUT/'delivery_checks.json').write_text(json.dumps(dict(git_diff_check='PASS',
    patch_apply_check='PASS',patch_base='HEAD except grasp solver uses exact pre-task solver_before.py',
    source_sha256=manifest),indent=2))
archive = ROOT/'work/Real2SimGripper_ik_agent_20261022.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for rel in files:
        z.write(ROOT/rel,'source/'+rel)
    z.write(OUT/'REPORT.md','IK与Agent修改测试报告.md')
    for path in sorted(OUT.iterdir()):
        if path.is_file():
            z.write(path,'data/'+path.name)
    for name in ('agentic_optimize_cache.json','agentic_optimize_best.json','agentic_agent_best.json'):
        z.write(ROOT/'results'/name,'data/final_'+name)
    # The external model server source stays in the remote evidence archive.
    index = json.loads((OUT/'frozen_source_index.json').read_text())
    for name,record in index.items():
        if Path(name).is_relative_to(ROOT):
            z.write(OUT/record['archive'],'data/'+record['archive'])
print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,
    sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),source_files=len(files)),indent=2))
