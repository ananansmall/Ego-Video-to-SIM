"""Verify release-only edits against archived experimental code, then run regressions."""
import ast
import hashlib
import json
from pathlib import Path
import py_compile
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results/ik_agent_20261022'
index = json.loads((OUT/'frozen_source_index.json').read_text())

def executable_tree(data):
    tree = ast.parse(data)
    for node in ast.walk(tree):
        if hasattr(node, 'body') and isinstance(node.body,list):
            node.body = [child for child in node.body if not (
                isinstance(child,ast.Expr) and isinstance(child.value,ast.Constant)
                and isinstance(child.value.value,str))]
    return ast.dump(tree,include_attributes=False)

release = {}
for name, rec in index.items():
    current = Path(name).read_bytes()
    sha = hashlib.sha256(current).hexdigest()
    before = (OUT/rec['archive']).read_bytes()
    if sha != rec['sha256']:
        if Path(name).name == 'collision_config.py':
            assert executable_tree(current) == executable_tree(before), 'Physics code changed'
        elif Path(name).name == 'agentic_optimize.py':
            old_tree, new_tree = ast.parse(before), ast.parse(current)
            for tree in (old_tree,new_tree):
                tree.body = [n for n in tree.body if not (isinstance(n,ast.FunctionDef)
                              and n.name in ('canon','_code_fingerprint','key_of'))]
            assert ast.dump(old_tree,include_attributes=False) == ast.dump(new_tree,include_attributes=False)
        else:
            raise AssertionError(('Unexpected source drift',name))
    release[name] = dict(sha256=sha,experimental_sha256=rec['sha256'])
    if Path(name).is_relative_to(ROOT):
        py_compile.compile(name,doraise=True)
assets = json.loads((OUT/'asset_fingerprints_before_ab.json').read_text())
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==r['sha256'] for p,r in assets.items())
for script,extra,log in (
        ('test_ik_agent.py',[], 'release_checks.log'),
        ('replay_cache_identity.py',['--trace-dir',str(OUT)],'release_trace.log')):
    with (OUT/log).open('w') as handle:
        subprocess.run([sys.executable,str(ROOT/'scripts/analysis'/script),*extra],
                       stdout=handle,stderr=subprocess.STDOUT,check=True)
    assert 'PASS:' in (OUT/log).read_text()
(OUT/'release_manifest.json').write_text(json.dumps(dict(files=release,
    collision_executable_ast_identical=True, cache_edit_functions=['canon','_code_fingerprint','key_of'],
    physics_assets_unchanged=len(assets), full_trace_replay='PASS'),indent=2))
print('PASS: release diff scope, physics AST/assets, regressions and complete trace replay')
