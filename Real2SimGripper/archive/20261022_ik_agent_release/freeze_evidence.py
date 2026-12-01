"""Validate and archive the experimental sources before post-experiment corrections."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results/ik_agent_20261022'
assert (OUT / 'all_experiments_complete.txt').exists()
if (OUT/'noearly_runtime_context.json').exists():
    assert 'BENCH_RESULT' in (OUT/'ik16_noearly_parallel.log').read_text()
    assert 'ALREADY_COMPLETE' in (OUT/'ik16_noearly.log').read_text()
    assert json.loads((OUT/'benchmark_lock_check.json').read_text())['exclusive_lock_held']
manifest = json.loads((OUT / 'experiment_code_manifest.json').read_text())
assets = json.loads((OUT / 'asset_fingerprints_before_ab.json').read_text())
archive = OUT / 'frozen_source'
archive.mkdir(exist_ok=True)
index = {}
for i, (name, sha) in enumerate(manifest['files'].items()):
    data = Path(name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == sha, name
    target = archive / f'{i:02}_{Path(name).name}'
    if target.exists():
        assert target.read_bytes() == data
    else:
        target.write_bytes(data)
    index[name] = {'archive': str(target.relative_to(OUT)), 'sha256': sha}
for name, record in assets.items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == record['sha256'], name
(OUT / 'frozen_source_index.json').write_text(json.dumps(index, indent=2))
subprocess.run([sys.executable, str(ROOT/'work/generate_report.py')], check=True)
(OUT / 'frozen_verification.json').write_text(json.dumps({
    'source_files_unchanged': len(index), 'physical_assets_unchanged': len(assets),
    'phase': 'before release cache-identity and documentation corrections',
}, indent=2))
print('PASS: frozen source and asset evidence archived; measured report generated')
