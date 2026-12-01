import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results/ik_agent_20261022'
sys.path.insert(0,str(ROOT/'scripts'))
import agentic_optimize as AO
import pipeline as PIPE

load = lambda name: json.loads((OUT/name).read_text())
cache = AO.load_cache()
audit = load('release_cache_migration.json')
assert len(cache)==audit['after']==audit['historical_keys_retained']+audit['new_measured_keys']
for cfg,expected in ((PIPE.load_task(str(ROOT/'configs/duck_to_plate.json')),1),
                     (load('with_gt.json')['cfg'],7)):
    PIPE.apply_adapters(cfg)
    AO.TASK_CFG,AO.ROBOT_NAME = cfg,cfg['robot']['name']
    AO.COLLISION_TAG = cfg['sim']['collision']['mode']
    assert sum(AO.cache_matches(k,v) for k,v in cache.items())==expected
    best = AO.best_cached(cache)
    if cfg['tuning']['ik_seeds']==16:
        assert best['metrics']==audit['selected']['best_metrics']
    else:
        assert best['metrics']==load('with_gt.json')['best']['metrics']
assets=load('asset_fingerprints_before_ab.json')
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v['sha256'] for p,v in assets.items())
(OUT/'final_state_check.json').write_text(json.dumps(dict(status='PASS',cache_records=len(cache),
    active_default16_records=1,active_search4_records=7,physical_assets_unchanged=len(assets)),indent=2))
print('PASS: final cache identities, active-profile best selection and physical assets')
