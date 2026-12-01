"""Re-key only this run's genuine measurements; retain unknown historical records."""
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results/ik_agent_20261022'
sys.path.insert(0, str(ROOT/'scripts'))
import agentic_optimize as AO
import pipeline as PIPE

assert (OUT/'frozen_verification.json').exists()
assert (OUT/'release_trace_check.json').exists()
backup = OUT/'cache_before_identity_migration.json'
assert not backup.exists(), 'Refuse duplicate migration'
backup.write_bytes(Path(AO.CACHE_JSON).read_bytes())
cache = AO.load_cache()
before = len(cache)
original_keys = set(json.loads((OUT/'cache_before_cleanup.json').read_text()))
quarantined = set(json.loads((OUT/'synthetic_quarantine.json').read_text()))
legacy = original_keys - quarantined
assert all(k in cache for k in legacy)
legacy_values = {k:copy.deepcopy(cache[k]) for k in legacy}
new_records = {}

def register(cfg, params, metrics, source, old_key=None, seconds=None, proof=None):
    PIPE.apply_adapters(cfg)
    AO.TASK_CFG, AO.ROBOT_NAME = cfg, cfg['robot']['name']
    AO.COLLISION_TAG = cfg['sim']['collision']['mode']
    key = AO.key_of(params)
    if old_key and old_key in cache:
        assert old_key not in legacy
        assert cache[old_key]['metrics'] == metrics
        del cache[old_key]
    rec = new_records.get(key)
    if rec:
        assert rec['metrics'] == metrics
    else:
        rec = dict(params=params, metrics=metrics, score=AO.score(metrics),
                   robot=AO.ROBOT_NAME, collision=AO.COLLISION_TAG,
                   tag='measured-20261022', provenance=[], secs=seconds)
        new_records[key] = rec
    rec['provenance'].append(dict(source=source, old_key=old_key, equivalence_proof=proof))
    return dict(params=params, metrics=metrics, score=AO.score(metrics), source=source,
                cfg=cfg, cache_key=key, equivalence_proof=proof)

for arm in ('without_gt','with_gt','coordinate'):
    report = json.loads((OUT/(arm+'.json')).read_text())
    measured = json.loads((OUT/(arm+'_cache.json')).read_text())
    for old_key, rec in measured.items():
        register(report['cfg'], rec['params'], rec['metrics'], arm+'_cache.json',
                 old_key=old_key, seconds=rec.get('secs'))

accurate = json.loads((OUT/'with_gt_accurate.json').read_text())
cfg = json.loads((OUT/'with_gt.json').read_text())['cfg']
cfg['tuning']['ik_seeds'] = 16
# Locate this run's accurate record using exact metrics/parameters, not its tag alone.
matches = [k for k,v in cache.items() if k not in legacy and v['params'] == accurate['params']
           and v['metrics'] == accurate['metrics']]
assert len(matches) == 1
candidates = [register(cfg,accurate['params'],accurate['metrics'],'with_gt_accurate.json',
                       old_key=matches[0],seconds=accurate['elapsed_s'])]
noearly = json.loads((OUT/'ik16_noearly.json').read_text())
if noearly['threshold_never_reached']:
    assert noearly['solver_sha256'] == hashlib.sha256(Path(PIPE.G.__file__).read_bytes()).hexdigest()
    assert len(noearly['ik_costs']) == noearly['ik_frames'] == 268
    assert all(c >= noearly['default_convergence_tol'] for c in noearly['ik_costs'])
    proof = 'All 268 final best costs >= default threshold; every seed cost decreases monotonically. Default early exit never triggers for this trajectory.'
    candidates.append(register(noearly['config'],noearly['params'],noearly['metrics'],
                               'ik16_noearly.json',seconds=noearly['elapsed_s'],proof=proof))
cache.update(new_records)
assert all(cache[k] == legacy_values[k] for k in legacy)
assert Path(AO.CACHE_JSON).read_bytes() == backup.read_bytes(), 'Concurrent cache write; refuse overwrite'
AO.save_cache(cache)
best = max(candidates,key=lambda r:r['score'])
verified = dict(best_params=best['params'], best_metrics=best['metrics'], metadata=best['metrics'],
                best_score=best['score'],validation_status='PASS' if best['metrics']['pass_eff'] else 'FAIL',
                source='results/ik_agent_20261022/'+best['source'],ik_seeds=16,
                cfg=best['cfg'],cache_key=best['cache_key'],equivalence_proof=best['equivalence_proof'],
                selection='highest unchanged score among this run\'s current-code accurate candidates')
for name in ('agentic_optimize_best.json','agentic_agent_best.json'):
    (ROOT/'results'/name).write_text(json.dumps(verified,indent=2))
audit = dict(before=before,after=len(cache),historical_keys_retained=len(legacy),
             new_measured_keys=len(new_records),accurate_candidates=candidates,selected=verified,
             backup_sha256=hashlib.sha256(backup.read_bytes()).hexdigest())
(OUT/'release_cache_migration.json').write_text(json.dumps(audit,indent=2))
print('PASS: migrated measured records; preserved',len(legacy),'historical keys; selected',best['source'])
