import json
from pathlib import Path
P=Path('/cto_studio/linzhengan/3d_ws/Real2SimGripper/results/ik_agent_20261022')
for arm in ('without_gt','with_gt'):
    report=P/(arm+'.json')
    if report.exists():
        r=json.loads(report.read_text())
        print(arm,'final',r['status'],r.get('error',''))
    f=P/(arm+'_evaluations.json')
    if not f.exists():
        print(arm,'not evaluated yet')
        continue
    rows=json.loads(f.read_text())
    best=max(rows,key=lambda r:r['score'])
    print(arm,len(rows),'/5 best score',round(best['score'],1),'GT',round(best['metrics']['gt_dist'],6))
    last=rows[-1]
    print(' last',round(last['score'],1),round(last['metrics']['gt_dist'],6),last['metrics']['pass_eff'],
          {k:last['params'][k] for k in ('base_xy','place_t','place_hover')})
    f=P/(arm+'_decisions.json')
    if f.exists():
        d=json.loads(f.read_text())[-1]
        try:
            a=json.loads(d['response'])
            print(' decision',a.get('tool'),a.get('reason'))
        except ValueError:
            print(' decision',d['response'][:200])
for name in ('with_gt_accurate','coordinate','ik16_noearly'):
    f=P/(name+'.json')
    if f.exists():
        r=json.loads(f.read_text()); m=r.get('metrics',(r.get('best') or {}).get('metrics',{}))
        print(name,'done',m.get('gt_dist'),m.get('pass_eff'))
    else:
        log=P/(name+'.log')
        parallel=P/(name+'_parallel.log')
        if parallel.exists():
            log=parallel
        if log.exists() and log.stat().st_size:
            print(name,'running/log:',log.read_text().splitlines()[-1][-250:])
        cache=P/(name+'_cache.json')
        if cache.exists():
            try:
                records=json.loads(cache.read_text())
                best=max(records.values(),key=lambda r:r['score'])
                print(name,'completed episodes',len(records),'best GT',round(best['metrics']['gt_dist'],6))
            except (ValueError,KeyError):
                pass
print('all_complete',(P/'all_experiments_complete.txt').exists())
