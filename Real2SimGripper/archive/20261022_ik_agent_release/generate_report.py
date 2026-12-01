"""Assemble measured results only after all required experiments finish."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results/ik_agent_20261022'
def load(name):
    return json.loads((OUT / name).read_text())

matrix = [load(f'ik{n}.json') for n in (16,8,4)]
noearly = load('ik16_noearly.json')
control, grounded = load('without_gt.json'), load('with_gt.json')
coordinate = load('coordinate.json')
accurate = load('with_gt_accurate.json')
cleanup, probe, pin = load('cache_cleanup_audit.json'), load('convergence_probe.json'), load('pinocchio_probe.json')
collision_audit = load('historical_collision_cache_audit.json')
assert (OUT / 'all_experiments_complete.txt').exists()
assert all(r['ik_frames'] == 268 for r in matrix)
assert all(a['status']=='complete' and a['n_eval']==5 for a in (control,grounded))
assert coordinate['status']=='complete' and coordinate['n_eval']==5
assert control['evaluations'][0]['metrics'] == grounded['evaluations'][0]['metrics'] == coordinate['history'][0]['metrics']
for k in ('seed','cfg','source_sha256'):
    assert coordinate[k] == control[k], k
for k in ('seed','cfg','budget','model','temperature','max_tokens','source_sha256'):
    assert control[k] == grounded[k], k
assert 'PASS:' in (OUT/'checks.log').read_text()
assert not any('gt_' in d['prompt'] for d in control['decisions'])
manifest=load('experiment_code_manifest.json')
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha for p,sha in manifest['files'].items())
assets=load('asset_fingerprints_before_ab.json')
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v['sha256'] for p,v in assets.items())

def metrics_row(label, met, secs=None):
    return f"| {label} | {'PASS' if met['pass_eff'] else 'FAIL'} | {met['gt_dist']:.6f} | {met['gt_x_cm']:.2f} / {met['gt_y_cm']:.2f} | {met['follow_max_mm']:.2f} | {met['knock_mm']:.2f} | {secs/60:.2f} |" if secs is not None else ''

header = '| 条件 | 物理判定 | gt_dist ↓ | x / y 误差 cm ↓ | follow mm ↓ | knock mm | 耗时 min |\n|---|---|---|---|---|---|---|'
rows = [metrics_row('坐标下降',coordinate['best']['metrics'],coordinate['search_s'])]
for a,label in ((control,'隐藏显式 GT'),(grounded,'显示显式 GT')):
    rows.append(metrics_row(label,a['best']['metrics'],a['search_s']))
rows.append(metrics_row('GT 组候选，16 种子验收',accurate['metrics'],accurate['elapsed_s']))
ikrows = '\n'.join(f"| {r['seeds']} | {r['elapsed_s']:.2f} | {r['ik_s']:.2f} | {r['metrics']['gt_dist']:.6f} | {r['metrics']['follow_max_mm']:.2f} | {r['metrics']['knock_mm']:.2f} | {'PASS' if r['metrics']['pass_eff'] else 'FAIL'} |" for r in matrix)
ikrows += f"\n| 16（关闭阈值早退） | {noearly['elapsed_s']:.2f} | {noearly['ik_s']:.2f} | {noearly['metrics']['gt_dist']:.6f} | {noearly['metrics']['follow_max_mm']:.2f} | {noearly['metrics']['knock_mm']:.2f} | {'PASS' if noearly['metrics']['pass_eff'] else 'FAIL'} |"
prows = '\n'.join(f"| {r['seeds']} | {r['tol']:g} | {sum(s['iterations'] for s in r['per_seed'])} | {sum(s['early'] for s in r['per_seed'])} / {len(r['per_seed'])} | {r['cost']:.9f} |" for r in probe)
evalrows = []
for i,e in enumerate(coordinate['history'],1):
    p,m=e['params'],e['metrics']
    evalrows.append(f"| coordinate | {i} | {p['base_xy']} | {p['place_t']:.3f} | {e['score']:.2f} | {m['gt_dist']:.6f} | {m['follow_max_mm']:.2f} | {'PASS' if m['pass_eff'] else 'FAIL'} | {e['secs']:.2f} |")
for a in (control,grounded):
    for i,e in enumerate(a['evaluations'],1):
        p,m=e['params'],e['metrics']
        evalrows.append(f"| {a['arm']} | {i} | {p['base_xy']} | {p['place_t']:.3f} | {e['score']:.2f} | {m['gt_dist']:.6f} | {m['follow_max_mm']:.2f} | {'PASS' if m['pass_eff'] else 'FAIL'} | {e['elapsed_s']:.2f} |")
seed16 = matrix[0]
fastdelta = grounded['best']['metrics']['gt_dist'] - control['best']['metrics']['gt_dist']
loopdelta = control['best']['metrics']['gt_dist'] - coordinate['best']['metrics']['gt_dist']
first_best = [next(i for i,e in enumerate(a['evaluations'],1)
                   if e['metrics'] == a['best']['metrics']) for a in (control,grounded)]
text = f'''# 2026-10-22 IK 与 Agent 受控实验

任务目录：`dgx56:/cto_studio/linzhengan/3d_ws/Real2SimGripper`。HaWoR 未进入本次修改。

## 可核验结论

- 16 种子 + 现有早退实测 {seed16['elapsed_s']:.2f}s，GT={seed16['metrics']['gt_dist']:.6f}，没有达到约 600s / GT≈0.077 的假设。历史 0.077 未在当前统一入口复现。
- 10 条已识别的合成缓存已隔离：{cleanup['before']}→{cleanup['after']}；按来源标签和零 knock 联合识别，没有按零 knock 单独删除。
- v2 在本次开始前已有完整 GT 指标，agent 循环已有 gt_dist。本次补全新循环的 x/y 厘米误差、显式目标、对照隐藏开关和实验记录。
- 显示 GT 组相对隐藏 GT 组的选中候选 gt_dist 差为 {fastdelta:+.6f}（负值表示显示 GT 组更接近示范）；这只是一个起点、每组预算 5 的实验。
- 隐藏/显示组第一次找到各自最终候选，分别在第 {first_best[0]} / {first_best[1]} 次评测。两组最终完整指标是否完全相同：{control['best']['metrics'] == grounded['best']['metrics']}。本次结果支持更早找到方向，未显示最终 GT 增益。
- 隐藏 GT 的新循环相对坐标下降的选中候选 gt_dist 差为 {loopdelta:+.6f}；这是另一组比较，算法和工具/动作记忆一起变化，不能单独归因于记忆。
- 已实测 SAPIEN 的 Pinocchio 运动学和 pad 雅可比可用。此次生产求解器仍保持原数值梯度，不能把接口验证当成已完成解析 IK 提速。

## IK 种子对照

固定 base=[0.30,-0.38]、place_t=0、time_scale=3、place_hover=0.07、grip_open_q=0.05；全都从 pipeline.run 运行完整 268 帧物理 episode，不读缓存、不渲染。计时从进入管线开始，不含 Python 模块导入。16→8→4 顺序运行；同一原始求解器代码指纹。

| 种子 | 管线 s | IK s | gt_dist ↓ | follow mm ↓ | knock mm | 判定 |
|---|---|---|---|---|---|---|
{ikrows}

fast=4、balanced=8、accurate=16 是搜索预算档位，更多种子不保证最终物理 GT 单调改善。验收默认保留 16，Agent 搜索默认 4，JSON 真正生效的旋钮为 tuning.ik_seeds；原示例中不生效的 ik.n_seeds 已移除。

因为 16+早退没有复现历史 0.077，又在配置接线后补跑了 16 种子关闭阈值早退的完整对照（优化目标、种子与下降更新未改）。不能将跨时间的历史 1320s / 0.077 直接当成当前代码的早退消融基线。

关闭阈值的完整 episode 记录了全部 {noearly['ik_frames']} 帧最终 cost；最小值 {min(noearly['ik_costs']):.9g}，原阈值 {noearly['default_convergence_tol']:g}，threshold_never_reached={noearly['threshold_never_reached']}。若所有最终最优 cost 均不低于阈值，则每个种子单调下降过程中也未穿过阈值，默认阈值不会改变这一条轨迹；这个判断仅适用于该配置。

额外的关闭阈值基线与坐标下降在独立进程中并行，开始时两组 VLM 与 accurate 重放均已完成。它用于 cost 与物理保真度核对，运行时间差不能当作早退速度的因果比较。用文件锁及已完成报告的配置/参数/源码身份核对，避免排队命令重复计算；运行上下文见 noearly_runtime_context.json。最初的 16/8/4 seeds 对照仍按顺序运行。

历史碰撞资产审计也发现混杂：同一鸭子输入 MD5 的旧缓存 threshold=0.20 有 3 个凸包，当前默认 threshold=0.05 有 8 个。SAPIEN 确实传递 threshold；过去“threshold 无效”的结论不能外推。两份资产已原样归档，当前物理资产保持冻结；生成历史缓存时的软件版本未知，不能把 GT 差异单独归因于阈值或网格。十条缓存中的 knock_mm 是硬编码值，不代表其历史 GT 也被伪造。

## 早退诊断与解析雅可比核对

当前源码的 cost(x) 在种子初始化后复用；每轮是 6 次梯度扰动和 1 次候选评估，即 7 次 FK，而非 8 次。1500 是迭代上限，原来的步长缩小退出也会提前结束；应按实际调用计数理解耗时。

在同一真实抓取帧上，开关绝对 cost 阈值并记录每种子迭代次数。每个种子数下，两次关节解逐元素完全相同。该诊断只证明抓取帧的行为，不能推断整段所有帧都不触发早退。

| 种子 | cost 阈值 | 合计迭代 | 阈值早退种子 | 最优 cost |
|---|---|---|---|---|
{prows}

SAPIEN 3.0.0b1 的 PhysxArticulation.create_pinocchio_model() 返回模型，提供 compute_full_jacobian / get_link_jacobian / compute_single_link_local_jacobian。Pinocchio 版本 {pin['pinocchio_version']}；三个实际关节姿态验证通过，位姿变换矩阵最大差 {max(r['pose_max_abs_error'] for r in pin['checks']):.3g}，pad 位置雅可比与 SAPIEN 中央差分最大差 {max(r['pad_jacobian_max_abs_error'] for r in pin['checks']):.3g} m/rad。已处理 body→world 旋转和 PAD_FWD 偏移。

## 同预算的循环对照与同模型的 prompt 输入实验

两组都从 base=[0.12,-0.40] / place_t=0.6 出发，IK=4，预算 5 包含起点首次评测。每组从独立空缓存开始，模型 {grounded['model']}、temperature=0、max_tokens=700；源文件哈希、任务配置、起点、评分和搜索空间完全一致。模型失败会令实验失败，禁止静默退化成贪心搜索后仍标为 VLM 结果。

两个 VLM 组的区别仅为 prompt 的显式 GT 信息块：显示组给 gt_dist / gt_x_cm / gt_y_cm 及其含义；隐藏组递归移除当前指标、历史和工具/动作记忆中的 GT 字段。两组共享的 score 本身仍含 GT，隐藏组仍有间接监督。

本轮新循环调用 vlm_call(prompt, [])，没有附图；实验检验数值与文字中的 GT 信息如何影响多模态模型的工具/参数选择，不检验视觉推理改善。它也不是仅新增厘米误差的增量消融，而是完整显式 GT 对照全部隐藏。

另加坐标下降组，复用原 pattern_search(from_seed=True)，4 次额外评测 + 起点 = 总预算 5，同 IK 和同空缓存。将它与隐藏 GT 的新循环比较，用于判断新循环整体是否有收益。

{header}
{chr(10).join(rows)}

搜索耗时排除模型启动；隐藏/显示组模型启动分别为 {control['model_startup_s']:.2f}s / {grounded['model_startup_s']:.2f}s。显示组最终选中参数：

```json
{json.dumps(grounded['best']['params'],ensure_ascii=False,indent=2)}
```

逐次真实物理评测：

| 组 | 次数 | base_xy | place_t | score ↑ | gt_dist ↓ | follow mm | 物理判定 | s |
|---|---|---|---|---|---|---|---|---|
{chr(10).join(evalrows)}

选中候选沿用相同的综合 score，不是事后挑最小 GT。坐标下降第 4 次候选 GT=0.308677，低于两组 VLM 最终候选，但 follow=106.84mm 导致 follow_integrity 失败，故未被选中。三个组的起点完整物理指标逐项相同。

两组起点评测的全部物理指标完全相同，但耗时为 {control['evaluations'][0]['elapsed_s']:.2f}s / {grounded['evaluations'][0]['elapsed_s']:.2f}s。共享服务器运行条件会影响耗时，不能将两组搜索时长差归因于 prompt；同预算的评测次数是主要比较口径。搜索默认改用 fast IK 已生效，但“110 分钟降到 25 分钟”没有得到本次实测支持。

显示组首先明确引用 y 方向厘米误差并选择 base_xy，随后部分动作返回了旧的完整参数，把基座重置回差起点，还误读了 place_t 的方向。这些原始响应已保留。实验中没有据此改 prompt 或调整策略；单起点、temperature=0 的一次运行不能说明稳定胜率，也不能支持最终精度优势。

## 修复与验证

- 所有三个逐帧 IK 调用都接收有效种子数；配置拒绝零、负数、布尔值和非整数。CLI --set 用 JSON 解析，保证 ik_seeds=8 仍为整数。
- 种子数进入 canonical cache key；历史、已试集合和最优选择忽略旧代码/旧配置记录；正常评测记录补齐 collision 标签。
- 邻域列表不再截断掉末尾 base_xy。重复评测、无效工具和原 render 空操作不会无限空转；记录实际工具返回结果。
- 回归脚本通过：种子输入/传播、4/8/16 缓存隔离、旧历史过滤、GT 嵌套隐藏、base 邻域保留、重复/免费/无效动作的预算推进。
- 对照组开始后冻结的 12 个相关源码文件与 9 个物理资产指纹，在实验结束时再次校验一致；依赖版本与 Python 版本见 experiment_code_manifest.json。
- 10 条合成记录隔离前的原始缓存 SHA256：{cleanup['backup_sha256']}。两组 A/B 结束前不共享记录；结束后只合并本次实际测量，派生 best 报告改为真实 16 种子验收结果并保存旧报告。

## 产物与复现

原始 JSON/日志位于 results/ik_agent_20261022；包含 ik16/ik8/ik4、convergence_probe、pinocchio_probe、cache_cleanup_audit、synthetic_quarantine、without_gt/with_gt、逐次 evaluations、原始 decisions 和 with_gt_accurate。生产修改未提交 Git。

```bash
python scripts/analysis/test_ik_agent.py
python scripts/pipeline.py configs/duck_to_plate.json --set ik_seeds=8
python scripts/agentic_agent.py --task configs/duck_to_plate.json --budget 5 --ik-seeds 4
python scripts/pipeline.py configs/duck_to_plate.json --set ik_seeds=16
# 受控消融应使用新的空输出目录，脚本拒绝覆盖已有组结果
python scripts/analysis/agent_gt_ab.py --arm without_gt --budget 5 --output-dir results/new_ab
python scripts/analysis/agent_gt_ab.py --arm with_gt --budget 5 --output-dir results/new_ab
```
'''
(OUT/'REPORT.md').write_text(text)
(ROOT/'docs/08_IK与Agent受控实验.md').write_text(text)
summary=dict(ik=matrix, ik16_noearly=noearly, coordinate=coordinate, without_gt=control, with_gt=grounded, accurate=accurate,
             cleanup=cleanup, convergence=probe, pinocchio=pin, collision_audit=collision_audit)
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print('Generated measured report and summary')
