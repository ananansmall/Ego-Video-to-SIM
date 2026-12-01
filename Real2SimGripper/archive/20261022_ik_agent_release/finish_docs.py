"""Record verified measurements and release checks; never invent unfinished results."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results/ik_agent_20261022'
load = lambda name: json.loads((OUT/name).read_text())
release = load('release_manifest.json')
trace = load('release_trace_check.json')
migration = load('release_cache_migration.json')
selected = migration['selected']
accurate = load('with_gt_accurate.json')
coordinate = load('coordinate.json')
noearly = load('ik16_noearly.json')
assert release['full_trace_replay']=='PASS' and trace['cache_context']=='PASS'

addition = f'''
## 实验结束后的缓存身份修复与交付核验

先校验并归档 12 个冻结源码和 9 个物理资产，再进行交付修复。原始模型响应、
逐次物理结果和实验哈希保持原样，冻结源码在 frozen_source/，索引见
frozen_source_index.json。交付版本的变化单独记录在 release_manifest.json：

- agentic_optimize 仅调整 canon / _code_fingerprint / key_of，缓存覆盖有效 IK 数、
  全部核心参数、任务和 GT 上下文、实际 COACD 选项以及求解器/管线/adapter 代码。
- collision_config 只更正文档；去除文档字符串后的 AST 与实验版本完全相同。
- 用原始模型响应和真实物理指标重放全部三组搜索。每组 5 次参数序列、最终指标
  和分数一致；两组 VLM 的全部 8 条完整 prompt 逐字一致，未重新调用模型或物理。
- 只迁移本轮真实记录到新键，并记录原键和来源。保留 {migration['historical_keys_retained']} 条
  来源未重新验证的历史记录，不冒充当前有效测量。原缓存已作字节备份。
  迁移前 {migration['before']} 条，迁移后 {migration['after']} 条，其中本轮真实测量形成
  {migration['new_measured_keys']} 个不同身份键；缓存条目数不等于独立运行次数。

GT 组的搜索候选以 16 seeds 重放结果：GT={accurate['metrics']['gt_dist']:.6f}，
判定={'PASS' if accurate['metrics']['pass_eff'] else 'FAIL'}。这是真实验收结果，
不可用 4 seeds 的指标代替。关闭阈值完整基线的阈值未触达证明为
{noearly['threshold_never_reached']}，详见全部 268 帧 cost。

派生 best 报告按原评分在本轮当前代码的 accurate 候选中选择，来源为
{selected['source']}，score={selected['best_score']:.6f}，
GT={selected['best_metrics']['gt_dist']:.6f}，
base={selected['best_params']['base_xy']}。旧 best 报告也已保存；这个选择范围不包括
未经重新验证的历史扫描结果。完整复现配置、原始来源和等价证明写在 best 报告中。

交付检查：配置/缓存/预算回归、任务和碰撞上下文隔离、完整 trace replay、
物理 AST/资产不变检查均通过。改动未提交 Git；HaWoR 与已有无关修改保留。
'''
for path in (OUT/'REPORT.md',ROOT/'docs/08_IK与Agent受控实验.md'):
    text = path.read_text()
    if '实验结束后的缓存身份修复与交付核验' not in text:
        path.write_text(text.rstrip()+'\n\n'+addition.strip()+'\n')

p = ROOT/'README.md'
s = p.read_text().replace('运行中的阶段会明确标注，\n已完成的阶段以原始评测数据为准。',
                          '本轮测量和验收已完成，\n结论以原始评测数据和冻结源码为准。')
p.write_text(s)
p = ROOT/'scripts/README.md'
s = p.read_text()
line = '| `replay_cache_identity.py` | 任务/GT/碰撞缓存隔离，并用已保存响应与物理指标逐字重放实验 |'
if line not in s:
    s = s.replace('| `verify_agent_candidate.py`',line+'\n| `verify_agent_candidate.py`')
    s += '\n缓存身份包含任务/GT 上下文、实际碰撞选项、全部核心参数和求解器/adapter 指纹。\n'
p.write_text(s)

p = ROOT/'CHANGE_LOG.md'
text = p.read_text() if p.exists() else '# Change Log\n'
marker = '## [2026-10-22] IK 预算接线、Agent GT 受控实验与缓存纠正'
entry = f'''
{marker}

**类型**: 修改 / 修复 / 新增实验
**影响范围**: fixed IK、任务配置、agent 工具循环、缓存身份、实验与文档

### 修改内容

- scripts/robotwin_r1_duck_grasp.py：验收默认 16，正整数验证，三个 IK 调用显式传种子；保留原数值求解。
- scripts/task_config.py、scripts/pipeline.py、configs/duck_to_plate.json：接通 tuning.ik_seeds，CLI 保留整数，删除无效的 ik.n_seeds 示例。
- scripts/agentic_optimize.py：有效种子、完整核心参数、任务/GT 与碰撞选项进入缓存键；历史/最优过滤当前身份；扩展物理管线代码指纹。
- scripts/agent_tools.py：修复邻域截断，保留 base_xy；过滤旧身份；增加厘米误差历史和实际动作结果。
- scripts/agentic_agent.py：默认 fast=4，可覆盖 8/16；补全 GT 目标与 x/y 误差、递归隐藏开关；无效/重复动作有界推进；保留严格实验失败行为。
- scripts/collision_config.py：仅更正“阈值普遍无效”的历史描述，执行 AST 不变。
- 新增 scripts/analysis/ik_benchmark.py、ik_convergence_probe.py、probe_pinocchio.py：完整物理计时、收敛计数与解析 pad 雅可比核对；benchmark 以原生输出锁和结果身份核对避免重复运行。
- 新增 scripts/analysis/quarantine_cache.py：按来源隔离十条合成 knock 记录，保存精确备份和审计。
- 新增 scripts/analysis/agent_gt_ab.py、coordinate_baseline.py、verify_agent_candidate.py：独立空缓存公平对照及 accurate 重放。
- 新增 scripts/analysis/test_ik_agent.py、replay_cache_identity.py：配置/缓存/循环回归与真实实验 trace 重放。
- results/ik_agent_20261022/：新增原始指标、模型响应、日志、代码/资产指纹、碰撞缓存原件、备份、迁移与验收证据。
- results/agentic_optimize_cache.json、agentic_optimize_best.json、agentic_agent_best.json：隔离合成条目，仅迁移实际测量，best 使用真实 accurate 候选，保留旧报告。
- README.md、scripts/README.md、docs/05_示范真值与创新点.md、docs/07_文件结构与职责.md、docs/08_IK与Agent受控实验.md、docs/plans/2026-10-22-ik-agent.md、llm-agent-project-learnings.md：同步用法、计划、实测及历史更正。
- work/：本次运行、临时源码副本、证据归档和报告整理脚本；未替换无关修改，未修改 HaWoR。

### 验证结果

- 完整 268 帧无缓存 IK：16/8/4 seeds 耗时 1928.80/976.86/507.82 秒，GT=0.115198/0.137078/0.148612，均 PASS；未达 600 秒/0.077 假设。
- 关闭阈值的完整 16 seeds 基线：GT={noearly['metrics']['gt_dist']:.6f}，threshold_never_reached={noearly['threshold_never_reached']}。
- 三组同起点各 5 次真实物理评测完成。VLM 显示/隐藏 GT 最终指标相同（GT=0.338387），找到该候选的评测次序为 2/5；没有最终 GT 优势。
- 坐标下降选中 GT={coordinate['best']['metrics']['gt_dist']:.6f}；GT 组候选 16 seeds 验收 GT={accurate['metrics']['gt_dist']:.6f}，{'PASS' if accurate['metrics']['pass_eff'] else 'FAIL'}。
- SAPIEN Pinocchio 三姿态 FK/pad 雅可比核对通过；生产尚未切换解析梯度，不能声称已解决速度和精度兼得。
- 冻结 12 源码/9 资产核验通过；交付修复只改变三个缓存函数和碰撞文档，物理执行 AST 保持一致。
- test_ik_agent.py 与 replay_cache_identity.py 通过，三组共 15 次候选/结果一致，8 条完整 prompt 逐字一致；编译和 git diff --check 通过。
- 精确备份、十条合成记录隔离及 {migration['historical_keys_retained']} 条历史记录保留检查通过；仅迁移真实数据。
'''
if marker not in text:
    p.write_text(text.rstrip()+'\n\n'+entry.strip()+'\n')
p = ROOT/'docs/plans/2026-10-22-ik-agent.md'
s = p.read_text()
if 'Closure evidence' not in s:
    p.write_text(s.rstrip()+'\n\n## Closure evidence\n\nAll planned measurements and accurate replay completed. See docs/08_IK与Agent受控实验.md and results/ik_agent_20261022/REPORT.md. The 600s/0.077 and final prompt-GT advantage hypotheses were not established. Experimental sources were archived before cache-identity/doc-only release corrections; complete saved-trace replay passed. No analytic solver was deployed.\n')
print('Updated final report, README/index, plan and CHANGE_LOG.md')
