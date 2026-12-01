"""Prepare the requested stage snapshot; no simulation or algorithm changes."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results/ik_agent_20261022'
checks=json.loads((OUT/'delivery_checks.json').read_text())
for rel,sha in checks['source_sha256'].items():
    if rel.endswith('.py'):
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==sha,rel
subprocess.run(['git','diff','--cached','--quiet'],cwd=ROOT,check=True)
summary='''# 2026-10-22 阶段总结与下一步

当前冻结 IK/Agent 这一版，HaWoR 暂缓。本轮完整测量、代码验证和缓存迁移已结束；
不再追加长时间实验。详细数据见 [受控实验报告](08_IK与Agent受控实验.md)。

## 已经交付

- JSON 的 tuning.ik_seeds 真正传到三个 IK 调用：fast=4、balanced=8、accurate=16。
  默认验收恢复 16，agent 搜索默认 4；三档表示计算预算，不能保证物理保真度单调。
- 新循环补全 GT 的厘米误差和含义，支持隐藏显式 GT 的受控对照；修复旧历史混用、
  基座邻域截断、重复/无效动作空转等问题。
- 十条已确认的合成 knock 缓存已隔离并备份。真实记录按 IK、任务/GT、碰撞设置和
  代码身份隔离；当前 21 条缓存由 12 条历史记录及 9 个本轮测量键组成。
- 完成 3 档 IK、三组各 5 次搜索、16 seeds 候选验收及完整关闭阈值基线；
  回归、完整决策回放、物理资产指纹与补丁应用检查均通过。

## 最重要的结果

固定当前碰撞资产、base=[0.30,-0.38]、place_t=0，完整 268 帧：

| seeds + 现有早退 | 总耗时 | gt_dist | 判定 |
|---|---|---|---|
| 16 | 1928.80s | 0.115198 | PASS |
| 8 | 976.86s | 0.137078 | PASS |
| 4 | 507.82s | 0.148612 | PASS |

16+早退没有达到 600s / GT≈0.077。关闭阈值的完整基线 GT 仍为 0.115198，
268 帧最终最优 cost 最小为 0.00051264，高于阈值 0.000001；结合种子 cost
单调下降，可确认该轨迹未触发此阈值早退。当前提速主要来自减少 seeds。

从 base=[0.12,-0.40]、place_t=0.6、独立空缓存出发，总预算 5（含起点）：

| 方法 | 选中 gt_dist | follow mm | 首次找到最终候选 |
|---|---|---|---|
| 坐标下降 | 0.339793 | 81.73 | 起点，无改进 |
| 新循环，隐藏显式 GT | 0.338387 | 54.01 | 第 5 次 |
| 新循环，显示显式 GT | 0.338387 | 54.01 | 第 2 次 |

两组 VLM 最终选中同一点，完整指标相同；仅支持这次更早找对方向，没有最终 GT
优势。两组 score 都含 GT，模型输入是文字/数值，没有附图，且只有一个起点。
该候选 16 seeds 验收 GT=0.324373、PASS，仍差于已知好基座的 0.115198。
因此最终 best 保留本轮已验证的好基座 [0.30,-0.38]，没有把 A/B 赢家称作全局最优。

## 需要更正的根因判断

- 历史 0.077 对应的鸭子碰撞缓存是 3 凸包，当前是 8 凸包；不是只改变 seeds。
  SAPIEN 会传递 COACD threshold，不能断言阈值普遍无效，也不能单独把 GT 差异归因于它。
- SAPIEN 3.0.0b1 可以创建 Pinocchio 模型，三姿态 pad 雅可比核对通过。
  生产仍用数值梯度，解析梯度尚未接入。
- 当前每轮复用已有 cost，是 6 次扰动 FK + 1 次候选 FK，共 7 次，不是 8 次。

## 下一步顺序（本次只记录，不执行）

1. 优先 IK 的解析梯度：保留原目标、限位和 16 seeds，先在抓取/搬运/释放的
   3 个实际姿态核对完整 cost 梯度与有限差分、记录耗时；不先跑 268 帧全流程。
2. 仅在梯度检查通过后做短段求解对照，确认精度不劣化且确有加速，再做一次完整验收。
3. Agent 暂不增加工具或记忆。IK 成本降下来后，再复用已有 base_xy/place_t 两参数策略，
   单独检查模型全参数回写导致基座重置的问题；不要在看过结果后改规则重报同一次 A/B。

后续采用短测试先给结果的节奏，不再把多个昂贵实验串成长链条。完整原始结果在
results/ik_agent_20261022/，变更见根目录 CHANGE_LOG.md。外部模型服务源码只发布
指纹，原件留在 dgx56 的实验归档中；原有 large_range/HaWoR 未提交改动单独保留。
'''
(ROOT/'docs/09_阶段总结与下一步.md').write_text(summary)
p=ROOT/'README.md'
s=p.read_text()
marker='[当前阶段总结与下一步](docs/09_阶段总结与下一步.md)'
if marker not in s:
    s=s.replace('# Real2SimGripper\n','# Real2SimGripper\n\n'
        '**2026-10-22 IK/Agent 阶段快照：** '+marker+' · '
        '[完整实测报告](docs/08_IK与Agent受控实验.md)。三档预算与缓存修复已完成，'
        '速度与精度兼得、GT prompt 最终精度优势尚未成立。\n',1)
p.write_text(s)
p=ROOT/'CHANGE_LOG.md'
s=p.read_text()
marker='## [2026-10-22] 冻结阶段版本并提交'
if marker not in s:
    s+='\n'+marker+'\n\n**类型**: 文档 / 版本归档\n\n'
    s+='- 新增 docs/09_阶段总结与下一步.md；README 增加醒目入口，集中说明实测结果、未成立的假设与下一步。\n'
    s+='- 提交范围为本轮 IK/Agent 源码、配置、实验数据、审计及文档；外部模型服务源码仅留指纹。\n'
    s+='- 本次收尾不修改算法、不启动仿真；快速核对已验证的 Python 源码指纹、git diff 和补丁格式。\n'
p.write_text(s)
for p in (OUT/'REPORT.md',ROOT/'docs/08_IK与Agent受控实验.md'):
    s=p.read_text().replace('生产修改未提交 Git。','代码、结果和审计随阶段版本归档，见 docs/09_阶段总结与下一步.md。')
    s=s.replace('改动未提交 Git；HaWoR 与已有无关修改保留。','代码与结果已完成版本归档；HaWoR 与已有无关修改保留。')
    p.write_text(s)
print('Prepared concise stage summary and publication documentation; Python sources unchanged')
