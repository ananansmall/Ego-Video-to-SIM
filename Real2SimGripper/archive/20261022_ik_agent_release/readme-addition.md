
## JSON 任务与 IK 预算（2026-10-22）

固定基座任务通过 `pipeline` 统一加载 JSON、机器人与碰撞设置。`tuning.ik_seeds`
是真正生效的种子配置：fast=4、balanced=8、accurate=16。默认验收保留 16；
`agentic_agent` 搜索默认使用 4，可用 `--ik-seeds 8/16` 覆盖。档位表示搜索预算，
最终示范保真度必须用完整物理重放测量。

```bash
python scripts/pipeline.py configs/duck_to_plate.json --set ik_seeds=8
python scripts/agentic_agent.py --task configs/duck_to_plate.json --budget 5 --ik-seeds 4
python scripts/analysis/test_ik_agent.py
```

种子数进入缓存 key，历史查询和最优选择只使用当前代码及当前 IK 档位。
新循环的 prompt 同时给出 `gt_dist / gt_x_cm / gt_y_cm`；`--without-gt` 用于隐藏显式
GT 的消融，两组仍共享含 GT 的评分。预算包含起点首次评测。

本轮 IK 测量与 Agent 受控实验见 [实验记录](docs/08_IK与Agent受控实验.md)，
原始 JSON 和日志位于 `results/ik_agent_20261022/`。运行中的阶段会明确标注，
已完成的阶段以原始评测数据为准。
