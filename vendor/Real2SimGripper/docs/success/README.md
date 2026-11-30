# 已验证的抓放参考实现

[开题报告素材与图注](PROPOSAL_MATERIALS.md) · [项目文档总览](../00_管线总览.md)

| 样本 | 关键帧 | 完整原片与四视图 | 独立右腕 |
| --- | --- | --- | --- |
| 456 耳机盒 · 移动抓放 | [PNG](456/keyframes.png) | [MP4](456/source_and_sim.mp4) | [MP4](456/robot_fpv.mp4) |
| 7 号 · 桌面短程抓放 | [PNG](pickplace7/keyframes.png) | [MP4](pickplace7/source_and_sim.mp4) | [MP4](pickplace7/robot_fpv.mp4) |

## 456 耳机盒 · 历史完整移动抓放

**通过冻结包的单次物理闭环。** 双指连续夹持、真实离台、底盘带物跨工位、椅面承重后开爪及独立放稳有逐帧证据。同源指垫跟随精度、通用站位规划及连续重抓还需在统一管线上验收。[456 逐项结论](456/README.md)

## 7 号 · 历史桌面抓放

**通过当时的短窗物理验收，1 秒续跑漂移超线。** 短窗完成双指夹持、短程搬运和按承重放行释放。移除承重的负例也验证了夹爪保持闭合。[7 号逐项结论](pickplace7/README.md)

## 其他历史参考

- **桌面 agent 指导正例。** 旧流程用失败帧的正视、俯视与数值残差，给 VLM 提议有界基座调整，再由真实物理 verifier 拒绝或接受候选。历史放站位实验把 `follow_max` 从 230 降到 64.5 mm，扫描基座的对照约 62.4 mm。另一组受控 Agent 实验的通常用法和边界见 [原始报告](../archive/08_IK与Agent受控实验.md)。可从 [冻结的代码包](../../archive/20261022_ik_agent_release/Real2SimGripper_ik_agent_20261022.zip) 或提交 `648dffe` 找回实现。两项是各自独立的证据，7 号样本的物理成功不证明用了 VLM。

[开题图注和推荐展示顺序](PROPOSAL_MATERIALS.md) · [当前移动五样本及共享执行代码](../workflow/mobile/README.md)
