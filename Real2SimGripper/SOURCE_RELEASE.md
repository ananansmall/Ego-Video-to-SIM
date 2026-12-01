# 发布内容与归档

[项目计划和阶段验收](docs/plan/阶段验收与后续计划.md) · [流程思维导图](docs/plan/maps/pipeline-mindmaps.pdf) · [运行示例](README.md)

独立仓库保存正式源码、配置、R1 模型、7 号最小物理回放输入与关键成功证据。archive/ 在 GitHub 保存历史代码、命令及说明。桌面交付使用两个并列目录。Real2SimGripper/ 可直接用来开发或运行 README 示例。Real2SimGripper-archive/ 单独保存历史备份与恢复说明，dgx59 保留原件。历史归档约 40.58 GiB，其中 intermediates 约 22.44 GiB、sample-history 约 9.41 GiB、legacy-root 约 5.44 GiB，另外还有测试和失败运行。归档采用 tar.zst 分卷，每卷最多 1 GiB，保留原文件名、权限和软链接。上传网盘时带齐全部分卷、SHA256 清单及恢复说明。模型权重、私有数据与训练缓存按环境另行准备。ViDiHand2、4D-HOF 的固定源码入口见 [sources.tsv](pipeline/dependencies/sources.tsv)，桌面项目含这两份实际源码。

五条移动样本按 docs/plan/ 的标准分别判定。运行例子能结束、实际抓起来、整段训练数据通过是三种不同结论。7 号示例跑真正的 SAPIEN 动力学，保留历史短窗成功和新克隆实测的差异。
