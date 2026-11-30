# 脚本目录

[主目录运行说明](../README.md) · [目录归属与保留理由](../docs/workflow/repository_layout.md)

- analysis/ 放人工诊断。maintenance/ 放工程维护。
- legacy_examples/ 放旧复现实现，按 ef3r、agile、vlm、mocap、batch 分组。
- compat/ 放转发到 pipeline/ 的薄入口。旧命令从 compat/ 或其所属的 legacy_examples/ 子目录运行。根层脚本别名已移除。
