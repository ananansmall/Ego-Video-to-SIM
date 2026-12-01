# RoboTwin 实验扩展

本目录保存 dgx59 原 RoboTwin 工作树新增的六个 Python 脚本和一份采集配置。原始文件名与字节见 PROJECT-FILES.txt、SHA256SUMS。上游为 https://github.com/RoboTwin-Platform/RoboTwin ，提交 ea8b21121ebb3cd201ff5b3fe361944ac94eda3f。

从本目录执行以下命令，可在独立目录恢复原来的源码布局。

```bash
git clone https://github.com/RoboTwin-Platform/RoboTwin.git /tmp/robotwin-project
git -C /tmp/robotwin-project checkout ea8b21121ebb3cd201ff5b3fe361944ac94eda3f
tar cf - -T PROJECT-FILES.txt | tar xf - -C /tmp/robotwin-project
(cd /tmp/robotwin-project && sha256sum -c -) < SHA256SUMS
```

历史脚本保留 dgx 原资产路径。新机器复跑桌面 7 时请使用 [冻结物理入口](../../Real2SimGripper/examples/tabletop/7/README.md)。主管线使用的 RoboTwin 环境在 [third_party/RoboTwin](../../Real2SimGripper/third_party/RoboTwin)。
