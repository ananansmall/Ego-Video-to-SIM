# Agent 1 · 场景测试与交接

[如何运行与修改](../../../docs/agent1/agent1_README.md) · [测试代码](checks/) · [交付内容](delivery/README.md)

## 从仓库根目录验证

~~~bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
PY=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
"$PY" pipeline/agent1/test/checks/check_scene.py outputs/five.oCmEMws5/agent1-456/ras
~~~

## 本次结果

输出取历史 456 场景，本次仅重读 GLB 和刚体注册。支撑承重、移开支撑和同帧回投需分别有本轮证据。 [实测证据](../../../outputs/five.oCmEMws5/agent1-456/ras)

下一次接手时在此更新样本、代码版本或改动清单、运行节点、复现命令、通过项和首个失败点，并链接到独立运行目录。每轮详细证据由该目录保留。
