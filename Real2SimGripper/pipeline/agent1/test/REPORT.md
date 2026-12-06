# Agent 1 · 场景测试与交接

[如何运行与修改](../../../docs/agent1/agent1_README.md) · [测试代码](checks/) · [交付内容](delivery/README.md)

## 从仓库根目录验证

在项目根目录激活 R1 环境，用本次场景目录设置 `RAS_DIR` 后执行：

~~~bash
python pipeline/agent1/test/checks/check_scene.py "$RAS_DIR"
~~~

冻结回合的独立物体支撑测试见[运行方式](../../../docs/agent1/agent1_README.md)和[五样本物理结果](../../../outputs/regression/five-intake-20261202/REPORT.md)。

## 历史 456 场景可读性检查

输出取历史 456 场景，当时仅重读 GLB 和刚体注册。支撑承重、移开支撑和同帧回投需分别有本轮证据。 [独立盒网格回投](../../../outputs/regression/five-intake-20261202/456/anchor-source/verified-export.json) · [有／无支撑落体](../../../outputs/regression/five-intake-20261202/456/support-drop.json)

下一次接手时在此更新样本、代码版本或改动清单、运行节点、复现命令、通过项和首个失败点，并链接到独立运行目录。每轮详细证据由该目录保留。
