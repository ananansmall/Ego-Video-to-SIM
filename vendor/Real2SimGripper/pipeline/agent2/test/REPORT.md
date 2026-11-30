# Agent 2 · 双手与接触测试与交接

[如何运行与修改](../../../docs/agent2/agent2_README.md) · [测试代码](checks/) · [交付内容](delivery/README.md)

## 从仓库根目录验证

~~~bash
cd /cto_studio/linzhengan/3d_ws/Real2SimGripper
PY=/home/linzhengan/miniconda3/envs/embodiedgen/bin/python
"$PY" pipeline/agent2/test/checks/check_observations.py inputs/agent2/hot3d-002088/hot3d-48f.mp4 outputs/portable-verification.HifBNQdI/agent2-hot3d-48f.dgx59.13eCjOtT/vidihand2/hand_observations.npz
~~~

## 本次结果

HOT3D 002088 在 dgx59 从 48 帧原片重算。左右手各 48 帧有效，接触候选左 32、右 31。该运行覆盖到观测包。 [实测证据](../../../outputs/portable-verification.HifBNQdI/agent2-hot3d-48f.dgx59.13eCjOtT/vidihand2/inference_summary.json)

下一次接手时在此更新样本、代码版本或改动清单、运行节点、复现命令、通过项和首个失败点，并链接到独立运行目录。每轮详细证据由该目录保留。
