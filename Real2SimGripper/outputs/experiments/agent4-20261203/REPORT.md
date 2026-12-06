# Agent 4 · 光照与支撑布局的两组对照

这批实验分别回答两个问题。相同的一次机器人动作，改变 SAPIEN 灯光后画面会怎样变化？同一次实际开爪的盒子位姿，如果把椅子移走，物理引擎还会报告椅面承重吗？[GIF 展示页](../../../examples/README.md)收录本轮影像和其他样本的运行证据。

## 7 号 · 同一条实测轨迹换灯光

用 7 号短窗 113 帧冻结记录重建 SAPIEN 场景。两版使用同一个前相机、34 个 R1 外观连杆、鸭子网格及同一串实测关节、底盘和物体位姿。原 trace 有 941 个物理子步，共 3.764 s。默认组使用环境光 RGB (0.9, 0.9, 0.9) 和原方向光。暖光组降低环境光到 (0.24, 0.25, 0.30)，保留原光源，增加一盏暖色方向光。

113 帧前视在画标签前的平均 RGB 绝对差为 **61.77/255**，至少一个通道改变的像素占 **99.83%**。这个数值说明渲染对灯光响应明显。相机画面没有送入控制器，新的光照对抓放成功率的影响尚待闭环测试。[前视左右对照 MP4](tabletop7-light/lighting_ab_front.mp4) · [默认四视图](tabletop7-light/A_default_light/four_views.mp4) · [暖光四视图](tabletop7-light/B_warm_key_low_ambient/four_views.mp4) · [逐项配置及输入输出哈希](tabletop7-light/manifest.json)

同一短窗另有真实摩擦动力学对照。三个种子各跑默认和扰动，严格验收 0/6。以 seed 7 为例，两版都在 F42 离台；默认版 F96 开爪，独立支撑 0.532 s，扰动版到片尾仍未观察到开爪。两者的末段漂移分别为 3.801 mm 和 7.109 mm，后者是片尾观测值。[单种子逐帧与摩擦回读](../tabletop7-friction.nnzytu46/REPORT.md) · [六次实际运行的审计](../deepplan-eval-20261202/tabletop-audit.json)

## 456 耳机盒 · 移动椅子的碰撞网格

读取同一冻结物理回合。执行行 233 授权释放，行 238 实际张开。取行 238 的盒子实测 6DoF 位姿，在单独的 SAPIEN 场景中以约 250 Hz 跑 500 步，每步读取椅面给物体的竖直冲量。末 250 步均达到原配置的承重阈值且位置变化范围达标，记为放稳。水平偏移量由完整椅面碰撞网格和盒子包围盒计算，移开后两者在世界 X 方向相距 8.079 mm。[实测位姿、输入哈希与三组结果](456-support-layout/result.json) · [判定代码](../../../pipeline/agent1/test/checks/check_object_support.py)

| 条件 | 末 1 秒承重步数 | 水平漂移 | 判定 |
|---|---:|---:|---|
| A · 原椅面与原盒姿 | 250/250 | 0.109 mm | 放稳 |
| B · 椅子沿世界 X 移动 −300 mm，盒姿固定 | 0/250 | — | 移开支撑后未报承重，负对照成立 |
| C · 椅子与盒子共同移动 −300 mm | 250/250 | 0.109 mm | 恢复支撑关系后放稳 |

试验场景只加载盒子和指定椅子。B 中无其他地面接住盒子，JSON 的无地面下落距离只用于诊断。A 与 C 在相同局部姿态下复现承重，下一步才是移动椅子后让 R1 从相同初态重新规划、搬过去并释放。完整换房间回合及留出场景成功率尚未测量。

## 复现

从仓库根目录运行，先按[安装说明](../../../docs/INSTALL.md)激活 SAPIEN 环境并设置 `R1_PY`。渲染需要可用的 Vulkan 设备。下面两次运行分目录保存。光照脚本使用全仓自带的冻结 trace，布局脚本先比对 trace、pair、几何和验收记录哈希，再从实测松爪位姿开始积分。

~~~bash
source pipeline/portable_env.sh
: "${R1_PY:?set the installed R1 interpreter}"
batch=$(mktemp -d "${TMPDIR:-/tmp}/r1-agent4.XXXXXX")
"$R1_PY" test/tabletop/tabletop7_light_ab.py --repo . --out "$batch/light"
"$R1_PY" test/pipeline/mobile_support_layout_ab.py --repo . --case 456 \
  --evidence outputs/regression/five-intake-20261202/456/episode/evidence \
  --out "$batch/layout"
~~~

[光照复现脚本](../../../test/tabletop/tabletop7_light_ab.py) · [布局复现脚本](../../../test/pipeline/mobile_support_layout_ab.py) · [Agent 4 的下一组试验与 Agent 5 的验收分工](../../../docs/plan/deepplan/agent4_sim_augmentation.md)
