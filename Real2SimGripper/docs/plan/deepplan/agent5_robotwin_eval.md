# Agent 5 · 用 RoboTwin 独立评测

移动 HDF5 的逐工位读回用[项目检查器](../../../pipeline/agent5/test/robotwin/check_mobile_episode.py)。从本次释放授权向后核对实测开爪，再核对撤腕；下一次授权、重新接触或目标支撑切换即结束本次查找。缺失事件记为空值，保留每一站自己的结果。

源相机覆盖按本回合的合成记录检查。存在注册相机输入时，校验相机注册包、标定帧、源视角帧表及对应视频的身份。若原执行没有注册相机，源相机有效掩码必须全为假，HDF5 记录 `source_camera_recorded=false`，省去源视角内参、沿用帧表和源视角渲染视频。机器人头部、右腕、原片与仿真合成仍逐路核对。展示视频按实际解码的显示时间戳（PTS）对齐回放行，要求时间递增且每帧唯一最近的参考行就是该行；编码 FPS 和参考 FPS 分别保留。此检查只验证展示时序，控制周期的恢复回放另验。加载共享相机标定或关节清单时，要给出与该回合模型及输入相符的依据。[导出](../../../pipeline/agent3/stage2/export_mobile_episode.py) · [读回](../../../pipeline/agent5/test/robotwin/check_mobile_episode.py)


**要回答的问题**是我们的示教、执行方法或训练出的策略能否在可重复的外部任务上完成拿起、转移和放下。先确认被测对象。Agent 3 交来的冻结轨迹可以测给定任务、初态和控制器；要评价从新图像生成动作的策略，还需可调用的策略、权重及训练数据说明。两类成绩应各占一列。

本项目的下一项内部验收是从场景初态重发原控制指令，并独立判定可读性、时序同步、结果复现和操作成功。RoboTwin 官方任务评分另列。[统一蓝图](README.md#完整回合同初态回放与操作变体)

## Agent 5 接收什么样的 episode

**一个 episode 是一次从初态连续执行到终态的机器人操作。** 同一次执行产生的观测、命令、实测状态和任务结果要能按时间逐行对应。Chairbottle 从木椅重抓到白椅放稳可有多个接触窗和工位，仍属于同一次连续执行；改变摩擦或重置场景重新运行，则另给 episode ID。每个 HDF5 是该次执行的一种导出，完整交付还包括清单、trace、逐帧表、判定和视频。[总数据契约](../../data/format.md) · [Agent 1–6 交付表](../delivery.md)

### 第一份可以读回的样本：桌面 7

表中是桌面 7 导出器目前实际写出的字段。T 表示导出的执行行数，本例 T=113。物理在每行内推进多个子步。下面的读回测试逐行与执行 trace 比较。[导出端](../../../examples/tabletop/7/replay_frozen.py) · [HDF5 与 JPEG 写入](../../../pipeline/shared/episode_hdf5.py) · [Agent 5 读回端](../../../pipeline/agent5/test/robotwin/check_r1_episode.py)

| HDF5 字段 | 形状、单位和含义 | 消费方式 |
|---|---|---|
| `timeline/source_frame`、`timeline/command_frame`、`timeline/sim_time_s` | 各 [T]；原片帧号、执行器选用的命令行索引、从首个物理子步起累计至本行末的秒数 | 用帧号查原片，用物理时间验持续承重；局部减速时保留两种时间 |
| `action/right_arm_joint_states`、`state/right_arm_joint_states` | 各 [T,6]，本例右臂关节目标和实际回读，rad | 两者分列以求跟随误差；学习动作时明确以关节目标为监督 |
| `action/right_ee_joint_states`、`state/right_ee_joint_states`、`physics/right_fingers_q` | 前两者 [T,1] 为两指移动关节的命令或实测**均值**（m），最后一项 [T,2] 为实测两指关节位置 | 全开口宽度需要结合机械几何换算 |
| `action/right_ee_poses`、`state/right_ee_poses`、`object/case_pose` | 各 [T,7]，世界系 xyz（m）及四元数 wxyz。分别来自参考指垫目标、实测指垫、实测鸭子刚体 | EE 参考和最终关节下发可能有差异；物体真值供离线验收或显式标注的监督 |
| `action/base_se2`、`state/base_se2` | 各 [T,3]，底盘目标与实测 x、y、yaw（m、m、rad） | 验到站、转向和持物搬运 |
| `vision/<camera>/colors`、`shape`、`intrinsic_matrix`、`extrinsics_matrix` | 各帧独立 JPEG 字节，图像形状 H/W/C，逐帧相机内外参。桌面 7 四路为 front、side、overhead 和 robot_fpv | 本例 robot_fpv 为右腕；移动样本还需独立登记机身头部、同源相机与缺测状态。相机名与坐标约定随清单交付 |
| `physics/contact_impulses`、`chair_vertical_impulse`、`substeps`、`bilateral_substeps`（均在 physics 下） | 各接触体每帧累积冲量 N·s、蓝盘竖直冲量、物理子步数、双指同时接触子步数。冲量列名见对应 trace 的 contact_columns | 用于判定承重和开爪顺序；本例沿用旧名称 chair 表示蓝盘 |
| 属性与旁件 | HDF5 有源片、机器人、版本、帧数、pair 包和 trace SHA、导出器训练标签；`verdict.json`、评分配置和审计结果随包交付 | 先验身份，再验成功。导出器的历史训练标签与本轮 ≥1 秒独立放稳分开登记 |

**从仓根重现导出并读回。** 使用已有 R1 环境、可用 Vulkan 渲染设备和随仓物理记录。它重新渲染同一执行，物体运动取自冻结 trace。该例应生成 `episode_diagnostic.hdf5`。

~~~bash
set -eu
p="${R1_PY:?set the R1 Python from docs/INSTALL.md}"
export PYTHONPATH="$PWD/pipeline/shared:$PWD/scripts/compat${PYTHONPATH:+:$PYTHONPATH}"
physics=outputs/experiments/tabletop7-friction.nnzytu46/tabletop-7/7/baseline
mkdir -p outputs/experiments
out=$(mktemp -d "$PWD/outputs/experiments/tabletop7-export.XXXXXXXX")
cp "$physics/verdict.json" "$out/"
"$p" examples/tabletop/7/replay_frozen.py inputs/tabletop/7/frozen/package "$out" --render-trace "$physics/exec_trace.npz"
"$p" pipeline/agent5/test/robotwin/check_r1_episode.py "$out/episode_diagnostic.hdf5" "$physics"
~~~

**本次可下载的实例。** 113 行的物理字段读回通过，四路图像各检查首尾帧。蓝盘独立支撑 0.532 s，末 15 帧漂移 3.801 mm，导出器标记为诊断样本。直接下载后可只执行上面的最后一条检查命令，把第一个参数换为下载文件。[HDF5 实例](../../../outputs/experiments/deepplan-eval-20261202/tabletop7-episode/episode_diagnostic.hdf5) · [读回结果](../../../outputs/experiments/deepplan-eval-20261202/tabletop7-episode/readback.json) · [物理判定](../../../outputs/experiments/tabletop7-friction.nnzytu46/tabletop-7/7/baseline/verdict.json)

### 从诊断样本到正式移动数据集

- **交付身份。** 建议每次运行登记 episode_id、source_video_sha256、源帧范围、场景/标定版本、物体 ID、任务指令、具身、控制模式、变体/seed、受控手侧和有效掩码。冻结包、增强包各有独立 ID，并可追溯同一源片。首选公开索引引用原产物，不重复拷贝大文件。
- **轨迹和事件。** 移动样本保留双手来源、实际参与交互的手、工位和接触窗。按时钟记录空载接近、闭爪、实际离台、搬运、承重、实测开爪、撤离和重抓，缺相机或手部观测显式标缺。桌面 7 的诊断 HDF5 保存右臂。Chairbottle 已有移动 HDF5，含双臂实测、多工位事件和缺测掩码；双臂同时有任务命令的回合仍待验证；移动 Stage 2 已有的 trace、CSV、MP4 可先按[交付合同](../delivery.md)消费。
- **训练与评测。** 状态/视觉观测、动作目标、离线物体真值和评价标签分组。策略只能读取部署时约定的观测。训练/验证/测试先按原片和场景分组，再分 seed，防止同片不同扰动跨集合。保留失败 episode 作诊断；进入正式训练清单须绑定当次验收标准并通过。若要交给 RoboTwin/XPolicyLab 或 LeRobot，另做动作顺序、具身、相机解码、图像色序、时间步和 split 对照。当前 7 号读回通过只验证仓内格式；官方策略成绩仍需要官方环境中的真实回合。

## 两套成绩怎样读

| 评测线 | 首选任务和输入 | 报告内容 | 可行性 |
|---|---|---|---|
| 官方 RoboTwin 任务 | 从 `move_pillbottle_pad` 单任务开始，跑通再加 `handover_block`；锁环境提交、资产、具身、动作类型、相机、策略 checkpoint | 保留任务原有 `check_success` 和各任务成功数/尝试数； clean 与 randomized 各自列出 | 调度 4/5；真实策略成绩 3/5，依赖适配器和权重 |
| 项目 R1 移动任务 | 五个冻结样本；Chairbottle 覆盖木椅落座重抓及白椅放稳。使用当前同源相机、R1 关节与底盘 | 沿用项目逐工位物理指标，再比较独立任务中是否复现相同的失效机制 | 已有回放 4/5；在 RoboTwin 实现等价移动任务 2/5 |
| 可选策略训练收益 | 同一策略架构、数据规模与训练预算，用 A4 增强训练对照普通训练 | 同一未见种子、资产/布置上的官方成绩和 R1 项目成绩分别报 | 2/5，需训练/评测数据分离和可运行策略 |

本仓保留 [RoboTwin 环境片段](../../../third_party/RoboTwin/) 和 [R1 桌面适配代码](../../../pipeline/shared/robotwin_r1_duck_grasp.py)。可借 [药瓶任务的专家动作及成功条件](../../../third_party/RoboTwin/envs/move_pillbottle_pad.py) 核查是否真在转移物体。发布包未包含完整上游调度器和 XPolicyLab。使用项目登记的固定版本，环境改动通过单列补丁追踪，并记录资产版本。[依赖出处](../../../pipeline/dependencies/README.md) · [RoboTwin 2.0 论文](https://arxiv.org/abs/2506.18088) · [固定版本安装及评测说明](https://github.com/RoboTwin-Platform/RoboTwin/tree/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f) · [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab)

## 第一次怎样在一张卡上启动

从 Real2SimGripper 仓根开始，用同一个 Bash 会话执行两段。先按上游说明安装模拟器依赖、任务资产以及所选 policy 的环境和 checkpoint，记录许可证与哈希。能共用已验证环境时共用，冲突时只隔离官方评测环境。第一段将上游放到本机缓存，批次保留代码版本和单任务调度表。可用 `ROBOTWIN_ROOT` 指向已有同版本 checkout。已有 checkout 若改动或版本不同，先选择独立路径。

~~~bash
set -eu
project="$(pwd -P)"
mkdir -p "$project/outputs/experiments"
run="$(mktemp -d "$project/outputs/experiments/robotwin-eval.XXXXXXXX")"
rev=ea8b21121ebb3cd201ff5b3fe361944ac94eda3f
root="${ROBOTWIN_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/real2sim/RoboTwin-$rev}"
if [ ! -e "$root" ]; then
  mkdir -p "$(dirname "$root")"
  git clone --no-checkout https://github.com/RoboTwin-Platform/RoboTwin.git "$root"
  git -C "$root" checkout --detach "$rev"
fi
test "$(git -C "$root" rev-parse HEAD)" = "$rev"
test -z "$(git -C "$root" status --porcelain --untracked-files=no)"
git -C "$root" submodule update --init --recursive XPolicyLab
git -C "$root" submodule status --recursive > "$run/submodules.txt"
printf '%s\n' "$rev" > "$run/robotwin-revision.txt"
git rev-parse HEAD > "$run/project-revision.txt"
cat > "$run/single-task.yml" <<'YAML'
gpu_ids: "0"
jobs_per_gpu: 1
num_workers: 1
tasks:
  - move_pillbottle_pad
YAML
cd "$root"
bash scripts/eval_policy.sh multitask --help
~~~

环境与资产齐备后，可在上游目录用 `bash collect_data.sh move_pillbottle_pad demo_clean 0` 取得专家对照。该脚本先搜索种子再回放采集，数量由 task config 决定。它结束时会清理该任务数据目录里的临时缓存，首次试采应使用独立工作目录或独立任务配置，已有原始数据先保留。[固定版采集脚本](https://github.com/RoboTwin-Platform/RoboTwin/blob/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f/collect_data.sh)

做小批验证时复制并登记配置，保存失败尝试和最终采集的 seed。若只使用发布的预采集示教，将结果标注为离线参照。只验证调度时，可使用官方 demo 占位适配器。从上面命令进入的 RoboTwin 目录运行，沿用已经创建的单任务配置。此命令到打印排程为止，计分回合为零。

~~~bash
for variant in demo_clean demo_randomized; do
  bash scripts/eval_policy.sh multitask --config "$run/single-task.yml" \
    --policy-name demo_policy --ckpt-name demo --env-cfg-type arx_x5 --action-type joint \
    --policy-conda-env base --eval-env-conda-env base --seed 0 --task-config "$variant" \
    --output-dir "$run/$variant" --dry-run
done
~~~

要实际评价指定策略，下面命令需要四个已填实值的环境变量。POLICY_NAME 为 XPolicyLab 中可导入的适配器，CKPT_NAME 为该适配器识别的 checkpoint 名，POLICY_ENV 与 ROBOTWIN_ENV 为已安装环境名。下面按默认 aloha-agilex 具身给出 `arx_x5` 和 `joint` 的示例，执行前核对策略实际输出。若采用 EE 动作则使用 `ee` 并核验姿态和坐标。调度器的 `--action-type joint` 在环境层对应 `qpos`。更换具身必须同步更换动作布局与 task config。[上游评测说明](https://robotwin-platform.github.io/doc/usage/xpolicylab.html) · [固定版本调度器参数](https://github.com/RoboTwin-Platform/RoboTwin/blob/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f/scripts/eval_policy_multitask.py)

~~~bash
: "${POLICY_NAME:?fill installed adapter name}" "${CKPT_NAME:?fill checkpoint name}"
: "${POLICY_ENV:?fill policy conda env}" "${ROBOTWIN_ENV:?fill simulator conda env}"
test -d "XPolicyLab/policy/$POLICY_NAME"
args=(multitask --config "$run/single-task.yml" --policy-name "$POLICY_NAME"
      --ckpt-name "$CKPT_NAME" --env-cfg-type arx_x5 --action-type joint
      --policy-conda-env "$POLICY_ENV" --eval-env-conda-env "$ROBOTWIN_ENV"
      --seed 0 --test-num 3)
for variant in demo_clean demo_randomized; do
  bash scripts/eval_policy.sh "${args[@]}" --task-config "$variant" --output-dir "$run/$variant" --dry-run
done
~~~

确认任务资产、策略权重、动作接口和资源后，在同一 Bash 会话中单独执行正式评测。

~~~bash
for variant in demo_clean demo_randomized; do
  bash scripts/eval_policy.sh "${args[@]}" --task-config "$variant" --output-dir "$run/$variant"
done
~~~

**适配器验收先于成功率。** 对一个回合打印每个观测的形状、左右手顺序、单位、相机、时间戳，以及输出维数、动作频率、夹爪开合极性、绝对/增量指令。保存零动作保持和单轴小动作的仿真回读。R1 双臂和移动底盘与上例默认具身存在自由度差异；如做跨具身适配，另登记具身、映射与不可观测自由度，先验 FK 与手侧。专家示教可使用仿真内部状态；测部署策略时只提供声明的传感器、机器人状态与指令。未来原片帧、真值物姿、成功判据只作离线诊断。专家复跑验证任务可解，冻结轨迹验证执行接口，各自单列。

**如何判分。** 每个调度 job 记录起始 seed、实际尝试过及接受的 episode seed、专家筛掉数、初始化/资产错误数、超时数和策略运行数。相同起始 seed 在 clean/randomized 中可能产生不同的有效回合；只对真实共同 ID 计算配对差，另列全量结果和覆盖率。每任务保留官方成功数/有效评测数及 Wilson 95% 区间，另报从全部请求到有效评分的漏斗。若做正式比较，先冻结任务、样本量与留出种子，建议每任务每设置先取 30 个有效回合作为起点，并报告区间宽度；先导的 3 回合只验证接线。项目侧另列实际夹持、离台、滑移、承重开爪、1 秒独立支撑和跨工位失败点。无源视频的官方任务用初态、指令、官方相机替代原片面板，明确标注视角，保留成功与失败录像。

## 直接发给 Agent 5

~~~text
阅读 docs/plan/deepplan/agent5_robotwin_eval.md。从独立固定的 RoboTwin checkout 初始化 XPolicyLab，校验资产、策略、权重、具身与动作协议。先按本页命令对单卡单任务做 dry-run；保存调度与版本。跑药瓶任务的官方专家作为环境对照，再用声明了观测与动作的冻结策略评测 clean/randomized。做一例 action/observation 往返，核对手侧、夹爪方向、形状、单位及物理回读。记录实际 episode seed、筛除、初始化失败、超时、成功和置信区间；资源允许后再扩到交接任务与留出种子。没有 checkpoint 先交专家和适配验收，写明缺少哪项和如何取得，不报策略成功率。R1 的五条样本和跨工位移动只按项目扩展的名称与指标另列。批次 REPORT.md 交精确命令、版本、日志、逐回合表、成功/失败录像和首个失败阶段；说明哪些结果能支撑 Agent 6 选择现场动作，哪些需要更多数据。
~~~

## Chairbottle 连续移动 episode 的实施与验收

本次从 Agent 3 已完成的一次 Chairbottle 连续执行取数。一次运行的第一行到最后一行属于同一个 episode，桌面、木椅、木椅重抓和白椅用事件与工位区分。选源时核对 trace、实际加载的 pair、源帧和视频出处；保存原始执行结果，缺失的动作或阶段标明证据范围。

| 工作 | 输入 | 输出与验收 |
|---|---|---|
| 锁定运行 | 同一次执行的 trace、配置或回执、对应视频 | 一个运行标识及文件哈希；查起止帧、重复行、尾段和工位覆盖 |
| 写出数据 | 原始执行行、底盘、双臂及夹爪、物体与接触测量 | 一个 HDF5；保持原数组行序、来源键和时间基准。关节以模型名称识别；单独标记缺少的目标、观测及单位 |
| 核对工位 | 支撑体身份、承重、开爪授权、实际开爪、撤离与重抓 | 按物理事件区分实际发生、未发生、缺证据；原片意图和计划目标分别记录 |
| 交付视角 | 与该次执行对应的四宫格、头部和右腕视频 | 记录视角、视频帧到执行行的对应依据；缺少内外参、同源相机或缺帧时注明 |
| 读回验证 | 此次 HDF5、源 trace、发布视频 | 按帧对照，核对视频解码与运行身份，公布可下载的样本和复现命令 |

已交付一条连续 637 行的 Chairbottle 移动回放。原片有 592 帧，末 45 行是物理续跑；两次实测开爪在执行行 173、604，木椅重抓在 224。左臂有实际关节回读、无任务目标，源相机有 37 行独立配准。双臂任务指令的独立验收与训练资格见下节。[批次报告、HDF5、四个视频与命令](../../../outputs/experiments/chairbottle-episode-20261202/chairbottle/REPORT.md) · [A3 导出实现](../../../pipeline/agent3/stage2/export_mobile_episode.py) · [A5 读回检查](../../../pipeline/agent5/test/robotwin/check_mobile_episode.py)

**Chairbottle 的头部外参勘误与 A/B。** 历史 episode 的头部字段记录父连杆位姿；光学安装旋转需补一次。使用当前渲染器先核对记录的是父连杆还是光学位姿。A 仍是两次放稳的对照；启用注册相机监督的 B 未实测开爪。两版视频及 272 mm 的来源见[原批次报告](../../../outputs/experiments/chairbottle-episode-20261202/chairbottle/REPORT.md)。

### 双臂动作如何进入移动 episode

从 Agent 3 的实际下发通道及关节索引判断该回合是右臂加躯干（10 轴），还是两臂加躯干（16 轴）。逐行对照实际下发的关节和指令，分别保留左右臂实测关节、夹爪测量和可用的指垫 FK。左指未下发的行要保留缺失标志。历史 Chairbottle 属于单臂执行，另一只手能被相机观测到、在 Stage 0 有目标，和两只夹爪在物理回合共同承重是三个不同的验收项目。

本批用两个对照分别验尺度和执行记录。一是同帧比较原手骨架、双指开口、两手间距，再按目标到 FK 分层定位尺度与跟随误差。二是把已下发的双臂记录往返写入 HDF5，同时从既有单臂 trace 重导并回读；Agent 4、6 分别保留变体物理和离线标定的结果。已完成 002078 双臂 150 行和单臂 Chairbottle 637 行的重导与回读。HOT3D 历史回放含两臂下发与指垫，不含左指驱动命令，独立检查 94 项通过；Chairbottle 103 项通过。同一 HOT3D pair 在补全左指记录的执行器上已重跑 150 帧，138 行实发左指命令，94 项回读通过。两手共同夹持和示范训练资格仍按物理结果验收。[Agent 3 的实验报告](../../../outputs/experiments/mobile-iteration-20261203/REPORT.md)
