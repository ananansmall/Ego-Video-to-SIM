# Agent 2 · 双手与接触测试与交接

[如何运行与修改](../../../docs/agent2/agent2_README.md) · [测试代码](checks/) · [交付内容](delivery/README.md)

## 从仓库根目录验证

~~~bash
"${R1_PY:-python3}" pipeline/agent2/test/checks/test_handoff_checks.py -v
"${EF3R_PY:?}" pipeline/agent2/test/checks/test_public_handoff.py -v
~~~

第一条是 NumPy/SciPy 合同测试，第二条还需 PyTorch 和 OpenCV。第二条构造 12 帧双手输入，执行现有注册生产器与公共 Stage 0，从同一目录恢复后故意改动 F5 右手；另对原生预测和导出同时加入固定偏移，用独立参考检出。两项都在 CPU 上运行。

## 历史 48 帧记录

旧报告记 HOT3D 002088 左右手各 48 帧有效、接触候选左 32／右 31。相同文件名曾用于不同剪辑和缓存，见下面按原片 SHA 核对的批次。复用历史数字前需要找到同一条原片与同一次推理的收据。

下一次接手时在此更新样本、代码版本或改动清单、运行节点、复现命令、通过项和首个失败点，并链接到独立运行目录。每轮详细证据由该目录保留。

### 456 · AGILE 版本和源盒姿

用历史包的配准尺度和相机外参复算 20 帧双指、手腕及其余关节；逐项核对物体网格和哈希后，导出 Stage 0 可读取的稀疏盒姿。正式导出与较早的同片导出构成正反例。运行命令、重投影和执行盒姿的差异见[同一批次报告](../../../outputs/regression/five-intake-20261202/REPORT.md#456--从生产版-agile-到-stage-0-的独立盒姿)。

## HOT3D 002088 · 逐级交接复核

从官方校准的 150 帧视频中定位到源帧 0–47。用已有 ViDiHand2 原生预测、EgoFound3R 接触张量和官方 MANO 解码的 21 个关节作独立对照。按同帧外参从世界系转回相机系，保留米制尺度和左右手顺序；计算误差时没有对预测另做刚体拟合。每行先平均同手 21 个关节的欧氏距离，再对帧汇总。[逐帧、逐手数据](../../../outputs/experiments/agent2-handoff-20261203/hot3d-002088/per_frame.csv) · [实际入口的真值检查](../../../outputs/experiments/agent2-handoff-20261203/hot3d-002088/observation_with_gt.json)

| 手侧 | 双方有效 | 接触候选 | 平均误差 | P95 | 最大值与源帧 |
|---|---:|---:|---:|---:|---:|
| 左 | 48/48 | 28 | 13.95 mm | 22.79 mm | 26.65 mm，F3 |
| 右 | 48/48 | 31 | 15.67 mm | 23.47 mm | 24.56 mm，F26 |

双手观测通过本次位置复核预算。接触候选来自 EgoFound3R；这份手部真值无法验证实际触物。公共入口继续请求 Stage 0，停在 `registration/registration.json` 缺失，返回 3。这个真实批次的世界系目标、双臂 IK 和物理抓放仍待测。仓内 CPU 夹具另验了世界注册、Stage 0、按手侧验接触窗以及缓存恢复，不计入此样本的实测进度。[首个阻塞阶段](../../../outputs/experiments/agent2-handoff-20261203/hot3d-002088/registration_blocked.json)

### 还原本次原片并复查

在仓库根目录运行。Bash 变量 `EF3R_PY` 指向能读原生推理缓存的环境；`AGENT2_RUN` 指向该短片的既有运行（含 `ef3r/`、`vidihand2/` 和 `.pipeline/` 生产收据）。也可用同一原片重跑文档中的两个生产阶段得到新缓存。命令中的 `FFMPEG` 指向 imageio-ffmpeg 发布的 Linux x86_64 FFmpeg 7.0.2；已实测用下面的参数逐字节重建本次输入。仓内另一个同名 48 帧剪辑哈希以 `10bf922c` 开头，其末尾采样不同，应使用它自己的推理结果。

~~~bash
set -eu
src=inputs/agent2/hot3d-002088
mkdir -p outputs/experiments
run=$(mktemp -d outputs/experiments/agent2-handoff.XXXXXXXX)
video="$run/hot3d-48f.mp4"
"${FFMPEG:?set path to FFmpeg 7.0.2}" -loglevel error -i "$src/002088_rgb_rectified.mp4" \
  -frames:v 48 -an -c:v libx264 -threads 16 -pix_fmt yuv420p "$video"
printf '%s  %s\n' 94db93e72a5c2ce785e365f83835451a7bf0712db674d0f13d7b333cb25ddaa1 "$video" | sha256sum -c -
"${EF3R_PY:?}" pipeline/agent2/test/checks/compare_hot3d_002088_gt.py \
  --video "$video" --gt-video "$src/002088_rgb_rectified.mp4" --calibration "$src/calibration_gt.npz" \
  --run "${AGENT2_RUN:?}" --output-dir "$run" --reference-out "$run/official_reference.npz"
"$EF3R_PY" pipeline/agent2/hand/handoff_checks.py --video "$video" --run "$AGENT2_RUN" \
  --stage observation --reference "$run/official_reference.npz" --report-dir "$run/checks"
~~~

[生成参考的代码](checks/compare_hot3d_002088_gt.py) · [原片、模型与推理产物的身份和误差汇总](../../../outputs/experiments/agent2-handoff-20261203/hot3d-002088/summary.json) · [运行 Stage 0 的公共命令](../../../docs/agent2/hand_hoi_setup.md#从原片运行与续跑)

用同一份真实缓存做反例：换成仓内另一条 48 帧剪辑，EgoFound3R 在源视频哈希处拒绝；只交换导出观测两手的坐标而保留原标签，F0 左手首先出现 454.36 mm 的原生关节差异；原生预测和观测同时在 F17 横移 500 mm，逐文件比较仍一致，连续三帧检查报出约 500.5 mm 的掌心折返。另在公共入口夹具中将整条轨迹持续平移 100 mm，用独立参考检出。对实际录制中出现的折返，需要结合原帧和相机运动判断成因。[三个真实缓存反例的输出](../../../outputs/experiments/agent2-handoff-20261203/hot3d-002088/negative_checks.json)

本轮最小 CPU 环境通过七个数据交接测试；含 PyTorch 的 CPU 环境通过生产入口、重复运行和破坏缓存的集成测试。全仓发布检查的七组命令也通过，其中五样本检查使用已有回放记录。[发布检查入口](../../../test/pipeline/run_release_smoke.sh)

## 可选人体先验 · 2026-12-04

在 CPU 上运行以下命令。双手腕点审计和既有交接共 8 项通过，输入收据另 4 项通过。单独的 CLI 夹具检出基线原片哈希和已注册手包哈希错配。缺测右手保留空统计，源帧不连续处跳过相邻位移计算。腕点指标使用合成夹具，真实候选推理和物理对照列入 A/B 计划。

~~~bash
"${R1_PY:-python3}" -m unittest pipeline.agent2.test.checks.test_audit_body_wrist pipeline.agent2.test.checks.test_handoff_checks -v
"${R1_PY:-python3}" test/pipeline/test_input_receipts.py
"${R1_PY:-python3}" -m pipeline.agent2.test.checks.audit_body_wrist --help
~~~

[手包字段、同源真值和下游执行计划](../../../docs/plan/egocentric_body_ab.md)
