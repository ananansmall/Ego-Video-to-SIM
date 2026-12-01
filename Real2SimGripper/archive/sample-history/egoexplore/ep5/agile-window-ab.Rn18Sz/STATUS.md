# A/B 接触窗验证 — 当前状态与精确续跑命令

日期:2026-11-14。目录:`examples/egoexplore/ep5/agile-window-ab.Rn18Sz`。
基线哈希:`baseline.sha256`(原片 36a8f86c…、BASE pair 96b796e4…、oven-fixed trace b4bbcb59…、
门/腔碰撞体)。

## 已完成

1. **P0** ✓:目录、哈希、`refine_agile_windows.py --help` 验证(窗表驱动入口已交付同目录)。
2. **窗口选择 ✓**:ep5 place/release 窗 **F567-588**(F447 后证据最完整的接触窗——
   preflight MANO 拟合 8 帧 F567-588 + 触觉 + PhysX 三帧承重 F597-599 + 实测开爪 F600)。
   `windows.json` 四窗全字段(W0 接近/W1 抓取/W2 左手交接观测/W3 放置释放)。
3. **seed 组装 80%**(`contact-replay.qDMqST/agile/seed_aligned_place/`):
   - 手部契约完整:`seq_mano_right/{rgb, mask/hand, moge, hand_processed/mano_transforms.npz,
     wilor/*}`(27 帧源映射 source_frame_map.json)
   - 物体侧已算:计划瓶轨迹(sim)→ EF3R 相机系位姿(registered-diagnostic 相似逆变换)、
     瓶网格栅格化掩膜(mask_object/)
   - 缺:place 窗 8 帧的 MoGe 深度(preflight 只覆盖 grasp 窗 19 帧)

## 精确续跑命令

### 1) place 窗 MoGe 深度补齐(8 帧,GPU ~5 min)

```bash
cd /cto_studio/linzhengan/mano_ws/AGILE
MOGE_ENV=<moge conda env>  # run_sequence.sh 所用 MoGe 环境
python external/MoGe/moge_run.py --input <8 帧绝对路径列表> --out \
  examples/egoexplore/ep5/contact-replay.qDMqST/agile/moge_place
# 输出 00019-00026.png 对齐 seq_mano_right 行号,复制进
# agile-ep5-preflight.BmuXlp/contact_windows/seq_mano_right/moge/
```

### 2) 臂 A:原初值 → AGILE(GPU ~20 min)

```bash
AGILE_PY=/home/linzhengan/miniconda3/envs/agile-optim/bin/python
PREV=examples/egoexplore/ep5/contact-replay.qDMqST
PYTHONPATH=/cto_studio/linzhengan/mano_ws/AGILE \
"$AGILE_PY" "$PREV/refine_agile_windows.py" \
  --map  examples/egoexplore/ep5/replay-next.e5kCas/../../registration-keyframes.ruwkkg2l/ras_raw.npz \
  --geometry "$PREV/ep5/refined" \
  --seed-aligned "$PREV/agile/seed_aligned_place" \
  --config  <AGILE 数据契约 config(由 456 config 派生,data_dir 指向 seq_mano_right)> \
  --windows "$PREV/ep5/windows.json" \
  --frames-map "$PREV/agile/seed_aligned_place/frames_map.json" \
  --output  agile/window_ab_fit
```

### 3) 臂 B:4D-HOF 初值 → 同配置 AGILE

- **缺项(具体)**:conda env `4dhof` 未建成(setup_env.sh 两次在 conda/pip 段失败,
  日志 `/tmp/ep5build/4dhof_setup{,2}.log`);checkpoint `checkpoints/4dhof.pth`(1.41 GB)
  与 `_DATA/ho3dv3_init/`、`_DATA/mano/` **已就位**;HO3D 格式适配(F450-469 帧 + MoGe
  深度 + init-root=F455 拟合瓶姿)脚本未写。
- 就绪后:`infer_ho3d.py --checkpoint … --init-root <ep5 init> --ho3d-root <适配目录>`
  → 物体/手位姿 → 换算 AGILE 初值 → 同配置 AGILE 重跑。

### 4) 留出帧评测(两臂同评)

```bash
python3 ab_evaluate.py fit_dir_a fit_dir_b   # 脚本待写:瓶投影 IoU vs SAM3 掩膜、
# 投影 MANO 关节 vs 手套 21 关节、手物相对距离、F455/F470 边界跳变
```

### 5) 胜者 → 新 pair → R1 后处理关/开

```bash
# pair 生成:refine_contact_windows.py 主流程 + 窗表(窗外=重定向参考,contact_blend=0)
# replayer 新增 --postprocess off|on(smooth_wbc_track 时序优化,on 路重算 FK/限位/净空)
# 两路 IK/物理/渲染/审计命令见任务书第三、五节模板
```

## 关键文件

- 窗表:`contact-replay.qDMqST/ep5/windows.json`
- 入口:`contact-replay.qDMqST/refine_agile_windows.py`(已验证 --help)
- seed:`contact-replay.qDMqST/agile/seed_aligned_place/`(手全、物待深度)
- 基线:`baseline.sha256`;烘箱对照(修复+门/腔):`contact-replay.qDMqST/ep5/physics_oven_fixed/`
  (审计 pass,scene_load_check door/cavity=True)
