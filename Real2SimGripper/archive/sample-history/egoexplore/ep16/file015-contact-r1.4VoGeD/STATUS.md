
## §2 同帧配准(2026-11-15) — 部分完成,3 帧干净收敛

脚本:`registration/`(本目录)。方法:SAM3 恒等掩膜 × 稠密 RAS 点云(ras_dense_merged,
49 帧)→ 瓶可见点云 → 度量网格 ICP(共享尺度=1 冻结;阻尼限幅每轮旋转≤15°/平移≤8cm
防对称翻转)。

**世界系对齐(关键修复)**:稠密图为 raw VGGT 世界,stage0 trace 为配准度量世界——从
18 个共同帧的双相机位姿推导相似变换,**scale=2.3732 与 provenance raw_RAS_scale 完全一致,
相机拟合 p95=0.0mm**。同时修复 cloud_in_mask 缺失 w2c 投影的 bug。

结果(registration_metrics.json):
- 28 候选帧 → 6 帧有足量掩膜内点云 → **3 帧干净收敛**:F2202(IoU 0.62→0.63, 中心
  14→13px, 残差 11.0mm)、F4284(0.47→0.52, 24→20px, 11.3mm)、F4296(0.76→0.73,
  6→9px, 8.9mm)
- 3 帧云污染(F2145/2160/4269,残差 700-2950mm)按不确定性标记失败
- 支撑候选(瓶底邻域高度带,分别保留):**瓶底下方 ~10mm 平面带**(台面候选 ✓)、
  瓶底上方 20/50mm 两条带(身份未定)——多高度候选按 §2 要求分别保留,未硬选
- 朝向不确定性:近轴对称锥瓶,yaw 未解析

## §3 待续:逐窗 AGILE(7/7 窗持握验证已过)

- 可消耗窗:interaction_1-7(持握验证 7/7;2/5 沉降已记录)
- AGILE 数据契约缺:ep16 各窗帧的 MoGe 深度(需 MoGe 补跑)+ 物体掩膜(SAM3 已有)
- 入口:`contact-replay.qDMqST/refine_agile_windows.py`(窗表驱动,已验证)
- seed:配准位姿(F2202/4284/4296)+ 原重定向(T_object_pad 各窗已就绪)

## §3 数据契约盘点(2026-11-15)

| 数据 | interaction_1-4 (F2016-2190) | interaction_5-7 (F4302-4416) |
|---|---|---|
| SAM3 物体掩膜 | ✓ (identity_sam3_full_windows F002010-2379) | **缺**(需从 F4302 种子重跑 SAM3 追踪) |
| MoGe 深度 | 需补跑(export_moge.py, moge env, FOVX 由 cam_K 推) | 同左 |
| WiLoR+MANO | 需补跑(demo_vid.py, wilor env) | 同左 |
| RAS 点云/深度 | ✓ ras_dense_merged 49 帧覆盖 F2088-2187(部分)+ F4269-4424(部分) | 同左(部分帧) |
| 配准瓶姿 | ✓ F2202(残差 11.0mm) | ✓ F4284/4296(11.3/8.9mm) |
| T_object_pad/grip | ✓ stage1 windows 全字段 | ✓ |

数据准备命令模板(run_sequence.sh 派生,单窗版):
1. 抽帧:cv2 按 interaction 源帧抽 file-015.mp4 → seq/rgb
2. MoGe:`conda run -n moge python preprocessing/export_moge.py --moge-repo external/MoGe --version v2 --img-path seq/rgb --outdir seq --scene-name moge --fov-x <由 cam_K 推>`
3. WiLoR:`conda run -n wilor python demo_vid.py --img_folder seq/rgb --out_folder seq/wilor_raw` + `filter_wilor` + `process_hand`
4. AGILE:`refine_agile_windows.py`(窗表驱动入口已交付)+ `merge_agile_contact_windows.py` 合并
5. 回放:`replay_multicontact.py`(多窗状态继承)+ `audit_pickplace_trace.py --events`
