# 6.8 多图关系判断与 Omega 复用

本分支从 9de83d5 切出。保持正式验收运行目录独立，使用新的 output_path。以视频为输入时使用以下命令。

```bash
STAGE1_RELATION_BATCH=5 python mainv3.py --input_video "$VIDEO" --output_path "$OUT" \
  --vggt_model vggt_omega --share_omega --max_frames 16 --max_frames_stage1 4 \
  --use_api_vlm --vlm_checkpoint sensenova-6.8-flash --enable_mobrt
```

Stage 1 使用 Omega 提供给 SimRecon 选帧，Stage 2 从同一输出目录的 cache/raw_omega 读取重力变换前的结果。旧的普通 VGGT 和外部 raw.npz 不作为可复用输入。更换选帧模型可能改变关键帧及识别结果，保留原片与目标清单复核。Stage 1 采样的墙地面掩码不直接传给 Stage 2 的全帧拟合。

输入视频内容、模型代码、权重、采样数量与分辨率参与缓存标识。权重摘要仅在同一缓存目录内且文件路径、设备、inode、大小、mtime 和 ctime 一致时复用。只使用可信输出目录。验证缓存损坏或身份不一致后重新计算。出现 IO 错误时查看日志。每例 16 帧的原始缓存约 215 MiB。

关系判断按图序绑定，默认每批至多 5 帧，结构错误回退逐帧。限流由 API 客户端处理。STAGE1_RELATION_BATCH=1 恢复逐帧，移除 --share_omega 恢复旧选帧路径。两项开关独立。

在 RAS Python 环境的仓库根目录执行测试。

```bash
python -m unittest discover -s test -p test_vggt_omega_cache.py
python -m unittest tools.test_stage1_relationship_batch
```

HOI4D 112 跨进程缓存实测 29.463 秒与 0.280 秒，8 组数据逐字节一致。计时从模型模块导入后开始，不含 SAM3、6.8 请求、资产生成和渲染。
