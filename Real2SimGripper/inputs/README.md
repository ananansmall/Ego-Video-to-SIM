# 正式运行输入

根 README 中的桌面 7 和 HOT3D Stage 1 使用随 GitHub 克隆下载的输入。五样本共用的 case 清单见 configs/mobile/mobile_suite.json。以后新增正式输入时先核对来源、单文件体积和代码中的读取路径，再按本目录结构提交。

| 目录 | 用途 |
|---|---|
| agent1/ | 456 的场景类别与重建输入 |
| agent2/ | HOT3D 002088 双手短片、校准、缓存和两个 HOI 实验的输入 |
| agent3/hot3d-002078/ | 原始重定向、AGILE 接触窗、窗口原生结果、注册与事件清单 |
| frozen/ | 五个样本的几何、执行 pair 和 Stage 0 轨迹，四条随仓原片 |
| tabletop/7/、vlm/ | 桌面物理回放与 Agent 搜索的冻结输入 |

完整项目的 inputs 在 dgx59 和桌面上。GitHub 另需补的一项为 EgoExplore ep4 原片 inputs/frozen/ep4/file-003.mp4，215,312,207 字节。可从原有项目 inputs/frozen/ep4/ 复制到克隆内同名位置，再按下面的 SHA-256 校验。各输入的字节数、哈希和发布状态见 [发布清单](release.tsv)。

```bash
echo 'ec3829d7ef36a16ec157c8d011665d68aa8bf480678e8f53c630d2d3950dcae2  inputs/frozen/ep4/file-003.mp4' | sha256sum -c -
bash pipeline/run_mobile_suite.sh check
```

## 第三方样本署名与使用条件

HOT3D 数据来自 Meta Platforms Technologies, LLC 和 Prithviraj Banerjee 等作者的 *HOT3D: Hand and Object Tracking in 3D from Egocentric Multi-View Videos*。002078 和 002088 的相机图像、标定和非手部序列观测依 CC BY-SA，手部标注与相应改编依 CC BY-NC-SA，物体模型依 CC BY-SA 加原条款中的禁止销售或用于待售产品的条件。这里的 MP4、校正短片、R1 映射及接触窗是对原数据的摘取、转码、配准或计算结果。原许可适用于对应数据和改编。[HOT3D 项目](https://facebookresearch.github.io/hot3d/) · [HOT3D 数据许可](https://huggingface.co/datasets/bop-benchmark/hot3d/blob/main/hot3d_dataset_license_agreement.pdf) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

HOI4D 纸盒序列来自 Yunze Liu 等作者的 *HOI4D: A 4D Egocentric Dataset for Category-Level Human-Object Interaction*（CVPR 2022）。随仓提供一个视频片段及项目从中生成的配准和机器人轨迹，以便复现实验。该数据集采用 CC BY-NC 4.0。[HOI4D 项目与数据许可](https://hoi4d.github.io/) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
