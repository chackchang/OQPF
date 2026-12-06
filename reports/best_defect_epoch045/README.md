# best_defect 单帧推理可视化与量化评估

- 权重：`checkpoints/oqpf_putr_dual_generalize_fintun/best_defect.pt`（训练 epoch 45）
- 验证帧：`datasets/waam_r8/val/frame_0019`（焊道 + 凹陷 + 未熔合）
- 测试帧：`datasets/test_20261203/1`（GT 只有焊道，无缺陷标注）
- 推理设置：`num_samples=4`；`raw` 为原始 argmax（无形态学、无最小面积过滤、无置信度回退）
- `post` 为可视化用的后处理：仅对 Class 2 做 9×9 闭运算

## 1. Val frame_0019

### 1.1 逐类像素指标（raw）

| class | support | Dice | Precision | Recall | IoU |
|---|---:|---:|---:|---:|---:|
| 1 焊道 | 458,823 | 0.9490 | 0.9537 | 0.9444 | 0.9030 |
| 2 凹陷 | 47,954 | 0.6931 | 0.6190 | 0.7873 | 0.5303 |
| 3 飞溅 | 0 | - | - | - | - |
| 4 未熔合 | 2,311 | 0.7152 | 0.8070 | 0.6421 | 0.5566 |
| **前景宏平均** | 3 类 | **0.7858** | 0.7932 | 0.7913 | 0.6633 |

- 前景二值 IoU：**0.9749**，F1 0.9873，Precision 0.9796，Recall 0.9951
- 后处理前后指标几乎不变（前景宏 Dice 0.7858 → 0.7853），说明闭运算只影响边缘细节

### 1.2 凹陷（Class 2）实例级检出

| variant | GT 实例 | 预测实例 | 匹配 GT | Detection Recall | Precision | FP |
|---|---:|---:|---:|---:|---:|---:|
| raw | 28 | 31 | 24 | **0.8571** | 0.7742 | 7 |
| post | 28 | 31 | 24 | 0.8571 | 0.7742 | 7 |

### 1.3 可视化文件

- [四联预览（RGB / GT / 预测 / 叠加）](val_frame_0019/pred_v8_preview.png)
- [RoI 放大四联图](val_frame_0019/pred_v8_roi_zoom.png)
- [预测叠加图](val_frame_0019/pred_v8_overlay.png)
- [YOLO 风格缺陷框（33 个缺陷组件）](val_frame_0019/pred_yolo.png)
- [原始预测标签](val_frame_0019/pred_raw.png)
- [逐类指标 JSON](val_frame_0019/metrics.json)

## 2. Test test_20261203/1

> 该测试板 GT 只有焊道（921,714 px），Class 2/3/4 support 为 0，因此缺陷指标不可用；预测出的缺陷实例一律按误报统计。

### 2.1 逐类像素指标（raw）

| class | support | Dice | Precision | Recall | IoU |
|---|---:|---:|---:|---:|---:|
| 1 焊道 | 921,714 | 0.9355 | 0.9603 | 0.9119 | 0.8788 |
| 2/3/4 | 0 | - | - | - | - |
| **前景宏平均** | 仅焊道 | **0.9355** | 0.9603 | 0.9119 | 0.8788 |

- 前景二值 IoU：**0.9497**，F1 0.9742，Precision 0.9621，Recall 0.9867
- 后处理前后焊道指标基本不变（IoU 0.8788 → 0.8783）

### 2.2 缺陷预测（无 GT，仅供观察）

| variant | 预测凹陷实例 | 说明 |
|---|---:|---|
| raw | 79 | 无缺陷 GT，全部不可验证 |
| post | 74 | 9×9 闭运算后减少 5 个碎片 |

### 2.3 可视化文件

- [四联预览（RGB / GT / 预测 / 叠加）](test_1/pred_v8_preview.png)
- [RoI 放大四联图](test_1/pred_v8_roi_zoom.png)
- [预测叠加图](test_1/pred_v8_overlay.png)
- [YOLO 风格缺陷框（72 个缺陷组件）](test_1/pred_yolo.png)
- [原始预测标签](test_1/pred_raw.png)
- [逐类指标 JSON](test_1/metrics.json)

## 3. 完整验证集指标（训练 epoch 45）

| 指标 | 图像头 | 点云头 |
|---|---:|---:|
| 焊道 IoU | 0.9006 | 0.8997 |
| 凹陷 IoU | 0.5073 | 0.5104 |
| 飞溅 IoU | 0.0000 | 0.0000 |
| 未熔合 IoU | **0.6050** | **0.6101** |
| 前景 mIoU（fg_miou） | 0.5041 | — |
| 缺陷加权指标（defect_miou） | **0.5385** | — |

- `defect_miou = 0.35*img_c2 + 0.35*pt_c2 + 0.15*img_c4 + 0.15*pt_c4`
- `best_defect.pt` 由该指标选择；训练最后一轮（epoch 59）defect_miou 为 0.5346，低于 epoch 45

## 4. 结论

- 未熔合（Class 4）是当前最稳的缺陷类别：完整验证集 IoU 约 0.60–0.61，frame_0019 单帧 IoU 0.557。
- 凹陷（Class 2）完整验证集 IoU 约 0.51，frame_0019 单帧 IoU 0.530；实例级检出 24/28（85.7%），精确率 77.4%。
- 焊道分割很强：完整验证集 IoU 约 0.90，frame_0019 0.903，测试板 0.879。
- 测试板缺陷预测数量较多（raw 79 / post 74 个凹陷组件），但该板没有缺陷 GT，无法判断真假；需要后续补标注后再评估。
- 对 Class 2 的 9×9 闭运算对验证帧几乎无影响，在测试板上主要减少了 5 个碎片实例。

## 5. 文件索引

- 机器可读汇总：[metrics_combined.json](metrics_combined.json)
- 单帧逐类指标：`val_frame_0019/metrics.json`、`test_1/metrics.json`
- 推理日志：`val_frame_0019/infer.log`、`test_1/infer.log`