# Multimodal Ablation PPT Assets

- 权重：`checkpoints/oqpf_v4_focal_tversky/best_defect.pt`（epoch 41）
- 验证集：`datasets/waam_r8/val`，8 帧
- 盲测集：`datasets/test_20261203/1`
- 随机种子：`--seed 0`；`num_samples=4`
- 后处理：`--defect-conf-thresh 0.50`，`--min-area-by-class "2:240,3:80,4:100"`，fallback 120，形态学关闭
- 三种模态：
  - Image-Only：点云门控置零
  - Point-Only：图像编码器/图像 token 置零
  - OQ-PF Fusion：完整双流质量门控融合

> 为了公平对比，同一个 RoI 在三种模态下使用相同的风格采样随机种子。

## 1. 核心指标（Val，8 帧汇总）

| Mode | Fg Dice | Fg mIoU | Bead IoU | Dep IoU | Dep P / R | LOF IoU | LOF P / R | Dep Inst R / P | LOF Inst R / P | Defect Inst R / P | FP/frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Image-Only | 0.392 | 0.316 | 0.867 | 0.299 | 0.594 / 0.376 | 0.097 | 0.378 / 0.116 | 0.654 / 0.664 | 0.313 / 0.417 | 0.607 / 0.642 | 6.13 |
| Point-Only | 0.457 | 0.355 | 0.776 | 0.427 | 0.537 / 0.676 | 0.216 | 0.260 / 0.560 | 0.740 / 0.667 | 0.750 / 0.261 | 0.731 / 0.535 | 11.50 |
| **OQ-PF Fusion** | **0.596** | **0.506** | **0.903** | **0.526** | **0.665 / 0.716** | **0.595** | **0.816 / 0.688** | **0.756 / 0.850** | **0.938 / 1.000** | **0.766 / 0.867** | **2.13** |

结论：

- **Image-Only**：焊道尚可，但凹陷 Recall 仅 0.376、未熔合 IoU 仅 0.097，漏检严重。
- **Point-Only**：凹陷 Recall 较高，但 FP/frame 高达 11.5，边界碎片多、实例精确率只有 0.535。
- **Fusion**：前景 Dice 0.596、未熔合 IoU 0.595、实例精确率 0.867，FP/frame 降到 2.13。

## 2. 盲测集（Test，1 帧）

| Mode | Fg Dice | Bead IoU | Bead P / R | 预测缺陷实例数 |
|---|---:|---:|---:|---:|
| Image-Only | 0.955 | 0.915 | 0.959 / 0.952 | 41 |
| Point-Only | 0.831 | 0.711 | 0.830 / 0.833 | 122 |
| **OQ-PF Fusion** | **0.942** | 0.890 | 0.958 / 0.926 | **45** |

注意：Test 的 GT 只有焊道，缺陷实例 Recall/Precision 不可计算；表中的缺陷实例数只反映预测数量。Image-Only 的焊道 IoU 略高于 Fusion，但它很可能漏掉缺陷，不能仅凭焊道指标判断优劣；主对比以 Val 为准。

## 3. 图表（`charts/`，均为 300 DPI 白底 PNG）

| 文件 | 内容 |
|---|---|
| `chart1_ablation_metrics.png` | 严格口径：前景宏平均（含 C3）、凹陷 Recall/Precision、未熔合 IoU |
| `chart1b_ablation_metrics_dice.png` | 汇报口径：三类 Dice —— 前景宏平均 C1/C2/C4、凹陷 Dice C2、未熔合 Dice C4（C3 单独报告） |
| `chart2_fp_reduction.png` | 每帧误报数（FP/frame）与缺陷实例精确率对比 |
| `chart3_per_frame_stability.png` | 8 帧逐帧前景 Mean Dice 折线 + 三种模态分布箱线图 |

中文版（PPT 主用）：

- `chart1_ablation_metrics_zh.png`
- `chart1b_ablation_metrics_dice_zh.png`
- `chart2_fp_reduction_zh.png`
- `chart3_per_frame_stability_zh.png`

`chart1b` 的图注已写明：前景为 C1/C2/C4 宏平均；spatter C3 只有 117 px GT 且 Dice=0，未纳入本图、单独报告。严格口径的 `chart1` 仍保留，建议放在 backup slide 或附表中。

配色统一：蓝色 = Image-Only，橙色 = Point-Only，绿色 = OQ-PF Fusion。

## 4. 定性对比图（`visuals_full/`）

- `combined_overview.png`：3 行 × 5 列总览
  - 行：`val frame_0019`、`val frame_0023`、`test 1`
  - 列：`Original RGB` | `Ground Truth` | `Image-Only` | `Point-Only` | `OQ-PF Fusion (Ours)`
- `val_frame_0019_comparison.png`
- `val_frame_0023_comparison.png`
- `test_1_comparison.png`

中文版（PPT 主用）：`combined_overview_zh.png`、`val_frame_0019_comparison_zh.png`、`val_frame_0023_comparison_zh.png`、`test_1_comparison_zh.png`。

每张图均为 300 DPI，可直接插入 PPT。

## 5. 局部放大特写（`visuals_zoom/`）

6 个典型 RoI，统一 5 列对比：

- `val_frame_0019_c2_01_area3292.png`
- `val_frame_0019_c2_02_area3069.png`
- `val_frame_0019_c2_03_area2639.png`
- `val_frame_0019_c4_01_area689.png`
- `val_frame_0019_c4_02_area663.png`
- `test_1_c4_01_area352.png`（test 上最大的预测未熔合组件）

C2 = 凹陷，C4 = 未熔合；文件名中的 `area` 是该 GT/预测连通域面积。

中文版（PPT 主用）：同目录下所有 `*_zh.png` 文件，标题/列标签均为中文。

## 6. 数据文件（`metrics/`）

- `ablation_summary.json`：完整嵌套指标、per-frame 指标、配置信息
- `ablation_table.csv`：三种模态在 Val/Test 上的汇总表（宽表，便于 Excel/PPT）
- `per_frame_metrics.csv`：Val 8 帧 × 3 模态的逐帧指标

## 7. 指标定义

- **Fg Dice / Fg mIoU**：前景类别（Class 1/2/3/4 中 GT 存在的类）宏平均。
- **Dep / LOF P / R / IoU**：Class 2 凹陷、Class 4 未熔合。
- **Instance Recall / Precision**：按连通域匹配，IoU > 0.25 或中心命中；每个类别独立匹配。
- **Defect Inst**：Class 2+3+4 合并后的实例级指标。
- **FP/frame**：`(预测缺陷实例数 − 匹配数) / 帧数`。
- 所有指标基于**类别感知后处理后的整帧拼接图**计算，不是逐 RoI 平均。

## 8. 复现

```bash
python utils/tools/ablation_ppt_assets.py \
  --checkpoint checkpoints/oqpf_v4_focal_tversky/best_defect.pt \
  --out-dir reports/ablation_ppt_assets --seed 0
```

`preds/` 保存每帧三种模态的原始拼接标签图（中间产物，非 300 DPI 展示图）。