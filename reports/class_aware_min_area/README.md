# Class-Aware Min Area 推理后处理验证

## 1. 代码改动

`scripts/infer.py`：

- `postprocess_defects` 新增 `min_area_by_class: dict[int, int] | None`
- 新增 CLI：
  - `--min-area-by-class "2:320,3:80,4:100"`（默认值）
  - 未列出的缺陷类回退到 `--min-defect-area`（默认改为 **120**）
  - 空字符串 `""` 可关闭类别映射
- `--defect-conf-thresh` 默认值从 `0.35` 改为 **`0.50`**
- 过滤逻辑：
  - Class 2 凹陷：面积 < 320 px 的连通域回退为焊道
  - Class 3 飞溅：面积 < 80 px 回退
  - Class 4 未熔合：面积 < 100 px 回退
  - 其他缺陷类：使用 120 px fallback

验证命令：

```text
--morph-kernel 0 --seed 0
--defect-conf-thresh 0.50
--min-defect-area 120
--min-area-by-class "2:320,3:80,4:100"
```

Baseline 对照：`--defect-conf-thresh 0.0 --min-defect-area 0 --min-area-by-class ""`。

## 2. Val 全量（8 帧）

| 指标 | baseline | class-aware | 变化 |
|---|---:|---:|---:|
| 焊道 IoU | 0.9022 | 0.9027 | +0.0005 |
| 凹陷 IoU | 0.5251 | 0.5251 | 0 |
| 飞溅 IoU | 0.0000 | 0.0000 | 0 |
| **未熔合 IoU** | 0.5826 | **0.5957** | **+0.0131** |
| 前景宏 Dice | 0.5934 | 0.5960 | +0.0026 |
| 凹陷实例 Recall | **0.7874** | 0.7323 | **-5.5 pp** |
| 凹陷实例 Precision | 0.7194 | **0.8692** | **+15.0 pp** |
| 未熔合实例 Recall | 0.9375 | 0.9375 | 0 |
| 未熔合实例 Precision | 0.7895 | **1.0000** | **+21.1 pp** |

结论：

- **未熔合被完整保留**：IoU 反而略升，实例 Recall 不变（0.9375），Precision 从 0.79 提升到 1.00。
- 凹陷 Precision 大幅提升，但 Recall 下降 5.5 pp（部分真实小凹陷被 320 px 阈值过滤）。
- 飞溅在 val 上本身只有 117 px，IoU 仍为 0；该类的验证信号太弱。

## 3. Val frame_0019

| 指标 | baseline | class-aware | 变化 |
|---|---:|---:|---:|
| 焊道 IoU | 0.9081 | 0.9082 | +0.0001 |
| 凹陷 IoU | **0.5545** | 0.5522 | -0.0023 |
| **未熔合 IoU** | 0.4813 | **0.4939** | **+0.0126** |
| 前景宏 Dice | 0.7717 | 0.7749 | +0.0032 |
| 凹陷实例 Recall | 0.8929 | 0.8571 | -3.6 pp |
| 凹陷实例 Precision | 0.8333 | **0.8889** | +5.6 pp |
| 未熔合实例 Recall | 0.8000 | 0.8000 | 0 |
| 未熔合实例 Precision | 0.8000 | **1.0000** | +20 pp |

**未熔合 IoU 恢复到 0.4939（≥0.48）**，凹陷实例 Recall 仍保持 0.857，精度提升到 0.889。目标达成。

![Val frame_0019 对比](compare_val_frame_0019.png)

## 4. Test 盲测

| 指标 | baseline | class-aware | 变化 |
|---|---:|---:|---:|
| 焊道 IoU | 0.8878 | **0.8909** | +0.0031 |
| 前景宏 Dice | 0.9406 | **0.9423** | +0.0017 |
| YOLO 缺陷框 | 68 | **41** | -27 |
| 凹陷像素 | 54,263 | 51,307 | -5.4% |
| 飞溅像素 | 1,036 | **96** | 保留 1 个小颗粒 |
| 未熔合像素 | 3,634 | **2,302** | 保留 12 个组件 |
| 凹陷组件（≥64 px） | 45 | 28 | -17 |
| 飞溅组件（≥64 px） | 4 | **1** | 保留 1 个 |
| 未熔合组件（≥64 px） | 19 | **12** | 保留 12 个 |

与之前全局 `area=350` 的对比：

- 全局 350：Test 只剩 27 个框，飞溅/未熔合全被删除。
- 类别感知：Test 41 个框，**保留 96 px 飞溅和 2,302 px 未熔合**，同时把凹陷碎片从 60 个降到 28 个。

![Test 对比](compare_test.png)
![Test YOLO（41 框，含真实 wP）](test/new/pred_yolo.png)

## 5. 结论与建议

- **类别感知面积过滤达到了预期**：凹陷用 320 px 清掉鱼鳞纹/碎片，飞溅/未熔合分别用 80/100 px 保留真实小缺陷。
- Val 全量未熔合 IoU 0.5826 → 0.5957，frame_0019 0.4813 → 0.4939；未熔合实例 Precision 提升到 1.00。
- 代价是凹陷实例 Recall 在完整 val 上下降 5.5 pp（0.787 → 0.732）。如果召回优先，可把 Class 2 阈值从 320 降到 **200–250**，或在验证集上扫一组 `2:{200,250,320}` 选参。
- Test 无缺陷 GT，以上缺陷框/像素数量只能说明“过滤行为”，不能证明检测精度；建议后续补缺陷标注。
- 飞溅在 val 上只有 117 px，IoU 始终为 0；该类需要更多标注才能可靠评估。

## 6. 文件

- [Val frame_0019 对比](compare_val_frame_0019.png)
- [Test 对比](compare_test.png)
- [Test YOLO 41 框](test/new/pred_yolo.png)
- [Test 四联预览](test/new/pred_v8_preview.png)
- [Val frame_0019 new 四联预览](val_frame_0019/new/pred_v8_preview.png)
- [完整指标 JSON](comparison.json)
- `val_full/baseline/`、`val_full/new/`：8 帧预测
- `test/baseline/`、`test/new/`：测试预测与可视化