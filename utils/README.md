# utils — 可视化 / 分析脚本索引

在 **M3DM 根目录** 执行，并确保使用的是项目 venv（`venv\Scripts\python.exe` 或已激活的 `python`）。

目录约定：

- `utils/` 根目录：日常高频可视化工具 + 公共库（`model_utils.py`、`point_rgb_transpose.py`）。
- `utils/paper_analysis/`：论文/分析脚本（gPoE 证明、分布、诊断、badcase、消融）。
- `utils/legacy/`：已废弃/旧 checkpoint 脚本，**不要用于 r5**。
- `tmp/`、`utils/scratch/`：临时脚本和一次性输出（已加入 `.gitignore`）。

---

## 1. 单帧图像头分割（最常用）

```bash
python scripts/infer.py --checkpoint checkpoints/oqpf_labelme6_seed2026_r5/best.pt --sample-dir datasets/waam_official/val/frame_0003 --out vis_r5_val/vis_frame_0003/pred_v8_final_raw.png --suppress-border-defect-px 24 --morph-kernel 0 --device cuda
python utils/visualize_infer_output.py --sample-dir datasets/waam_official/val/frame_0003 --pred vis_r5_val/vis_frame_0003/pred_v8_final_raw.png --out-dir vis_r5_val/vis_frame_0003 --morph-kernel 0 --raw-name pred_v8_final_raw.png --name pred_v8_final
```

- `scripts/infer.py` 默认：`--suppress-border-defect-px 0`、`--morph-kernel 9`、`--morph-iterations 1`、`--morph-classes 2`、`--fi-mode full`、`--device cuda`。
- `utils/visualize_infer_output.py` 默认：`--morph-kernel 9`、`--alpha 0.5`、`--display-width 1000`、`--crop-margin 80`、`--name pred_v8`、`--raw-name pred_v8_raw.png`。
- `--morph-kernel 0` 用于跳过 cv2 形态学（无 libGL 的环境可这样跑）；有 cv2 时可用默认 9。
- 输出：`pred_v8_final_raw.png`、`pred_v8_final_preview.png`、`pred_v8_final_roi_zoom.png`、`metrics.json`。

## 2. 单帧点云头（2D 投影）

```bash
python utils/visualize_point_pred.py --checkpoint checkpoints/oqpf_labelme6_seed2026_r5/best.pt --sample-dir datasets/waam_official/val/frame_0003 --out-dir vis_r5_val/vis_frame_0003 --device cuda --no-ply
```

- 默认：`--radius 2`、`--display-width 900`；`--no-ply` 可避免依赖 open3d（否则会额外生成 `pt_pred.ply`）。
- 输出：`pt_pred_preview.png`、`pt_pred.png`、`pt_pred_raw.png`、`pt_pred.npz`。

## 3. 验证集汇总 contact sheet

先对每一帧执行第 1 步（生成 `pred_v8_final_roi_zoom.png`），再拼：

```bash
python utils/make_val_contact_sheet.py --root vis_r5_val --frames frame_0003 frame_0007 frame_0012 frame_0018 frame_0024 frame_0028 --out vis_r5_val/vis_val_contact_sheet.png --zoom-name pred_v8_final_roi_zoom.png --width 1800
```

- 默认：`--zoom-name pred_v8_final_roi_zoom.png`、`--width 1800`、`--label-height 38`。

## 4. 一键 val 汇总（直接从 checkpoint 渲染）

```bash
python utils/split_vis_summary.py --checkpoint checkpoints/oqpf_labelme6_seed2026_r5/best.pt --data-root datasets/waam_official --split val --out vis_r5_val/vis_val_contact_sheet.png --device cuda
```

- 默认：`--data-root datasets/waam_official`、`--classes configs/classes.yaml`、`--split train`、`--device cuda`、`--margin 80`。
- 适合不想逐帧跑 `infer.py` 时的一键汇总。

## 5. 给任意 label map 上色 / 叠加

如果样本目录里有 `rgb.png` + `label.png`：

```bash
python utils/visualize_label.py --sample-dir datasets/waam_official/val/frame_0003 --labels label.png --out-dir vis_r5_val/vis_frame_0003 --alpha 0.5 --max-width 1600
```

- 默认：`--labels label.png img_label.png pt_label.png`、`--rgb rgb.png`、`--out-dir <sample-dir>`、`--alpha 0.5`、`--max-width 1600`。

如果只有“预测标签 + 任意名字的原图”（例如 VM 的 `result/pred.png` + `test.png`），用部署叠加脚本：

```bash
python utils/stage2_overlay.py --pred vis_yolo_test/stage2_pred.png --image data/第二块/20/2026-11-13-13-50-13_SaveImage.png --exe-json vis_yolo_test/stage2_exe_result.json --out-dir vis_yolo_test --name stage2_final
```

- 默认：`--pred vis_yolo_test/stage2_pred.png`、`--image` 为测试帧、`--out-dir vis_yolo_test`、`--name stage2_final`、`--width 1400`。
- 输出：`stage2_final_overlay.png`、`_preview.png`、`_compare.png`、`_metrics.json`。

## 6. YOLO 焊道实例可视化

```bash
python scripts/vis_yolo_bead.py --onnx checkpoints/yolo_bead_seg.onnx --out-dir vis_yolo_test --conf 0.29 --imgsz 1024 --device cpu
```

- 默认：`--onnx checkpoints/yolo_bead_seg.onnx`、`--image`/`--gt-json` 为测试帧、`--imgsz 1024`、`--conf 0.25`、`--iou 0.45`、`--device cpu`。
- 部署默认阈值为 0.29（10 条焊道），可视化也建议用 0.29。
- 训练/导出：`python scripts/train_yolo_bead.py --help`。

## 7. 论文 / 分析脚本（已移到 `paper_analysis/`）

```bash
python utils/paper_analysis/paper_gpoe_proof.py --out docs/assets/paper_gpoe_proof_r5.webp --json-out checkpoints/oqpf/paper_gpoe_proof_r5.json --heat-frame frame_0028
```

- 默认：`--data-root datasets/waam_official`、`--split val`、`--models baseline mid`、`--legacy-models baseline`。
- 其他：`paper_analysis/visualize_distribution.py`、`gpoe_diagnostics.py`、`badcase_report.py`、`eval_point_detail.py`、`branch_ablation.py`、`modality_ablation.py`，均支持 `--help`。
- 部署模式对比：`python utils/paper_analysis/compare_stage2_modes.py --a <per_instance.png> --b <union.png> --out-dir vis_yolo_test`。

## 8. 已废弃（仅在 `legacy/` 存档，不要用于 r5）

- `legacy/gpoe_mechanism_plot.py`：硬编码 `oqpf_labelme4_*` 旧 checkpoint，已被 `paper_analysis/paper_gpoe_proof.py` 取代。
- `legacy/paper_stats.py`：旧多 seed 统计，依赖旧的 `vis_labelme` 产物。
- `legacy/paper_image.py`：架构示意图，不是结果可视化。
- `legacy/aggregate_val_scorecard.py`：旧 metrics 布局的汇总。
- `legacy/visualize_instances.py`：临时实例模拟脚本。

## 9. 公共库（不是可视化入口）

- `model_utils.py`：checkpoint/build 辅助。
- `point_rgb_transpose.py`：VzNL 标定 / 点云反投影（`--help` 可单独使用）。

> `vis_yolo_test/`、`tmp/`、`utils/scratch/` 已在 `.gitignore`；其他 `vis_*` 输出也不要提交。论文图请只把最终 webp 放入 `docs/`。