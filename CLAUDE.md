# CLAUDE.md

## 开发规范

- 临时排查、一次性验证或实验性画图脚本，**禁止直接在 `utils/` 根目录新建脚本**；必须放在 `tmp/`（已加入 `.gitignore`）或 `utils/scratch/` 中。验证确认有长期复用价值后，再合并进现有脚本或移入 `utils/`。
- 日常可视化入口保留在 `utils/` 根目录；论文/分析脚本放 `utils/paper_analysis/`；废弃脚本放 `utils/legacy/`。
- 大文件（`vis_yolo_test/`、`runs/`、`datasets/`、`deploy/dist/`、`checkpoints/`）已在 `.gitignore`；其他 `vis_*` 输出也不要提交。论文图只提交最终 webp 到 `docs/`。