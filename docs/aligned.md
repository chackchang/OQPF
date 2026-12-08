# 1. 在线跑测试
python utils/point_rgb_transpose.py --test \
  --sdk-dir "oqpf/VZ_SDK/Release" \
  --pcd "...remaining.txt" \
  --image "...SaveImage.png" \
  --out-dir alignment_test --n-samples 50

# 2. 看 alignment_test.json / 终端 verdict
#    如果 matrix success=True，用 calib.npz 离线生成训练样本：

python utils/tools/build_aligned_sample.py \
  --points "...remaining.txt" --labels "...remaining.txt" --label-column 6 \
  --rgb "...SaveImage.png" --labelme "...SaveImage.json" \
  --calib alignment_test/calib.npz \
  --calib-map alignment_test/calib_map.npy \
  --patch-size 8 --roi-dilate 2 \
  --out-dir datasets/waam_official/train/frame_0001

# 输出原生分辨率 rgb.png / img_label.png / pt_label.png / label.png，
# 以及 points.npz、roi.npz、meta.json；不再生成 224 的 xyz.npy。
# 类别（名称/id/颜色、点云 Classification 映射、labelme 名称映射）统一在
# configs/classes.yaml 里改，脚本不再有 --bead-src/--defect-name 等参数。
