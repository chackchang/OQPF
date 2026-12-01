# Windows 7 绿色免安装打包说明

目标环境：Windows 7 SP1 x64 + Python 3.8.10 + PyTorch 1.13.1。
PyInstaller 5.13.2 是最后一代稳定支持 Win7 的主版本。

## 1. 打包机准备

```bat
py -3.8 -m pip install torch==1.13.1+cpu torchvision==0.14.1+cpu ^
    -f https://download.pytorch.org/whl/cpu ^
    -i https://pypi.tuna.tsinghua.edu.cn/simple
py -3.8 -m pip install -r requirements_win7.txt ^
    -i https://pypi.tuna.tsinghua.edu.cn/simple
```

CUDA 11.6 版本把第一行换成：

```bat
py -3.8 -m pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 ^
    --index-url https://download.pytorch.org/whl/cu116
```

> 清华镜像正确地址是 `https://pypi.tuna.tsinghua.edu.cn/simple`；
> `https://tsinghua.edu.cn` 不是 PyPI 索引，会安装失败。

## 2. 打包

在 `deploy\` 目录双击或执行：

```bat
build_win7_exe.bat
```

产物：`dist\OQPF_Server\`（`--onedir`，绿色目录，非单文件）。

脚本会自动完成：

- PyInstaller 收集 `timm / safetensors / onnxruntime / cv2 / waitress / point_rgb_transpose`；
- 复制 `deploy_config.example.json` → `deploy_config.json`；
- 复制 `..\configs\classes.yaml` → `classes.yaml`；
- 创建 `checkpoints\`；
- 删除 PyInstaller 自动收集的旧版 VC++ 运行库（`VCRUNTIME140.dll`、`vcruntime140_1.dll`、`msvcp140.dll`、`msvcp140_1.dll`、`concrt140.dll`），避免在 Win7 上优先于系统运行库导致 `c10.dll [WinError 127]`；
- 生成 `启动推理接口服务.bat` 和英文名 `start_server.bat`。

## 3. 放入模型文件

把以下文件放进 `dist\OQPF_Server\checkpoints\`，并修改 `deploy_config.json`：

```text
checkpoints\
├── oqpf_labelme6_seed2026_r5\best.pt
├── dino_vitbase8_pretrain.pth
├── pointmae_pretrain.pth
└── yolo_bead_seg.onnx
```

关键配置：

```json
{
  "checkpoint": "checkpoints/oqpf_labelme6_seed2026_r5/best.pt",
  "classes": "classes.yaml",
  "rgb_ckpt": "checkpoints/dino_vitbase8_pretrain.pth",
  "point_ckpt": "checkpoints/pointmae_pretrain.pth",
  "yolo_onnx_path": "checkpoints/yolo_bead_seg.onnx",
  "roi_mode": "per_instance",
  "min_roi_tokens": 20,
  "calib": "calib.npz",
  "calib_map": "calib_map.npy"
}
```

若暂时没有 YOLO 权重，可设置 `"debug_roi_mask_path": "roi_mask.png"` 做联调；
现在也支持直接传 LabelMe `.json`（`debug_roi_mask_path` 或接口的 `roi_mask_path`）：
若 JSON 同时包含缺陷标签，只保留焊道多边形作为 ROI。原生样本目录中的
`rois.npz` / `roi.npz` 也可作为无 YOLO 时的 ROI 回退。

## 4. 接口测试

```bat
python test_api_client.py ^
  --rgb data\第三块，1\rgb.png ^
  --points data\第三块，1\points.pcd ^
  --out out\pred.png
```

或手写请求：

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"rgb_path\":\"C:/data/rgb.png\",\"points_path\":\"C:/data/points.pcd\",\"out_path\":\"C:/data/pred.png\"}"
```

## 5. 7-Zip 自解压包（SFX）

1. 安装 7-Zip，并下载 **7-Zip Extra**（提供 `7zSD.sfx` / `7zSD_All_x64.sfx`）。
2. 把 `dist\OQPF_Server\` 整个目录压缩为 `OQPF_Server.7z`（选 7z 格式）。
3. 新建 `config.txt`（UTF-8）：

   ```ini
   ;!@Install@!UTF-8!
   Title="OQPF Server"
   BeginPrompt="是否解压 OQPF Server 到当前目录？"
   RunProgram="OQPF_Server\\start_server.bat"
   ;!@InstallEnd@!
   ```

4. 在命令行拼成单文件：

   ```bat
   copy /b 7zSD.sfx + config.txt + OQPF_Server.7z OQPF_Server_Setup.exe
   ```

5. 在干净的 Win7 SP1 虚拟机上双击验证：解压后应自动启动 HTTP 服务。

> 若中文启动脚本在目标机显示异常，使用英文名 `start_server.bat` 作为入口。

## 6. Win7 目标机运行库检查

- **Windows 7 SP1 x64**，并安装 SHA-2 支持补丁（KB4474419 + KB4490628）。
- **VC++ 2019 (vs/16) Redistributable x64：必须提前安装**（VS2019 的
  `vc_redist.x64.exe`，或兼容的 2019 x64 运行库），提供 `vcruntime140.dll` /
  `msvcp140.dll`。打包脚本已删除 dist 内 PyInstaller 收集的旧版 VC++ DLL，
  运行时将使用系统安装的 2019 运行库；未安装会报 `c10.dll [WinError 127]`。
- **KB2533623：必须安装**；Python 3.8 的 `os.add_dll_directory` 依赖该补丁。
- **KB2999226（Universal C Runtime）：必须安装**，避免缺
  `api-ms-win-crt-*.dll`。
- 若使用 CUDA 版：安装与 `torch 1.13.1+cu116` 匹配的 NVIDIA 驱动（≥ 516.x）。

## 7. 已知注意点

- 首次启动加载 DINO / Point-MAE / YOLO 约需数秒，属正常预热。
- `per_instance` 模式下 YOLO 掩码的每个实例独立推理；实例过多会线性增加耗时。
- `roi_mode: "union"` 可合并为单次前向，适合节拍优先的场景。
- `--onedir` 目录不要只拷贝 exe，整个 `OQPF_Server` 文件夹一起分发。
