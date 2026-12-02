# OQ-PF 缺陷分割 HTTP API 接口文档

## 一、基础约定

* **默认服务地址**：`http://127.0.0.1:8000`
* **数据格式**：`Content-Type: application/json`（UTF-8 编码）
* **路径规范**：接口采用**服务端本地路径传参**模式，所有传入的文件路径必须是**推理服务所在机器视角下可访问的绝对路径**（建议使用正斜杠 `/` 避免 JSON 转义问题）。
* **超时建议**：纯 CPU 环境下单帧大图推理耗时约 100~130 秒，调用方 HTTP 客户端读取超时建议设置为 **`600` 秒**。
* **状态判断**：无论推理成功或内部业务异常，HTTP 状态码通常均返回 `200`；调用方必须通过响应体中的 **`code == 0`** 判断业务是否成功。

---

## 二、接口列表

| 接口名称 | 请求方法 | 路径 | 说明 |
| :--- | :--- | :--- | :--- |
| 服务健康检查 | `GET` | `/health` | 查询服务是否启动就绪及当前计算设备 |
| 缺陷分割推理 | `POST` | `/predict` | 传入原始图像与点云路径，执行缺陷检测并保存掩码图 |

---

## 三、接口详情

### 1. 服务健康检查

* **请求方式**：`GET /health`
* **请求参数**：无
* **响应示例（成功）**：
  ```json
  {
    "status": "ready",
    "device": "cpu",
    "checkpoint": "D:\\OQPF_Server\\checkpoints\\oqpf_labelme6_seed2026_r5\\best.pt"
  }
  ```

---

### 2. 缺陷分割推理

* **请求方式**：`POST /predict`
* **请求模式（二选一）**：

#### 模式 A：直接传入原始图像与点云路径（产线标准模式）

| 参数名 | 类型 | 必填 | 说明 |
| :--- | :--- | :--- | :--- |
| `rgb_path` | `string` | **是** | 原始 RGB 图像路径（固定分辨率 `3120×4096`） |
| `points_path` | `string` | **是** | 原始 3D 点云文件路径（支持 `.pcd`、`.ply`、`.txt`、`.xyz`、`.npy`） |
| `out_path` | `string` | 否 | 预测结果掩码图保存路径（如 `C:/out/pred.png`，需包含文件名；省略时默认保存在输入图像同级目录，父目录不存在会自动创建） |
| `calib_path` | `string` | 否 | 相机标定文件（`calib.npz`）路径，传入时覆盖服务端默认配置 |
| `calib_map_path` | `string` | 否 | 3D-2D 投影查找表（`calib_map.npy`）路径，传入时覆盖服务端默认配置 |
| `roi_mask_path` | `string` | 否 | 外部指定焊道区域掩码（`.png` 或 LabelMe `.json`），省略时由内置模型自动检测焊道 |

* **请求体示例**：
  ```json
  {
    "rgb_path": "C:/Users/666/Desktop/test_data/test.png",
    "points_path": "C:/Users/666/Desktop/test_data/test.pcd",
    "out_path": "C:/Users/666/Desktop/test_data/result/pred.png"
  }
  ```

#### 模式 B：传入预处理样本目录路径

| 参数名 | 类型 | 必填 | 说明 |
| :--- | :--- | :--- | :--- |
| `sample_dir` | `string` | **是** | 样本文件夹路径（目录内需包含 `rgb.png` 以及 `points.npz` 或 `*.pcd` 点云文件；若目录内自带 `roi_mask.png`/`rois.npz` 则优先使用，否则自动检测焊道） |
| `out_path` | `string` | 否 | 预测结果掩码图保存路径（省略时默认保存为 `sample_dir/pred.png`） |
| `roi_mask_path` | `string` | 否 | 可选覆盖焊道掩码路径 |

* **请求体示例**：
  ```json
  {
    "sample_dir": "C:/Users/666/Desktop/test_data/sample",
    "out_path": "C:/Users/666/Desktop/test_data/result/pred.png"
  }
  ```

---

### 3. 响应参数说明（`POST /predict`）

| 字段名 | 类型 | 说明 |
| :--- | :--- | :--- |
| `code` | `int` | 状态码：`0` 表示推理成功，非 `0`（如 `1`）表示失败 |
| `msg` | `string` | 状态描述（成功为 `"ok"`，失败时返回具体异常原因） |
| `out_path` | `string` | 生成的结果掩码文件绝对路径（仅 `code == 0` 时返回） |
| `rois_count` | `int` | 检出并参与推理的有效焊道实例数量 |
| `class_pixel_counts` | `object` | 全图各类别像素数量统计（键名为类别名称，值为像素个数） |
| `cost_ms` | `float` | 服务端本次推理总耗时（单位：毫秒） |

* **成功响应示例**：
  ```json
  {
    "code": 0,
    "msg": "ok",
    "out_path": "C:\\Users\\666\\Desktop\\test_data\\result\\pred.png",
    "rois_count": 10,
    "class_pixel_counts": {
      "背景": 12181751,
      "焊道": 528168,
      "凹陷": 61760,
      "飞溅": 0,
      "未熔合": 7841
    },
    "cost_ms": 117296.88
  }
  ```

* **失败响应示例**：
  ```json
  {
    "code": 1,
    "msg": "image size 1920x1080 differs from configured 3120x4096"
  }
  ```

---

## 四、输出结果图像解析（`pred.png`）

`out_path` 生成的文件为 **8 位单通道类别索引灰度图（`mode="L"`）**，每个像素的灰度整数值直接对应分割类别 ID（在常规看图软件中因灰度值较小呈黑色属正常现象）：

| 像素值（灰度 ID） | 对应类别 | 建议渲染颜色（RGB） | 说明 |
| :---: | :--- | :--- | :--- |
| `0` | 背景 | `(0, 0, 0)` 纯黑 | 非焊道区域 |
| `1` | 焊道 | `(0, 230, 64)` 亮绿 | 正常焊道本体 |
| `2` | 凹陷 | `(255, 30, 30)` 亮红 | 焊道凹陷缺陷 |
| `3` | 飞溅 | `(255, 220, 0)` 明黄 | 焊道飞溅缺陷 |
| `4` | 未熔合 | `(255, 0, 220)` 洋红 | 焊道未熔合缺陷 |

---

## 五、客户端调用与结果可视化代码（C# / C++）

### 1. C# 极简实现（零第三方依赖，支持 .NET 4.5+ / .NET 6+）

> **编译提示**：在 Visual Studio 项目属性 → **生成（Build）** 中勾选 **“允许不安全代码（Allow unsafe code）”**，4K 原图渲染仅需约 10ms。

```csharp
using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.Net.Http;
using System.Text;
using System.Threading.Tasks;

public static class OqpfHelper
{
    // 调色板 (R, G, B): 0=背景, 1=焊道(亮绿), 2=凹陷(亮红), 3=飞溅(明黄), 4=未熔合(洋红)
    private static readonly byte[,] Palette = new byte[,]
    {
        { 0,   0,   0   }, // 0: 背景
        { 0,   230, 64  }, // 1: 焊道
        { 255, 30,  30  }, // 2: 凹陷
        { 255, 220, 0   }, // 3: 飞溅
        { 255, 0,   220 }  // 4: 未熔合
    };

    /// <summary>
    /// 调用 POST /predict 接口获取 JSON 响应
    /// </summary>
    public static async Task<string> CallPredictAsync(string baseUrl, string rgbPath, string pointsPath, string outMaskPath)
    {
        using (var client = new HttpClient { Timeout = TimeSpan.FromSeconds(600) })
        {
            string json = $@"{{
                ""rgb_path"": ""{rgbPath.Replace("\\", "/")}"",
                ""points_path"": ""{pointsPath.Replace("\\", "/")}"",
                ""out_path"": ""{outMaskPath.Replace("\\", "/")}""
            }}";
            var resp = await client.PostAsync(baseUrl.TrimEnd('/') + "/predict",
                new StringContent(json, Encoding.UTF8, "application/json"));
            return await resp.Content.ReadAsStringAsync();
        }
    }

    /// <summary>
    /// 函数一：读取单通道 pred.png，生成纯彩色 Label 图（黑底彩色掩码）
    /// </summary>
    public static unsafe void RenderLabelMask(string maskPath, string outLabelPath)
    {
        using (Bitmap maskBmp = new Bitmap(maskPath))
        {
            int w = maskBmp.Width, h = maskBmp.Height;
            using (Bitmap labelBmp = new Bitmap(w, h, PixelFormat.Format24bppRgb))
            {
                BitmapData mData = maskBmp.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.ReadOnly, PixelFormat.Format8bppIndexed);
                BitmapData lData = labelBmp.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.WriteOnly, PixelFormat.Format24bppRgb);
                try
                {
                    byte* pMaskBase = (byte*)mData.Scan0;
                    byte* pLabBase = (byte*)lData.Scan0;
                    int maxIdx = Palette.GetLength(0) - 1;

                    for (int y = 0; y < h; y++)
                    {
                        byte* pMask = pMaskBase + y * mData.Stride;
                        byte* pLab = pLabBase + y * lData.Stride;
                        for (int x = 0; x < w; x++)
                        {
                            int idx = pMask[x] > maxIdx ? maxIdx : pMask[x];
                            int off = x * 3; // 24bpp 内存排列: B, G, R
                            pLab[off]     = Palette[idx, 2]; // B
                            pLab[off + 1] = Palette[idx, 1]; // G
                            pLab[off + 2] = Palette[idx, 0]; // R
                        }
                    }
                }
                finally
                {
                    maskBmp.UnlockBits(mData);
                    labelBmp.UnlockBits(lData);
                }
                labelBmp.Save(outLabelPath, ImageFormat.Png);
            }
        }
    }

    /// <summary>
    /// 函数二：读取 pred.png 并按透明度叠加到原始 RGB PNG 上
    /// </summary>
    public static unsafe void RenderOverlayImage(string rgbPath, string maskPath, string outOverlayPath, float alpha = 0.45f)
    {
        using (Bitmap srcRgb = new Bitmap(rgbPath))
        using (Bitmap maskBmp = new Bitmap(maskPath))
        {
            int w = srcRgb.Width, h = srcRgb.Height;
            using (Bitmap visBmp = srcRgb.Clone(new Rectangle(0, 0, w, h), PixelFormat.Format24bppRgb))
            {
                BitmapData vData = visBmp.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.ReadWrite, PixelFormat.Format24bppRgb);
                BitmapData mData = maskBmp.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.ReadOnly, PixelFormat.Format8bppIndexed);
                try
                {
                    byte* pVisBase = (byte*)vData.Scan0;
                    byte* pMaskBase = (byte*)mData.Scan0;
                    int maxIdx = Palette.GetLength(0) - 1;
                    float invAlpha = 1.0f - alpha;

                    for (int y = 0; y < h; y++)
                    {
                        byte* pVis = pVisBase + y * vData.Stride;
                        byte* pMask = pMaskBase + y * mData.Stride;
                        for (int x = 0; x < w; x++)
                        {
                            byte cid = pMask[x];
                            if (cid > 0) // 跳过背景 0，保留原图
                            {
                                int idx = cid > maxIdx ? maxIdx : cid;
                                int off = x * 3;
                                pVis[off]     = (byte)(pVis[off]     * invAlpha + Palette[idx, 2] * alpha); // B
                                pVis[off + 1] = (byte)(pVis[off + 1] * invAlpha + Palette[idx, 1] * alpha); // G
                                pVis[off + 2] = (byte)(pVis[off + 2] * invAlpha + Palette[idx, 0] * alpha); // R
                            }
                        }
                    }
                }
                finally
                {
                    visBmp.UnlockBits(vData);
                    maskBmp.UnlockBits(mData);
                }
                visBmp.Save(outOverlayPath, ImageFormat.Png);
            }
        }
    }
}
```

---

### 2. C++ 极简实现（基于 OpenCV）

> **说明**：读取 `pred.png` 只需一行 `cv::imread(maskPath, cv::IMREAD_GRAYSCALE)`，下面给出独立的**纯 Label 渲染函数**与**原图叠加函数**。

```cpp
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <string>

// OpenCV BGR 调色板: 0=背景, 1=焊道(亮绿), 2=凹陷(亮红), 3=飞溅(明黄), 4=未熔合(洋红)
static const cv::Vec3b kPalette[] = {
    cv::Vec3b(0,   0,   0),   // 0: 背景
    cv::Vec3b(64,  230, 0),   // 1: 焊道 (B, G, R)
    cv::Vec3b(30,  30,  255), // 2: 凹陷
    cv::Vec3b(0,   220, 255), // 3: 飞溅
    cv::Vec3b(220, 0,   255)  // 4: 未熔合
};
static const int kMaxClassIdx = 4;

// 函数一：读取单通道 pred.png，输出纯彩色 Label 图
bool RenderLabelMask(const std::string& maskPath, const std::string& outLabelPath) {
    cv::Mat mask = cv::imread(maskPath, cv::IMREAD_GRAYSCALE);
    if (mask.empty()) return false;

    cv::Mat labelColor(mask.size(), CV_8UC3);
    for (int y = 0; y < mask.rows; ++y) {
        const uchar* pMask = mask.ptr<uchar>(y);
        cv::Vec3b* pOut = labelColor.ptr<cv::Vec3b>(y);
        for (int x = 0; x < mask.cols; ++x) {
            int idx = std::min((int)pMask[x], kMaxClassIdx);
            pOut[x] = kPalette[idx];
        }
    }
    return cv::imwrite(outLabelPath, labelColor);
}

// 函数二：读取 pred.png 并按透明度叠加到原始 RGB PNG 上
bool RenderOverlayImage(const std::string& rgbPath,
                        const std::string& maskPath,
                        const std::string& outOverlayPath,
                        float alpha = 0.45f) {
    cv::Mat rgb = cv::imread(rgbPath, cv::IMREAD_COLOR);
    cv::Mat mask = cv::imread(maskPath, cv::IMREAD_GRAYSCALE);
    if (rgb.empty() || mask.empty() || rgb.size() != mask.size()) return false;

    cv::Mat overlay = rgb.clone();
    const float invAlpha = 1.0f - alpha;

    for (int y = 0; y < mask.rows; ++y) {
        const uchar* pMask = mask.ptr<uchar>(y);
        cv::Vec3b* pOut = overlay.ptr<cv::Vec3b>(y);
        for (int x = 0; x < mask.cols; ++x) {
            uchar cid = pMask[x];
            if (cid > 0) { // 跳过背景 0，保留原图
                int idx = std::min((int)cid, kMaxClassIdx);
                const cv::Vec3b& c = kPalette[idx];
                pOut[x][0] = cv::saturate_cast<uchar>(pOut[x][0] * invAlpha + c[0] * alpha);
                pOut[x][1] = cv::saturate_cast<uchar>(pOut[x][1] * invAlpha + c[1] * alpha);
                pOut[x][2] = cv::saturate_cast<uchar>(pOut[x][2] * invAlpha + c[2] * alpha);
            }
        }
    }
    return cv::imwrite(outOverlayPath, overlay);
}
```
