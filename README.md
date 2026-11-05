# photolab

本地、确定性的 Lightroom / Camera Raw / iPhone 风格照片调色引擎。Python SDK + CLI + 本地滑块界面，不依赖云端，原图不会被修改。

当前项目已完成对 `inputs/DSC00095.JPG`（Sony A7C II，7008×4672，ISO 1250）的调色，并导出自然、电影感、清爽三套成片。

## 特性

- 线性 sRGB float32 管线，白平衡、曝光在物理正确的空间计算
- 完整的常用滑块：白平衡、曝光/亮度/对比度/高光/阴影/白色/黑色、纹理/清晰度/去雾、鲜艳度/饱和度、8 色 HSL、三向颜色分级、参数曲线/点曲线、锐化/降噪、暗角/颗粒、裁剪/旋转
- iPhone 兼容语义：Warmth ≈ 色温，Black Point ≈ 黑色色阶，Definition ≈ 清晰度/纹理，Sharpness ≈ 锐化数量，Noise Reduction ≈ 明度降噪，Brilliance ≈ 中间调对比 + 自然饱和度
- 保留 EXIF 与 sRGB ICC；8-bit 输出前做抖动，减少曲线/去雾造成的色阶断层
- 本地 FastAPI + Svelte 5 滑块界面，实时 1600px 预览，全分辨率导出
- JSON 预设 + Pydantic Schema，可用于脚本、批处理或外部 UI

## 快速开始

```bash
cd /Users/timmy/Works/26.10-photolab
make install          # uv sync + bun install + 构建前端
make ui               # 打开 http://127.0.0.1:8000
```

只跑 Python 部分：

```bash
uv sync
uv run photolab info inputs/DSC00095.JPG
uv run photolab preview inputs/DSC00095.JPG -p presets/dsc00095-natural.json -o previews/natural.jpg
uv run photolab apply inputs/DSC00095.JPG -p presets/dsc00095-natural.json -o outputs/DSC00095_natural_full.jpg
```

`apply` 默认输出 sRGB JPEG（质量 95），可用 `--max-size 2048`、`--output-sharpen 20` 生成网页尺寸。

## Python SDK

```python
from photolab import Edit, load_image, render, save_image

loaded = load_image("inputs/DSC00095.JPG")
edit = Edit.model_validate({
    "white_balance": {"temperature": 3, "tint": 5},
    "basic": {"exposure": 0.12, "contrast": 6, "highlights": -18, "shadows": 16},
    "presence": {"dehaze": 15, "clarity": 8, "texture": 4, "vibrance": 12},
    "detail": {"sharpen_amount": 40, "sharpen_masking": 45, "nr_luminance": 8, "nr_chroma": 6},
    "effects": {"vignette_amount": -8, "vignette_highlights": 25},
})
rendered = render(loaded.rgb, edit)
save_image(
    rendered,
    "outputs/custom.jpg",
    quality=95,
    exif=loaded.exif,
    icc_profile=loaded.icc_profile,
)
```

`Edit` 是 frozen Pydantic 模型，支持嵌套默认值、范围校验和 `model_json_schema()`。点曲线通过 `tone_curve.points` 使用，例如：

```json
{"tone_curve": {"points": [[0, 0], [0.25, 0.2], [0.75, 0.82], [1, 1]]}}
```

## 本地滑块界面

生产模式（FastAPI 直接托管构建后的前端）：

```bash
uv run photolab ui inputs/DSC00095.JPG --port 8000
```

开发模式（前端热更新）：

```bash
uv run photolab ui inputs/DSC00095.JPG --port 8000
bun run --cwd web dev      # 打开 http://127.0.0.1:5173
```

界面包含：预设切换、按住看原图、亮度直方图、全部滑块、裁剪预设、预设导入/导出、全分辨率导出。颜色混合器和颜色分级在折叠面板中；点曲线目前通过 JSON/CLI 设置。

## 当前照片的成片

| 文件 | 说明 |
|---|---|
| [outputs/DSC00095_natural_full.jpg](outputs/DSC00095_natural_full.jpg) | 自然纪实，全画幅 3:2，保留阴天空气感 |
| [outputs/DSC00095_cinematic_full.jpg](outputs/DSC00095_cinematic_full.jpg) | 电影感 · 宽银幕，2.39:1，冷灰蓝远景 + 暖砖墙 + 哑光胶片曲线 |
| [outputs/DSC00095_clean_full.jpg](outputs/DSC00095_clean_full.jpg) | 清爽建筑，更中性、更高清晰度，全画幅 |
| [outputs/DSC00095_natural_2048.jpg](outputs/DSC00095_natural_2048.jpg) | 2048px 网页版 |
| [outputs/DSC00095_cinematic_2048.jpg](outputs/DSC00095_cinematic_2048.jpg) | 2048px 网页版 |
| [outputs/DSC00095_clean_2048.jpg](outputs/DSC00095_clean_2048.jpg) | 2048px 网页版 |
| [outputs/DSC00095_natural_before_after.jpg](outputs/DSC00095_natural_before_after.jpg) | 自然版前后对比 |
| [outputs/DSC00095_cinematic_before_after.jpg](outputs/DSC00095_cinematic_before_after.jpg) | 电影版前后对比 |
| [previews/three_looks.jpg](previews/three_looks.jpg) | 自然 / 电影感 / 清爽三联预览 |
| [previews/cinematic_three_options.jpg](previews/cinematic_three_options.jpg) | 三个电影感取景对比：宽银幕 / 柔和 / 16:9 |
| [outputs/DSC00095_info.json](outputs/DSC00095_info.json) | 原图尺寸、直方图、白平衡、饱和度统计 |

预设：

- `presets/dsc00095-natural.json`
- `presets/dsc00095-cinematic.json`（宽银幕主版本）
- `presets/dsc00095-cinematic-soft.json`（更克制的宽银幕）
- `presets/dsc00095-cinematic-16x9.json`（保留更多前景的 16:9）
- `presets/dsc00095-clean.json`

## 电影感思路

主电影版不是简单加暖色，而是重新分配前中后景：

- 远景雾霾压成冷灰蓝，砖墙保留暖橙，形成冷暖层次
- 点曲线抬高黑位、压低白位，形成哑光胶片感
- HSL 降低黄/绿饱和度、把绿色往青色推，避免“暖黄色滤镜”
- 2.39:1 宽银幕裁切，聚焦 27/26 楼与树线，去掉前景屋顶和大部分草坪
- 轻颗粒 + 暗角，保留数字细节但增加胶片质感

## 管线顺序

```text
裁剪/旋转 → 白平衡 → 曝光/亮度/基础明暗 → 去雾 → HSL/鲜艳度/饱和度/颜色分级
→ 清晰度/纹理 → 降噪 → 锐化 → 暗角/颗粒 → sRGB 输出 + 抖动
```

- 输入通过 Pillow 读取，嵌入 ICC 会转换到 sRGB；内部使用线性 sRGB float32
- 明暗调整在 L* 上进行，再按亮度比例回贴 RGB，尽量保持色相
- HSL 按饱和度加权，不会给中性灰/混凝土染上颜色
- 去雾使用暗通道先验 + guided filter；清晰度/纹理/锐化在亮度通道完成
- 输出 JPEG 质量默认 95，保留 EXIF/ICC，8-bit 量化前抖动

## 性能

在 12 核 Apple Silicon / 24GB 内存上：

- 7008×4672 全分辨率渲染：自然约 13s，电影感（2.39:1 裁切后）约 7s，清爽约 11s
- 1600px 预览渲染：约 0.5s（界面首次加载还需要约 1–2s 读取和分析原图）
- 单张全分辨率 float32 RGB 缓冲约 393MB；管线复用缓冲，峰值约 2GB

## 测试与开发

```bash
uv run pytest -q              # 15 个核心测试
uv run ruff check src tests
uv run ruff format --check src tests
```

测试覆盖：sRGB/L* 往返、白平衡方向、恒等渲染、曝光线性、HSL 中性保护、色相带隔离、裁剪、极端参数有限性、JPEG 往返、预设往返。

## 目录

```text
26.10-photolab/
├── inputs/                 # 输入副本（原图在 Downloads 未改动）
├── outputs/                # 成片、网页版、前后对比、统计
├── previews/               # 预览、100% 裁切检查
├── presets/                # 三套 JSON 预设
├── src/photolab/           # SDK、CLI、FastAPI
│   ├── edit.py             # Pydantic 参数模型
│   ├── color.py            # sRGB/L*/白平衡
│   ├── io.py               # 读取/保存/代理/统计
│   ├── pipeline.py         # 固定顺序渲染
│   ├── ops/                # 明暗、颜色、细节、效果、几何
│   ├── cli.py
│   └── server.py
├── web/                    # Svelte 5 + Vite + Tailwind 前端
├── tests/
├── Makefile
└── pyproject.toml
```

## 范围与限制

当前按约定只实现核心调色引擎，不包含 Phase 5/6 的 XMP 互操作、MCP/Agent 接口、AI 蒙版或生成式编辑。

- 输入是 8-bit JPEG，白平衡只能做相对偏移；高光恢复能力有限
- 不做镜头配置文件校正、色差校正、AI 主体/天空蒙版
- 点曲线没有可视化编辑器，通过 JSON/CLI 设置
- 裁剪使用归一化数值或界面预设，不做拖拽裁剪框
- 输入/输出以 JPEG/PNG 为主；RAW 需要后续接入 rawpy
