# AGENTS.md — 给接手这个项目的 agent

本文件是上手入口。读完它 + `data/README.md` 就能直接干活。

## 这个项目在做什么

用冻结的 `OpenMuQ/MuQ-large-msd-iter`（310M 音乐自监督 Conformer，24 kHz，12 层）提取音频特征，训练一个 `scikit-learn` 二分类器（默认 SVC/RBF），判断一首歌是否符合使用者的编曲/旋律/节奏偏好，并通过本地 FastAPI 服务给 30 秒试听爬虫实时打分。

数据集的 split（`train`/`eval`）和 label（`pos`/`neg`）完全由目录位置决定，不维护额外 txt/csv 清单。

## 重要环境约束

- **开发机（Mac）不跑特征提取、不下载模型权重**。实际提特征、训练和常驻打分在带 GPU 的机器（如 Windows + RTX 4060 8GB）上跑。本机改代码/跑测试时，绝对不要调用 `MuQ.from_pretrained(...)` 触发权重下载；测试用注入的 mock 模型验证完整管线。
- `transformers` 固定在 `>=4.48.0,<5.0.0`（`muq==0.1.0` 内部直接实例化 `Wav2Vec2ConformerEncoder`，不要升到 transformers 5.x）。
- 音频解码走内嵌 FFmpeg 的 `PyAV`（`av`），Windows/macOS 均不依赖系统 `ffmpeg` 或 `torchaudio` IO 后端。
- HuggingFace 直连如遇 SSL/超时，在 GPU 机器上先配代理（如 `$env:HTTPS_PROXY='http://127.0.0.1:7897'`），权重缓存后可离线使用。

## 快速上手（GPU 机器）

```powershell
uv sync
uv run python -m src.lint_data --skip-features
uv run python -m src.extract --batch-size 4 --num-workers 4
uv run python -m src.train --refit-full
.\serve.ps1
```

服务：`GET /health`、`POST /predict?threshold=0.50`（支持 multipart `file=` 或原始音频字节流，返回 `pass` / `score` / `margin` / `chunks` / `duration_sec`）。`clf.joblib` 更新后自动热加载；`clf.meta.json` 记录 `backbone` / `chunk_sec` / `max_chunks` / `layer_start` / `layer_end` / `pooling`，服务端启动时自动对齐，改了特征提取参数必须重提特征再重训。

## 核心设计要点

- **30 秒切片对齐**：爬虫抓的是 30 秒试听（1 chunk）；完整歌在 `slice_audio_chunks` 里会先去首尾静音，时长 ≥ 75s 时再裁掉首尾最多 15s 边缘，均匀采样最多 `max_chunks=5` 段 30 秒窗口。训练时每段 chunk 赋权 `1 / n_chunks(track)`，使完整歌和 30 秒片段在分类器里等权；验证与评测均按单曲汇总。
- **多层 + 均值/标准差池化**：默认对第 `6..12` 层 Conformer 输出做有效帧掩码的 `mean` + `std` 拼接（2048 维 L2 归一化），捕捉配器/和声（中层）与旋律/律动动态（高层 + std）。
- **FP16 安全策略**：`MuQFeatureExtractor` 保持模型权重在 FP32（仅约 1.24 GB）；CUDA 推理时 `MelSTFT`/log-mel 预处理强制 FP32（放进 autocast 会溢出成 NaN），卷积与 Conformer 走 `torch.amp.autocast("cuda", dtype=torch.float16)`，既保证精度又能吃满 TensorCore 且不爆 8GB 显存。
- **爬虫完全解耦**：`scripts/music_crawler.py` 只调 `/predict`，绝不读写 `data/`。支持 Deezer（关联艺人图谱 BFS + 分类榜 + 关键词/歌单）和 iTunes（多国区搜索），支持 `--seed-playlist` 同时做种子艺人和去重排除。

## 硬规则

1. **不用符号链接 / Junction**，数据实体落在 `data/` 下，`src.lint_data` 会拦截。
2. **冻结评测池 `data/eval/` 不许增删或移动**，只测不训。
3. **代码与文档品味**：单一真相来源（不造只写不读的衍生文件）、不留历史兼容包袱、废弃功能当场删干净、文档说人话、代码保持克制。

## 测试与检查

```bash
uv run pytest
uv run ruff check src scripts tests
uv run ruff format --check src scripts tests
```
