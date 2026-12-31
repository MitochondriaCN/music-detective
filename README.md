# music-detective

**警告：这个项目是vibe coding，代码我没怎么看。**

一个按个人听歌偏好自动找歌的本地工具。底层用冻结的 `OpenMuQ/MuQ-large-msd-iter`（310M 音乐自监督 Conformer，纯音频表征，偏编曲、和声、旋律与节奏、不依赖歌词或语种），上面接一个 `scikit-learn` 二分类器，用来判断一首歌合不合自己胃口。项目配了本地打分服务、30 秒试听爬虫（Deezer + iTunes 公开接口，免登录免验证码）、网页试听审查与入库工具，以及数据集浏览工具。

代码用 `uv` 管理 Python 依赖，Windows / Linux 会自动拉取 CUDA 12.4 版 PyTorch（针对 8GB 显存做过适配），macOS 也可直接运行除重度提特征外的所有工具。

## 为什么选 MuQ + 30 秒切片

- **纯音乐自监督（Mel-RVQ）**：`MuQ-large-msd-iter` 不走文本/歌词对齐，对人声语种不敏感，更擅长捕捉编曲配器、和声走向、旋律线条与律动质感，适合跨华语、日摇、欧美前卫/经典摇滚、游戏/动画配乐、古典跨界、电音的混合歌单。
- **多层 + 均值/标准差池化**：默认取第 `6..12` 层 Conformer 的时间均值与标准差拼接（2048 维，L2 归一化），兼顾配器/和声（中层）与旋律/律动起伏（高层 + 标准差）。
- **统一 30 秒窗口**：爬虫抓到的试听音频是 30 秒；如果你在训练集里放完整歌，提特征时会自动去掉首尾静音与边缘、均匀切出最多 5 段 30 秒窗口（训练时按歌归一化权重，避免长歌压过 30 秒片段，也避免 8GB 显存 OOM）。

## 环境准备

```powershell
# 1. 安装依赖（Windows/Linux 自动拉取 CUDA 12.4 版 PyTorch）
uv sync

# 2. 在跑提特征的机器上确认 GPU 可用
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

音频解码使用内嵌 FFmpeg 库的 `PyAV`（`av`），**不需要单独安装系统 ffmpeg**。

## 核心流程

### 1. 准备数据

把音频文件放到对应目录即可，**目录位置直接决定是训练还是评测、是喜欢（`pos`）还是不喜欢（`neg`）**：

- 训练集：`data/train/pos/`、`data/train/neg/`
- 固定评测池：`data/eval/pos/`、`data/eval/neg/`（只测不训，建议正负各放 20 首以上，建好后不要动）

支持 `.mp3` / `.m4a` / `.aac` / `.flac` / `.wav` / `.ogg` / `.opus` / `.wma`，可以直接平铺音频文件，也可以按艺人/曲目建一层子目录（如 `data/train/pos/ZUTOMAYO/*.mp3`）。具体约定见 `data/README.md`。

如果你的歌单在 Apple Music（导出为 TSV 文本，如 `音乐.txt`）里没有本地无加密音频，可以在 GPU 机器上直接拉取 30 秒试听来做起步正样本（默认平铺为 `<艺人> - <歌名>.mp3/.m4a`，支持断点续传）：

```bash
# 先 dry-run 看看匹配情况
uv run python scripts/import_playlist.py /path/to/音乐.txt --dry-run --limit 20

# 拉取 30 秒试听平铺到 data/train/pos/（已存在的会自动跳过）
uv run python scripts/import_playlist.py /path/to/音乐.txt --out data/train/pos --workers 6
```

### 2. 数据体检与提取特征

```bash
# 1. 结构与重复体检
uv run python -m src.lint_data --skip-features

# 2. 提取特征（在 GPU 机器上跑，首次会自动下载 OpenMuQ/MuQ-large-msd-iter）
uv run python -m src.extract --batch-size 4 --num-workers 4
```

提完会生成 `artifacts/features.npz`，并记录所用的模型、切片长度、层范围和池化方式。

### 3. 训练与评测

```bash
# 训练模型（默认 SVC/RBF，想换逻辑回归可加 --classifier logreg）
uv run python -m src.train --refit-full
```

训练按分组（子目录或单曲）切分验证集，同一首歌的多个 30 秒切片绝不会同时出现在训练和验证集里；指标按**单曲级别**汇总。模型保存在 `artifacts/clf.joblib`（及 `artifacts/clf.meta.json`），如果推理服务正开着，它会自动热加载，不用重启。

固定评测池打分与阈值扫描：

```bash
uv run python -m src.eval                    # 固定评测池打分（--save-baseline 可存基线）
uv run python -m src.eval --sweep            # 不同阈值下的精度/召回对照表
uv run python -m src.lint_data               # 含近重复检查的完整体检
```

### 4. 启动本地打分服务

Windows（PowerShell）：

```powershell
.\serve.ps1                    # 前台启动，Ctrl+C 停止（也可双击 serve.bat）
.\serve.ps1 -Action status     # 查看状态
.\serve.ps1 -Action stop       # 停止
.\serve.ps1 -Action restart    # 重启
```

macOS / Linux：

```bash
./serve.sh start               # 或 status / stop / restart
```

默认监听 `127.0.0.1:8000`，并发 2，默认阈值 `0.50`。`uvicorn` 保持 `--workers 1` 避免多进程重复占显存。

## 日常找歌闭环

### 1. 自动 30 秒试听爬虫

`scripts/music_crawler.py` 只调用本地 `/predict` 打分，**默认完全不碰 `data/` 或训练产物**（除非你主动用 `--seed-dir` 指定本地歌库目录只读提取种子）。所有状态和抓到的高分试听都放在 `artifacts/crawler/` 下。先确保本地打分服务已经启动：

```bash
# 推荐：直接拿本地音频目录（如 data/train/pos 或 artifacts/crawler/liked）抽种子艺人、自动去重，
# 按模型打分自动走关联艺人图谱 + 艺人电台 + 高分艺人专辑深挖（零关键词、不依赖 Apple Music 导出）
uv run python scripts/music_crawler.py --seed-dir data/train/pos --threshold 0.85

# 可以叠加多个目录（例如训练集正样本 + 审查收藏）；重训模型后可加 --reset-queue 清空旧队列重新探索
uv run python scripts/music_crawler.py --seed-dir data/train/pos --seed-dir artifacts/crawler/liked --threshold 0.85 --reset-queue

# 按指定艺人向外扩圈
uv run python scripts/music_crawler.py --artists "ZUTOMAYO,Genesis,Toto,Avicii" --threshold 0.70

# 扫 Deezer 分类榜、分类电台与分类艺人（如 152=摇滚, 85=另类, 132=流行, 173=影视/游戏, 113=舞曲），
# 撞见高分曲会自动把该艺人塞回图谱继续深挖
uv run python scripts/music_crawler.py --genres 152,85,173,113 --threshold 0.85

# 也支持从文本歌单或 Apple Music 导出文件做种子，或用 --keywords 搜歌/歌单
uv run python scripts/music_crawler.py --seed-playlist /path/to/音乐.txt --threshold 0.70

# 冒烟测试：只评估 10 首
uv run python scripts/music_crawler.py --artists "Genesis" --limit-tracks 10
```

每遇到新歌，爬虫直接把 30 秒试听下到内存送 `/predict` 打分，达到阈值才把 `preview.mp3/.m4a`、`cover.jpg` 和 `meta.json` 存进 `artifacts/crawler/pending/<track_id>/`，低分直接丢掉。达到 `--max-pending-tracks`（默认 200 首）或 `--max-pending-gb`（默认 2 GiB）会自动停，审查清理后重跑会按 `state.json` 和 `seen.txt` 继续，不重复评估。

### 2. 网页试听审查与入库

攒够一批候选后，开网页听着挑：

```bash
uv run python -m scripts.review --open
# 默认监听 0.0.0.0:8765，局域网里手机也能直接连；只想本机访问加 --host 127.0.0.1
```

页面按 `margin` 从高到低排序，支持自动连播和全键盘操作：
`Space` 播放/暂停、`J`/`L` 快退/快进 5 秒、`←`/`→` 切歌、`K` 喜欢/保留、`F` 相去甚远、`D` 丢弃、`S` 跳过、`C` 清除。

标完后点「完成并写入训练集」：

- **喜欢/保留（keep）**：直接平铺移入 `data/train/pos/<艺人> - <歌名>.mp3/.m4a`，并额外复制一份音频到 `artifacts/crawler/liked/` 方便个人收藏。
- **相去甚远（far）**：直接平铺移入 `data/train/neg/<艺人> - <歌名>.mp3/.m4a` 当负样本。
- **丢弃（drop）**：直接删除 pending 目录。
- **跳过 / 未审查**：留在 pending 里不动。

### 3. 浏览与编辑数据集

```bash
uv run python -m scripts.browse --open
# 默认监听 127.0.0.1:8766
```

可以在网页里按 `train`/`eval` 和 `pos`/`neg` 试听曲目，并对 `train` 集做 `pos`/`neg` 互移或删除；`eval` 固定评测池强制只读。

## 接口调用示例

- **健康检查**：`GET http://127.0.0.1:8000/health`
- **表单上传**：

```bash
curl -X POST "http://127.0.0.1:8000/predict?threshold=0.50" -F "file=@preview.mp3"
```

- **直接发音频字节流**（爬虫默认走这条）：

```bash
curl -X POST "http://127.0.0.1:8000/predict?threshold=0.50" -H "Content-Type: audio/mpeg" --data-binary "@preview.mp3"
```

返回格式：

```json
{"pass": true, "score": 0.874210, "margin": 1.152340, "chunks": 1, "duration_sec": 30.0}
```

- `score`：校准后的正类概率，配合 `threshold` 判断过不过线。
- `margin`：未校准的决策边界距离，**候选排序用 `margin`**（高分段概率挤在一起，区分度不如 `margin`）。

## 目录结构

```text
.
├── pyproject.toml              # 依赖与 PyTorch CUDA 12.4 源配置
├── serve.ps1 / serve.bat / serve.sh   # 一键启停本地打分服务
├── data/                       # 本地音频数据集（除 data/README.md 外不进 git）
│   ├── train/{pos,neg}/        # 训练集
│   └── eval/{pos,neg}/         # 固定评测池（只测不训）
├── artifacts/
│   ├── features.npz            # 离线提取的特征缓存
│   ├── clf.joblib              # 训练好的分类器（附 clf.meta.json）
│   └── crawler/                # 爬虫状态、日志、pending 试听与个人 liked 副本
├── src/
│   ├── backbone.py             # PyAV 音频解码、30s 切片、MuQ 提取与多层池化
│   ├── layout.py               # 目录规则与 split/group/track 解析
│   ├── extract.py              # 离线批量提特征
│   ├── train.py                # 分组切分训练、单曲级评估与持久化
│   ├── eval.py                 # 固定评测池打分与阈值扫描
│   ├── lint_data.py            # 数据体检
│   └── server.py               # FastAPI 推理服务（含 clf 热加载）
├── scripts/
│   ├── sources.py              # Deezer & iTunes 30s 试听接口与歌单解析
│   ├── music_crawler.py        # 关联艺人图谱 / 分类 / 关键词 30s 爬虫
│   ├── import_playlist.py      # 从 Apple Music 导出歌单拉取 30s 起步样本
│   ├── review/                 # 网页试听审查与入库
│   └── browse/                 # 网页浏览与编辑数据集
├── tests/                      # 单元测试与端到端管线测试（不下载模型权重）
└── AGENTS.md                   # 给接手项目的 agent 看的上手说明
```

## 测试与代码检查

```bash
uv run pytest
uv run ruff check src scripts tests
uv run ruff format --check src scripts tests
```
