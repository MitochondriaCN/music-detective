# 数据集布局

所有本地音频都实体落在 `data/` 下，**不用软链接或 Junction**，可独立复制、备份、迁移。
`data/` 内除本说明外全部不进 git（见 `.gitignore`）。

## 目录约定

```text
data/
├── train/pos/   # 训练集正样本（喜欢的歌）
├── train/neg/   # 训练集负样本（不喜欢的歌）
├── eval/pos/    # 冻结评测池正样本（只测不训）
└── eval/neg/    # 冻结评测池负样本（只测不训）
```

支持格式：`.mp3` / `.m4a` / `.aac` / `.flac` / `.wav` / `.ogg` / `.opus` / `.wma`。

## 两种放法（可混用）

1. **直接平铺音频文件**：例如 `data/train/pos/秒針を噛む.mp3`。每首歌自成一个分组。
2. **按子目录分组**：例如按艺人/专辑建目录 `data/train/pos/ZUTOMAYO/秒針を噛む.mp3`，或爬虫审查入库的 `data/train/pos/deezer_578706412/preview.mp3`（同目录可带 `meta.json` 和 `cover.jpg`）。同一个顶级子目录视作同一个分组。

规则：

- **split 与 label 完全由目录位置决定**（`data/<train|eval>/<pos|neg>/...`），不维护额外清单文件；挪目录或挪文件即改归属。
- `src.train` 按分组做 train/val 切分：同一首歌切出的多个 30 秒切片、以及同一个子目录下的歌，**绝不会同时出现在训练和验证集里**。
- 同一份音频文件（SHA-256 相同）或同一个子目录名不能同时出现在多个 split 或 label 中，`src.lint_data` 会报错。
- `eval/` 是冻结评测池：日常只增删调整 `train/`，评测池里的曲目不要动；确需调整要明确说明原因。
- 30 秒试听片段和完整歌曲**可以混放在一起**：`src.extract` 会把完整歌均匀切成若干段 30 秒切片，训练时每首歌总权重归一化为 1，确保长歌不会压过 30 秒片段，也消除训练与 30 秒爬虫推理之间的时长分布差。

## 维护流程

新增或整理数据后，依次跑体检、提特征、训练和评测：

```bash
uv run python -m src.lint_data --skip-features
uv run python -m src.extract --batch-size 4 --num-workers 4
uv run python -m src.train --refit-full
uv run python -m src.eval --sweep
```
