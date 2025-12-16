# sd-charactergen-docker

CharacterGen (2D Stage) のDocker環境。単一のアニメキャラ画像から多視点2D画像を生成し、LoRA学習用トレーニングデータを作成します。

## 概要

- 正面画像のみのキャラクターから複数角度の2D画像を生成
- LoRA学習用のトレーニングデータ作成
- 3Dメッシュは不要、2D Stageのみ使用

> **Note**: 本ツールは**アニメ調の人物キャラクター画像**に特化しています。実写画像や風景画像には対応していません。

## 前提条件

- Ubuntu 22.04+ (または同等のLinux)
- NVIDIA GPU (VRAM 8GB以上推奨)
- Docker & Docker Compose
- NVIDIA Container Toolkit

### NVIDIA Container Toolkitのインストール

```bash
# リポジトリの追加
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# インストール
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

## セットアップ

### 1. ディレクトリ作成 & シンボリックリンク

```bash
make setup
```

これにより以下が作成されます:
- `~/ai-models/stable-diffusion/charactergen/` - モデル格納ディレクトリ
- `input/` - 入力画像ディレクトリ
- `output/` - 出力画像ディレクトリ
- `models` -> `~/ai-models/stable-diffusion/` へのシンボリックリンク

### 2. モデルのダウンロード

```bash
make download-models
```

HuggingFaceから CharacterGen モデルをダウンロードします。

### 3. Dockerイメージのビルド

```bash
make build
```

## 使用方法

### 単一画像から多視点生成

```bash
# input/フォルダに画像を配置
cp mychar.png input/

# 生成実行
make generate INPUT=mychar.png
```

### 全画像の一括処理

```bash
# input/フォルダに複数の画像を配置
cp *.png input/

# 一括生成
make generate-all
```

### WebUI (Gradio) の起動

```bash
make webui
# ブラウザで http://localhost:7860 にアクセス
```

## 出力形式オプション

### 個別ファイルとして出力（デフォルト）

```bash
make generate INPUT=mychar.png
# 出力:
# output/mychar/front.png
# output/mychar/left.png
# output/mychar/back.png
# output/mychar/right.png
```

### タイル画像として出力（1枚に4視点）

```bash
make generate INPUT=mychar.png FORMAT=tile
# 出力: output/mychar_tile.png
```

### LoRA学習用にトリガーワード付きで出力

```bash
make generate INPUT=mychar.png TRIGGER=mycharacter
# 出力:
# output/mychar/mycharacter_front.png
# output/mychar/mycharacter_left.png
# output/mychar/mycharacter_back.png
# output/mychar/mycharacter_right.png
```

### その他のオプション

```bash
# シード値の指定
make generate INPUT=mychar.png SEED=123

# 推論ステップ数の指定（デフォルト: 50）
make generate INPUT=mychar.png STEPS=70
```

## ディレクトリ構造

```
sd-charactergen-docker/
├── compose.yml
├── Makefile
├── Dockerfile
├── README.md
├── .gitignore
├── models/                   # ~/ai-models/stable-diffusion/ へのシンボリックリンク
│   └── charactergen/         # CharacterGen専用モデル
│       ├── 2D_Stage/
│       └── 3D_Stage/
├── input/                    # 入力画像（正面キャラ画像）
└── output/                   # 生成された多視点画像
```

## モデル管理方式

モデルは `~/ai-models/stable-diffusion/` に一元管理し、シンボリックリンクで参照します。

```
~/ai-models/stable-diffusion/
├── checkpoints/
├── controlnet/
├── loras/
├── vae/
└── charactergen/             # CharacterGen専用
    ├── 2D_Stage/
    └── 3D_Stage/
```

## Makeコマンド一覧

| コマンド | 説明 |
|---------|------|
| `make setup` | ディレクトリ作成 + シンボリックリンク作成 |
| `make download-models` | CharacterGenモデルをダウンロード |
| `make build` | Dockerイメージをビルド |
| `make generate INPUT=image.png` | 多視点画像生成（単一画像） |
| `make generate-all` | input/内の全画像を処理 |
| `make webui` | Gradio WebUIを起動 |
| `make up` | コンテナ起動（インタラクティブモード） |
| `make down` | コンテナ停止 |
| `make logs` | ログ表示 |
| `make clean` | 出力ファイルのクリーンアップ |

## LoRA学習データとしての使い方

生成された多視点画像は、LoRA学習のトレーニングデータとして使用できます。

1. 多視点画像を生成
   ```bash
   make generate INPUT=mychar.png TRIGGER=mycharacter
   ```

2. 生成された画像を `sd-dataset-tagger-editor-docker` でタグ付け

3. タグ付けされたデータセットを `sd-webui-kohya-docker` でLoRA学習

## 注意点

- VRAMは8GB以上推奨
- アニメ調キャラクターに最適化されています
- 複雑なポーズも自動でA-poseに正規化されます
- 生成される視点は固定（正面、左90°、後ろ、右90°）
- `~/ai-models/stable-diffusion/charactergen/` は他のプロジェクトと共有可能

## トラブルシューティング

### CUDA out of memory

VRAMが不足している場合:
- 推論ステップ数を減らす: `make generate INPUT=mychar.png STEPS=30`
- 他のGPUを使用するアプリケーションを終了する

### 背景除去がうまくいかない

背景除去をスキップしてDockerコンテナ内で直接実行:
```bash
make up
python /app/scripts/inference_2d.py --input /input/mychar.png --no-bg-remove
```

## 関連リポジトリ（シリーズ）

| リポジトリ | 用途 |
|-----------|------|
| [sd-dataset-tagger-editor-docker](https://github.com/masakaya/sd-dataset-tagger-editor-docker) | タグ付け |
| **sd-charactergen-docker** | 多視点画像生成（本リポジトリ） |
| [sd-webui-kohya-docker](https://github.com/masakaya/sd-webui-kohya-docker) | LoRA学習 |
| [sd-comfyui-controlnet-docker](https://github.com/masakaya/sd-comfyui-controlnet-docker) | 画像生成 |

## 参考

- [CharacterGen 公式リポジトリ](https://github.com/zjp-shadow/CharacterGen)
- [CharacterGen Paper (SIGGRAPH 2024)](https://charactergen.github.io/)

## ライセンス

CharacterGenのライセンスに準拠します。
