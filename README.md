# Manga OCR Pipeline for LLM

漫画の画像をOCRし、LLMによる翻訳や文字起こし修正に最適化された形式で出力するパイプラインシステムです。

## 機能

- **Batch Processing**: 複数の漫画ボリュームを一括処理
- **Mokuro Integration**: OCRエンジンとして [mokuro](https://github.com/kha-white/mokuro) を使用
- **Smart Labeling**: YOLOv8 とルールベースによる吹き出し検出と順序付け
- **LLM-Ready Output**: LLMが理解しやすいテキスト形式 (`for_llm_*.md`) を生成
  - 3層ソート (Panel -> Block -> Line)
  - SFX/Captionの分離
  - 重複テキストの自動除去

## 必要要件

- Python 3.10+
- CUDA対応GPU (推奨)

## セットアップ

```bash
# クローン
git clone https://github.com/YOUR_USERNAME/ocr_stack.git
cd ocr_stack

# 仮想環境作成
cd mokuro_env
python -m venv .venv
.venv\Scripts\activate

# 依存関係インストール
pip install -r ../requirements.txt
```

## 使い方

```powershell
python mokuro_llm_exporter/batch_process.py ^
    --input "G:\Manga_Input_Dir" ^
    --output "G:\Output_Dir" ^
    --work "G:\Work_Dir"
```

## ディレクトリ構成

- `mokuro_llm_exporter/`: メインスクリプトとExporter
- `mokuro_labeler/`: ラベリングロジックとモデル
- `mokuro_env/`: 仮想環境用ディレクトリ

## ライセンス

このプロジェクトは個人的な用途のために作成されました。
