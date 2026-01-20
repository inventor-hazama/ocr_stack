# mokuro LLM Exporter

mokuroで生成された `.mokuro` ファイルから、LLM並び替え用の `blocks.jsonl` と `volume_manifest.json` を抽出するツール群。

## 前提条件

- Python 3.10以上
- PyTorch（CUDA対応）が導入済み（`D:\ocr_stack\mokuro_env\.venv` を使用可能）
- mokuro 0.2.x

## セットアップ

```powershell
# mokuro_env の venv を使用（既存環境を流用）
cd D:\ocr_stack\mokuro_llm_exporter
..\mokuro_env\.venv\Scripts\Activate.ps1

# 追加パッケージのインストール（必要な場合）
pip install -r requirements.txt
```

## 使用方法

### PowerShell 1発実行

```powershell
.\scripts\run_e2e.ps1 -Input "D:\manga\TITLE\vol01.zip" -OutRoot "D:\out" -WorkRoot "D:\work"
```

### Python直接実行

```powershell
python pipeline.py --input "D:\manga\vol01" --out_root "D:\out" --work_root "D:\work" --write_crops --write_overlay
```

## 入力形式

| 入力タイプ | 例 |
|------------|-----|
| 巻フォルダ | `D:\manga\vol01\` |
| ZIP/CBZ | `D:\manga\vol01.zip` |
| .mokuroファイル | `D:\manga\vol01.mokuro` |

## 出力構成

```
out_root/<volume_id>/
├── volume_manifest.json   # 巻メタデータ
├── blocks.jsonl           # LLM用テキストブロック
├── schema_probe.json      # スキーマ検出結果
├── crops/                 # 切り抜き画像（オプション）
│   └── 0001/
│       └── 0001_001.png
└── debug/                 # オーバーレイ画像（オプション）
    └── 0001_overlay.png
```

## ライセンス

MIT
