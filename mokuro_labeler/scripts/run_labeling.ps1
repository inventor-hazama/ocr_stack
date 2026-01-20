# run_labeling.ps1 - 改善版
# 吹き出し検出 + ラベル付与実行スクリプト

$InputRoot = "D:\ocr_stack\out\AQUAmariners"
$OutputRoot = "D:\ocr_stack\out\AQUAmariners\labeled_v2"
$ModelPath = "D:\ocr_stack\mokuro_labeler\models\bubble_yolov8m.pt"

# 画像ディレクトリは元のフォルダにある
$ImageDir = "G:\プログラム個人作成\ファイル管理\リンク及びOCRデータ作成\(C74) [CO-MIX (しのざきあきら)] AQUAmariners (ARIA)"

if (-not (Test-Path $ModelPath)) {
    Write-Host "Error: Model file not found at $ModelPath" -ForegroundColor Red
    Write-Host "Please place the YOLOv8 bubble detection model weights at this location." -ForegroundColor Yellow
    exit 1
}

if (-not (Test-Path $ImageDir)) {
    Write-Host "Error: Image directory not found at $ImageDir" -ForegroundColor Red
    exit 1
}

# 既存出力をクリア
if (Test-Path $OutputRoot) {
    Remove-Item $OutputRoot -Recurse -Force
}

$env:PYTHONPATH = "D:\ocr_stack\mokuro_labeler"
& "D:\ocr_stack\mokuro_env\.venv\Scripts\python.exe" D:\ocr_stack\mokuro_labeler\labeler\label_blocks.py `
    --manifest "$InputRoot\volume_manifest.json" `
    --blocks   "$InputRoot\blocks.jsonl" `
    --img_dir  "$ImageDir" `
    --model    "$ModelPath" `
    --out      "$OutputRoot\blocks_labeled.jsonl" `
    --debug_dir "$OutputRoot\debug" `
    --dump_bubbles `
    --device 0 `
    --conf 0.10 `
    --imgsz 1024 `
    --coverage_thr 0.70
