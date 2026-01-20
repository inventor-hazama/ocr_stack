#!/usr/bin/env python
"""
batch_process.py
数百件のボリュームを一括処理し、for_llm_[名前].md を生成するバッチ処理システム
"""
import argparse
import logging
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import NamedTuple


# ============================================================
# 設定
# ============================================================
BASE_DIR = Path(r"G:\プログラム個人作成\ocr_stack")
MOKURO_VENV = BASE_DIR / "mokuro_env" / ".venv"
PYTHON_EXE = MOKURO_VENV / "Scripts" / "python.exe"

PIPELINE_PY = BASE_DIR / "mokuro_llm_exporter" / "pipeline.py"
LABEL_BLOCKS_PY = BASE_DIR / "mokuro_labeler" / "labeler" / "label_blocks.py"
EXPORT_FOR_LLM_PY = BASE_DIR / "mokuro_llm_exporter" / "scripts" / "export_for_llm.py"

BUBBLE_MODEL = BASE_DIR / "mokuro_labeler" / "models" / "bubble_yolov8m.pt"
PANEL_MODEL = BASE_DIR / "mokuro_labeler" / "models" / "manga109_best.pt"

# 対応する拡張子
ARCHIVE_EXTS = {".zip", ".cbz", ".rar", ".7z"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# ============================================================
# Windows拡張パス対応
# ============================================================
def to_extended_path(path: Path) -> str:
    """Windows拡張パス形式に変換（特殊文字を含むパスでも動作するように）"""
    resolved = str(path.resolve())
    prefix = r'\\?'
    if os.name == 'nt' and not resolved.startswith(prefix + '\\'):
        return prefix + '\\' + resolved
    return resolved


def safe_makedirs(path: Path) -> None:
    """特殊文字を含むパスでも動作するディレクトリ作成"""
    os.makedirs(to_extended_path(path), exist_ok=True)


def safe_rmtree(path: Path) -> None:
    """特殊文字を含むパスでも動作するディレクトリ削除"""
    if path.exists():
        shutil.rmtree(to_extended_path(path), ignore_errors=True)


# ============================================================
# 結果クラス
# ============================================================
class ResultStatus(Enum):
    SUCCESS = "success"
    SKIPPED = "skipped"
    ERROR_OCR = "error_ocr"
    ERROR_LABEL = "error_label"
    ERROR_EXPORT = "error_export"
    ERROR_UNKNOWN = "error_unknown"


class ProcessResult(NamedTuple):
    status: ResultStatus
    duration_sec: float = 0.0
    error_msg: str = ""


# ============================================================
# スキャン
# ============================================================
def scan_input_folder(input_dir: Path) -> list[Path]:
    """入力フォルダ直下のサブフォルダ・アーカイブを列挙"""
    items = []
    for item in input_dir.iterdir():
        if item.is_dir():
            # ディレクトリ（画像を含むか確認）
            has_images = any(
                f.suffix.lower() in IMAGE_EXTS
                for f in item.rglob("*") if f.is_file()
            )
            if has_images:
                items.append(item)
        elif item.suffix.lower() in ARCHIVE_EXTS:
            # アーカイブファイル
            items.append(item)
    return sorted(items, key=lambda p: p.name)


def get_output_filename(volume_path: Path) -> str:
    """ボリュームパスから出力ファイル名を生成"""
    name = volume_path.stem if volume_path.is_file() else volume_path.name
    return f"for_llm_{name}.md"


def should_skip(volume_path: Path, output_dir: Path) -> bool:
    """既に出力ファイルが存在するかチェック"""
    output_file = output_dir / get_output_filename(volume_path)
    return output_file.exists()


# ============================================================
# 処理ステップ
# ============================================================
def run_subprocess(cmd: list[str], cwd: Path = None, timeout: int = 600) -> tuple[bool, str]:
    """サブプロセス実行、成功/失敗とエラーメッセージを返す"""
    try:
        result = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace"
        )
        if result.returncode != 0:
            return False, result.stderr or result.stdout
        return True, ""
    except subprocess.TimeoutExpired:
        return False, "Timeout expired"
    except Exception as e:
        return False, str(e)


def step_ocr(volume_path: Path, work_dir: Path, volume_id: str, logger: logging.Logger) -> bool:
    """OCR処理（pipeline.py）"""
    logger.info(f"  OCR starting...")
    
    cmd = [
        str(PYTHON_EXE),
        str(PIPELINE_PY),
        "--input", str(volume_path),
        "--out_root", str(work_dir),
        "--work_root", str(work_dir / "_temp"),
        "--volume_id", volume_id,
    ]
    
    success, error = run_subprocess(cmd, timeout=1200)  # 20分タイムアウト
    if not success:
        logger.error(f"  OCR failed: {error[:200]}")
    return success


def step_label(work_dir: Path, volume_id: str, img_dir: Path, logger: logging.Logger) -> bool:
    """ラベル付け処理（label_blocks.py）"""
    logger.info(f"  Labeling starting...")
    
    vol_work = work_dir / volume_id
    manifest = vol_work / "volume_manifest.json"
    blocks = vol_work / "blocks.jsonl"
    out_jsonl = vol_work / "labeled" / "blocks_labeled.jsonl"
    
    if not manifest.exists() or not blocks.exists():
        logger.error(f"  Labeling failed: Required files not found")
        return False
    
    cmd = [
        str(PYTHON_EXE),
        str(LABEL_BLOCKS_PY),
        "--manifest", str(manifest),
        "--blocks", str(blocks),
        "--img_dir", str(img_dir),
        "--out", str(out_jsonl),
        "--model", str(BUBBLE_MODEL),
        "--panel_model", str(PANEL_MODEL),
        "--panel_class", "0",
        "--conf", "0.1",
        "--imgsz", "1024",
        "--coverage_thr", "0.7",
    ]
    
    success, error = run_subprocess(cmd, cwd=LABEL_BLOCKS_PY.parent, timeout=600)
    if not success:
        logger.error(f"  Labeling failed: {error[:200]}")
    return success


def step_export(work_dir: Path, volume_id: str, output_dir: Path, output_filename: str, logger: logging.Logger) -> bool:
    """LLM Export処理（export_for_llm.py）"""
    logger.info(f"  Exporting...")
    
    vol_work = work_dir / volume_id
    labeled_jsonl = vol_work / "labeled" / "blocks_labeled.jsonl"
    output_file = output_dir / output_filename
    
    if not labeled_jsonl.exists():
        logger.error(f"  Export failed: Labeled file not found")
        return False
    
    cmd = [
        str(PYTHON_EXE),
        str(EXPORT_FOR_LLM_PY),
        str(labeled_jsonl),
        str(output_file),
    ]
    
    success, error = run_subprocess(cmd, timeout=120)
    if not success:
        logger.error(f"  Export failed: {error[:200]}")
    return success


def process_volume(
    volume_path: Path,
    work_dir: Path,
    output_dir: Path,
    logger: logging.Logger
) -> ProcessResult:
    """1ボリュームを処理"""
    start_time = time.time()
    
    # ボリュームIDと出力ファイル名
    volume_id = volume_path.stem if volume_path.is_file() else volume_path.name
    output_filename = get_output_filename(volume_path)
    
    # 画像ディレクトリ（フォルダの場合はそのまま、アーカイブの場合は展開先）
    if volume_path.is_dir():
        img_dir = volume_path
    else:
        img_dir = work_dir / "_temp" / volume_id / "extracted"
    
    try:
        # Step 1: OCR
        if not step_ocr(volume_path, work_dir, volume_id, logger):
            return ProcessResult(ResultStatus.ERROR_OCR, time.time() - start_time, "OCR failed")
        
        # Step 2: Labeling
        if not step_label(work_dir, volume_id, img_dir, logger):
            return ProcessResult(ResultStatus.ERROR_LABEL, time.time() - start_time, "Labeling failed")
        
        # Step 3: Export
        if not step_export(work_dir, volume_id, output_dir, output_filename, logger):
            return ProcessResult(ResultStatus.ERROR_EXPORT, time.time() - start_time, "Export failed")
        
        return ProcessResult(ResultStatus.SUCCESS, time.time() - start_time)
        
    except Exception as e:
        return ProcessResult(ResultStatus.ERROR_UNKNOWN, time.time() - start_time, str(e))
    
    finally:
        # 中間ファイル削除
        vol_work = work_dir / volume_id
        safe_rmtree(vol_work)
        # 一時ディレクトリも削除
        temp_dir = work_dir / "_temp" / volume_id
        safe_rmtree(temp_dir)


# ============================================================
# メイン
# ============================================================
def setup_logger(log_file: Path) -> logging.Logger:
    """ロガーの設定"""
    logger = logging.getLogger("batch_process")
    logger.setLevel(logging.INFO)
    
    # ファイルハンドラ
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)
    
    # コンソールハンドラ
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(ch)
    
    return logger


def main():
    parser = argparse.ArgumentParser(description="Batch process manga volumes for LLM")
    parser.add_argument("--input", required=True, help="入力フォルダ（処理対象の親ディレクトリ）")
    parser.add_argument("--output", required=True, help="出力フォルダ（for_llm_*.md の保存先）")
    parser.add_argument("--work", default=r"G:\プログラム個人作成\ocr_stack\work", help="作業フォルダ")
    parser.add_argument("--log", default=None, help="ログファイルパス")
    parser.add_argument("--dry-run", action="store_true", help="実際には処理せず、対象一覧のみ表示")
    parser.add_argument("--force", action="store_true", help="既存出力があっても再処理")
    args = parser.parse_args()
    
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    work_dir = Path(args.work)
    
    # ログファイル
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = Path(args.log) if args.log else output_dir / f"batch_{timestamp}.log"
    
    # ディレクトリ作成
    safe_makedirs(output_dir)
    safe_makedirs(work_dir)
    
    # ロガー設定
    logger = setup_logger(log_file)
    
    logger.info("=" * 60)
    logger.info("Batch Processing Started")
    logger.info("=" * 60)
    logger.info(f"Input:  {input_dir}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Work:   {work_dir}")
    logger.info(f"Log:    {log_file}")
    
    # スキャン
    all_volumes = scan_input_folder(input_dir)
    logger.info(f"Found {len(all_volumes)} volumes in input folder")
    
    # フィルタリング
    if args.force:
        volumes_to_process = all_volumes
        skipped_count = 0
    else:
        volumes_to_process = [v for v in all_volumes if not should_skip(v, output_dir)]
        skipped_count = len(all_volumes) - len(volumes_to_process)
    
    logger.info(f"Skipping {skipped_count} volumes (already processed)")
    logger.info(f"Processing {len(volumes_to_process)} volumes")
    
    # Dry-run
    if args.dry_run:
        logger.info("=== DRY RUN - No actual processing ===")
        for i, v in enumerate(volumes_to_process, 1):
            logger.info(f"  [{i}] {v.name}")
        return
    
    # 処理実行
    results: list[tuple[Path, ProcessResult]] = []
    total = len(volumes_to_process)
    
    for i, volume in enumerate(volumes_to_process, 1):
        logger.info(f"[{i}/{total}] {volume.name}")
        result = process_volume(volume, work_dir, output_dir, logger)
        results.append((volume, result))
        
        status_str = result.status.value
        duration_str = f"{result.duration_sec:.1f}s"
        if result.status == ResultStatus.SUCCESS:
            logger.info(f"  -> {status_str} ({duration_str})")
        else:
            logger.error(f"  -> {status_str} ({duration_str})")
    
    # レポート
    logger.info("=" * 60)
    logger.info("Batch Processing Completed")
    logger.info("=" * 60)
    
    success_count = sum(1 for _, r in results if r.status == ResultStatus.SUCCESS)
    error_count = sum(1 for _, r in results if r.status not in (ResultStatus.SUCCESS, ResultStatus.SKIPPED))
    
    logger.info(f"Success: {success_count}, Skipped: {skipped_count}, Errors: {error_count}")
    
    if error_count > 0:
        logger.info("Failed volumes:")
        for volume, result in results:
            if result.status not in (ResultStatus.SUCCESS, ResultStatus.SKIPPED):
                logger.info(f"  - {volume.name}: {result.status.value} - {result.error_msg}")
    
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
