# pipeline.py
"""
E2Eパイプライン: ZIP/フォルダ → mokuro → .mokuro → LLM用 blocks.jsonl
"""
import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

from natsort import natsorted

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def is_archive(p: Path) -> bool:
    return p.suffix.lower() in {".zip", ".cbz"}


def extract_archive(src: Path, dst: Path) -> None:
    """アーカイブを展開"""
    dst.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src, "r") as zf:
        zf.extractall(dst)
    print(f"Extracted: {src} -> {dst}")


def find_mokuro_file(root: Path) -> Path | None:
    """ディレクトリ内の.mokuroファイルを探索"""
    cands = list(root.rglob("*.mokuro"))
    if not cands:
        return None
    cands.sort(key=lambda p: p.stat().st_size, reverse=True)
    return cands[0]


def looks_like_volume_dir(root: Path) -> bool:
    """画像を含むディレクトリかどうかを判定"""
    imgs = [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS]
    return len(imgs) > 0


def img_count(d: Path) -> int:
    """ディレクトリ内の画像数をカウント"""
    return len([p for p in d.rglob("*") if p.suffix.lower() in IMG_EXTS])


def run_mokuro(volume_dir: Path) -> None:
    """mokuroを実行して.mokuroを生成"""
    import shutil
    
    # 仮想環境のmokuroを使用
    mokuro_exe = Path("D:/ocr_stack/mokuro_env/.venv/Scripts/mokuro.exe")
    if not mokuro_exe.exists():
        mokuro_exe = Path("mokuro")  # フォールバック
    
    # 既存の_ocrディレクトリがあれば削除（再処理のため）
    parent_dir = volume_dir.parent
    ocr_dir = parent_dir / "_ocr"
    if ocr_dir.exists():
        print(f"Removing existing _ocr directory: {ocr_dir}")
        shutil.rmtree(ocr_dir)
    
    # 既存の.mokuroファイルがあれば削除
    for old_mokuro in parent_dir.glob("*.mokuro"):
        print(f"Removing existing .mokuro file: {old_mokuro}")
        old_mokuro.unlink()
    
    cmd = [
        str(mokuro_exe),
        str(volume_dir),
        "--disable_confirmation",
        "--disable_html",
    ]
    print("Running:", " ".join(cmd))
    
    try:
        subprocess.check_call(cmd)
    except subprocess.CalledProcessError as e:
        print(f"Warning: mokuro returned exit code {e.returncode}")
        # exit code 1 or 2 はmokuroが何かをスキップした場合に発生することがある
        # .mokuroが生成されていれば続行するため、例外を再発生させない
        if e.returncode in (1, 2):
            print("mokuro may have skipped some files, checking for .mokuro output...")
        else:
            raise


def run_export(
    exporter_py: Path,
    input_path: Path,
    out_dir: Path,
    volume_id: str,
    write_crops: bool,
    write_overlay: bool
) -> None:
    """export_mokuro_for_llm.pyを実行"""
    cmd = [
        sys.executable,
        str(exporter_py),
        "--input", str(input_path),
        "--out_dir", str(out_dir),
        "--volume_id", volume_id,
    ]
    if write_crops:
        cmd.append("--write_crops")
    if write_overlay:
        cmd.append("--write_overlay")
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd)


def main():
    ap = argparse.ArgumentParser(description="E2E Pipeline: Input -> mokuro -> LLM export")
    ap.add_argument("--input", required=True, help="巻フォルダ / zip / cbz / .mokuro")
    ap.add_argument("--out_root", required=True, help="出力ルートディレクトリ")
    ap.add_argument("--work_root", required=True, help="作業ルートディレクトリ")
    ap.add_argument("--volume_id", default=None, help="ボリュームID（省略時は入力名から導出）")
    ap.add_argument("--write_crops", action="store_true", help="crop画像を生成")
    ap.add_argument("--write_overlay", action="store_true", help="overlay画像を生成")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_root = Path(args.out_root)
    work_root = Path(args.work_root)
    volume_id = args.volume_id or in_path.stem

    out_dir = out_root / volume_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # 1) 入力を正規化（フォルダまたは.mokuroファイルに）
    # -------------------------------------------------------------------------
    work_dir = work_root / volume_id
    work_dir.mkdir(parents=True, exist_ok=True)

    normalized_root = None
    mokuro_file = None

    if in_path.is_dir():
        # 入力がディレクトリの場合
        normalized_root = in_path
    elif is_archive(in_path):
        # 入力がZIP/CBZの場合
        extract_dir = work_dir / "extracted"
        extract_archive(in_path, extract_dir)
        normalized_root = extract_dir
    elif in_path.suffix.lower() == ".mokuro":
        # 入力が.mokuroファイルの場合
        mokuro_file = in_path
        normalized_root = in_path.parent
    else:
        raise SystemExit(f"Unsupported input type: {in_path}")

    # -------------------------------------------------------------------------
    # 2) .mokuroファイルを確認、無ければmokuroを実行
    # -------------------------------------------------------------------------
    if mokuro_file is None:
        mokuro_file = find_mokuro_file(normalized_root)

    if mokuro_file is None:
        # .mokuroが無い場合は、画像ディレクトリを探してmokuroを実行
        candidate_dirs = [
            p for p in [normalized_root] + list(normalized_root.rglob("*"))
            if p.is_dir() and looks_like_volume_dir(p)
        ]
        
        if not candidate_dirs:
            raise SystemExit("No image directory found to run mokuro on.")
        
        # 画像数が最も多いディレクトリを選択
        candidate_dirs.sort(key=img_count, reverse=True)
        volume_dir = candidate_dirs[0]
        
        print(f"Selected volume directory: {volume_dir}")
        print(f"Image count: {img_count(volume_dir)}")
        
        run_mokuro(volume_dir)
        
        # mokuro実行後に.mokuroファイルを探す
        # mokuroは巻フォルダの親ディレクトリに.mokuroを生成する
        mokuro_file = find_mokuro_file(volume_dir.parent)
        if mokuro_file is None:
            mokuro_file = find_mokuro_file(volume_dir)
        
        if mokuro_file is None:
            raise SystemExit("mokuro finished but no .mokuro file was produced.")
        
        # exportの入力はフォルダ（相対パス解決のため）
        export_input = volume_dir
    else:
        # 既存の.mokuroがある場合
        export_input = mokuro_file

    print(f"Using .mokuro file: {mokuro_file}")

    # -------------------------------------------------------------------------
    # 3) export_mokuro_for_llm.py を実行
    # -------------------------------------------------------------------------
    exporter_py = Path(__file__).parent / "export_mokuro_for_llm.py"
    run_export(exporter_py, export_input, out_dir, volume_id, args.write_crops, args.write_overlay)

    print("=" * 60)
    print("DONE!")
    print(f"Output: {out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
