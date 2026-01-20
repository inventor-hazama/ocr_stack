"""
export_mokuro_for_llm.py
.mokuroファイルからLLM用のデータ（blocks.jsonl, volume_manifest.json, crops, overlay）を抽出する
"""
import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import orjson
from natsort import natsorted
from PIL import Image
from tqdm import tqdm


# =============================================================================
# スキーマプローブ（.mokuroのバージョン差分を吸収）
# =============================================================================
def probe_schema(mokuro_data: dict) -> dict:
    """
    .mokuroのスキーマを検出し、キー名のマッピングを返す
    
    mokuro 0.2.x 形式:
    {
        "version": "0.2.2",
        "title": "...",
        "volume": "...",
        "pages": [
            {
                "img_path": "0001.png",
                "img_width": 800,
                "img_height": 1200,
                "blocks": [
                    {
                        "box": [x1, y1, x2, y2],
                        "lines": ["テキスト"],
                        "vertical": false,
                        "font_size": 35,
                        "lines_coords": [[[x1,y1], [x2,y2], [x3,y3], [x4,y4]]]
                    }
                ]
            }
        ]
    }
    """
    schema = {
        "version": mokuro_data.get("version", "unknown"),
        "pages_key": None,
        "img_path_key": None,
        "img_width_key": None,
        "img_height_key": None,
        "blocks_key": None,
        "box_key": None,
        "lines_key": None,
        "vertical_key": None,
    }
    
    # pagesキーを探す
    for key in ["pages", "Pages", "page_data", "ocr_results"]:
        if key in mokuro_data and isinstance(mokuro_data[key], list):
            schema["pages_key"] = key
            break
    
    if not schema["pages_key"]:
        return schema
    
    pages = mokuro_data[schema["pages_key"]]
    if not pages:
        return schema
    
    # blocksを持つページを探す
    sample_page = None
    blocks_key = None
    
    # まずblocksキーそのものを特定（ページごとにキーが違うことは稀だが念のため）
    # 最初のページでキー候補を確認
    first_page = pages[0]
    
    # img_pathキー
    for key in ["img_path", "image_path", "path", "filename", "img"]:
        if key in first_page:
            schema["img_path_key"] = key
            break
    
    # 画像サイズキー
    for key in ["img_width", "width", "w"]:
        if key in first_page:
            schema["img_width_key"] = key
            break
    
    for key in ["img_height", "height", "h"]:
        if key in first_page:
            schema["img_height_key"] = key
            break

    for key in ["blocks", "text_blocks", "ocr_blocks", "regions"]:
        if key in first_page and isinstance(first_page[key], list):
            blocks_key = key
            break
    
    if not blocks_key:
        return schema
    schema["blocks_key"] = blocks_key
    
    # blocksの中身が入っているページを探す
    for page in pages:
        if page.get(blocks_key):
            sample_page = page
            break
    
    if not sample_page:
        # 全ページ空の場合はスキーマ特定できないが、デフォルト動作として続けるしかない
        return schema

    blocks = sample_page[blocks_key]
    if not blocks:
        return schema
    
    sample_block = blocks[0]
    
    # boxキー
    for key in ["box", "bbox", "bounding_box", "rect", "coords"]:
        if key in sample_block:
            schema["box_key"] = key
            break
    
    # linesキー
    for key in ["lines", "text", "texts", "content"]:
        if key in sample_block:
            schema["lines_key"] = key
            break
    
    # verticalキー
    for key in ["vertical", "is_vertical", "direction"]:
        if key in sample_block:
            schema["vertical_key"] = key
            break
    
    return schema


def normalize_page(page: dict, schema: dict) -> dict:
    """ページデータを正規化形式に変換"""
    normalized = {
        "img_path": page.get(schema["img_path_key"], ""),
        "img_width": page.get(schema["img_width_key"], 0),
        "img_height": page.get(schema["img_height_key"], 0),
        "blocks": [],
    }
    
    blocks_key = schema["blocks_key"]
    if not blocks_key or blocks_key not in page:
        return normalized
    
    for block in page[blocks_key]:
        box_key = schema["box_key"]
        lines_key = schema["lines_key"]
        vertical_key = schema["vertical_key"]
        
        box = block.get(box_key, [0, 0, 0, 0])
        lines = block.get(lines_key, [])
        
        # linesが文字列の場合はリストに変換
        if isinstance(lines, str):
            lines = [lines]
        
        vertical = False
        if vertical_key and vertical_key in block:
            val = block[vertical_key]
            if isinstance(val, bool):
                vertical = val
            elif isinstance(val, str):
                vertical = val.lower() in ["vertical", "true", "v"]
        
        normalized["blocks"].append({
            "box": box,
            "lines": lines,
            "vertical": vertical,
            "font_size": block.get("font_size", 0),
            "lines_coords": block.get("lines_coords", []),
        })
    
    return normalized


# =============================================================================
# 出力生成
# =============================================================================
def generate_blocks_jsonl(pages: list[dict], volume_id: str) -> list[dict]:
    """blocks.jsonl用のデータを生成"""
    blocks_data = []
    
    for page_idx, page in enumerate(pages):
        page_num = page_idx + 1
        img_path = page["img_path"]
        
        for block_idx, block in enumerate(page["blocks"]):
            block_id = f"{volume_id}_{page_num:04d}_{block_idx:03d}"
            
            # linesを結合してテキストに
            text = "\n".join(block["lines"]) if block["lines"] else ""
            
            x1, y1, x2, y2 = block["box"]
            
            blocks_data.append({
                "block_id": block_id,
                "volume_id": volume_id,
                "page_num": page_num,
                "block_idx": block_idx,
                "img_path": img_path,
                "box": block["box"],
                "cx": (x1 + x2) / 2,
                "cy": (y1 + y2) / 2,
                "w": x2 - x1,
                "h": y2 - y1,
                "text": text,
                "vertical": block["vertical"],
                "font_size": block["font_size"],
            })
    
    return blocks_data


def generate_volume_manifest(mokuro_data: dict, pages: list[dict], volume_id: str, schema: dict) -> dict:
    """volume_manifest.jsonを生成"""
    manifest = {
        "volume_id": volume_id,
        "title": mokuro_data.get("title", volume_id),
        "volume": mokuro_data.get("volume", volume_id),
        "mokuro_version": schema["version"],
        "total_pages": len(pages),
        "total_blocks": sum(len(p["blocks"]) for p in pages),
        "pages": [],
    }
    
    for page_idx, page in enumerate(pages):
        page_num = page_idx + 1
        manifest["pages"].append({
            "page_num": page_num,
            "img_path": page["img_path"],
            "w": page["img_width"],
            "h": page["img_height"],
            "block_count": len(page["blocks"]),
        })
    
    return manifest


def crop_block(img: np.ndarray, box: list, padding: int = 5) -> np.ndarray:
    """画像からブロック領域を切り抜き"""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    
    # パディングを追加
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)
    
    return img[y1:y2, x1:x2]


def draw_overlay(img: np.ndarray, blocks: list[dict]) -> np.ndarray:
    """画像にブロックのバウンディングボックスを描画"""
    overlay = img.copy()
    
    colors = [
        (255, 0, 0),    # 赤
        (0, 255, 0),    # 緑
        (0, 0, 255),    # 青
        (255, 255, 0),  # シアン
        (255, 0, 255),  # マゼンタ
        (0, 255, 255),  # イエロー
    ]
    
    for idx, block in enumerate(blocks):
        x1, y1, x2, y2 = [int(v) for v in block["box"]]
        color = colors[idx % len(colors)]
        
        # 矩形を描画
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        
        # インデックスを描画
        cv2.putText(overlay, str(idx), (x1 + 5, y1 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # 縦書きの場合は"V"を追加
        if block.get("vertical"):
            cv2.putText(overlay, "V", (x1 + 5, y1 + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    return overlay


# =============================================================================
# メイン処理
# =============================================================================
def find_image_root(input_path: Path) -> Path:
    """
    入力パスから画像ルートディレクトリを特定
    .mokuroファイルの場合は同じディレクトリ、フォルダの場合はそのまま
    """
    if input_path.is_file() and input_path.suffix.lower() == ".mokuro":
        return input_path.parent
    return input_path


def find_mokuro_file(input_path: Path) -> Path | None:
    """入力パスから.mokuroファイルを探索（親ディレクトリも検索）"""
    if input_path.is_file() and input_path.suffix.lower() == ".mokuro":
        return input_path
    
    if input_path.is_dir():
        # ディレクトリ内を検索
        candidates = list(input_path.rglob("*.mokuro"))
        if candidates:
            candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
            return candidates[0]
        
        # mokuroは巻フォルダの親に.mokuroを生成するため、親ディレクトリも検索
        parent = input_path.parent
        parent_candidates = list(parent.glob("*.mokuro"))
        if parent_candidates:
            # ディレクトリ名に一致するものを優先
            for c in parent_candidates:
                if c.stem == input_path.name:
                    return c
            parent_candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
            return parent_candidates[0]
    
    return None


def resolve_image_path(img_path: str, image_root: Path) -> Path | None:
    """画像パスを解決"""
    # 相対パスの場合
    resolved = image_root / img_path
    if resolved.exists():
        return resolved
    
    # ファイル名のみの場合、サブディレクトリを探索
    for pattern in ["**/" + img_path, "**/" + Path(img_path).name]:
        matches = list(image_root.glob(pattern))
        if matches:
            return matches[0]
    
    return None


def main():
    parser = argparse.ArgumentParser(description="Export mokuro data for LLM processing")
    parser.add_argument("--input", required=True, help="Path to .mokuro file or directory containing it")
    parser.add_argument("--out_dir", required=True, help="Output directory")
    parser.add_argument("--volume_id", default=None, help="Volume ID (default: derived from input)")
    parser.add_argument("--write_crops", action="store_true", help="Generate cropped block images")
    parser.add_argument("--write_overlay", action="store_true", help="Generate overlay debug images")
    parser.add_argument("--crop_padding", type=int, default=5, help="Padding for crop images")
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # .mokuroファイルを探す
    mokuro_file = find_mokuro_file(input_path)
    if mokuro_file is None:
        raise FileNotFoundError(f"No .mokuro file found in: {input_path}")
    
    # 画像ルートを特定
    image_root = find_image_root(input_path)
    
    # volume_idを決定
    volume_id = args.volume_id or mokuro_file.stem
    
    print(f"Processing: {mokuro_file}")
    print(f"Image root: {image_root}")
    print(f"Volume ID: {volume_id}")
    
    # .mokuroファイルを読み込み
    with open(mokuro_file, "rb") as f:
        mokuro_data = orjson.loads(f.read())
    
    # スキーマをプローブ
    schema = probe_schema(mokuro_data)
    print(f"Detected schema version: {schema['version']}")
    
    # スキーマ情報を保存
    schema_path = out_dir / "schema_probe.json"
    with open(schema_path, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2, ensure_ascii=False)
    
    if not schema["pages_key"]:
        raise ValueError("Could not detect pages key in .mokuro file")
    
    # ページデータを正規化
    raw_pages = mokuro_data[schema["pages_key"]]
    pages = [normalize_page(page, schema) for page in raw_pages]
    
    # blocks.jsonlを生成
    blocks_data = generate_blocks_jsonl(pages, volume_id)
    blocks_path = out_dir / "blocks.jsonl"
    with open(blocks_path, "wb") as f:
        for block in blocks_data:
            f.write(orjson.dumps(block) + b"\n")
    print(f"Generated: {blocks_path} ({len(blocks_data)} blocks)")
    
    # volume_manifest.jsonを生成
    manifest = generate_volume_manifest(mokuro_data, pages, volume_id, schema)
    manifest_path = out_dir / "volume_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Generated: {manifest_path}")
    
    # crops / overlay の生成（オプション）
    if args.write_crops or args.write_overlay:
        crops_dir = out_dir / "crops"
        debug_dir = out_dir / "debug"
        
        if args.write_crops:
            crops_dir.mkdir(parents=True, exist_ok=True)
        if args.write_overlay:
            debug_dir.mkdir(parents=True, exist_ok=True)
        
        for page_idx, page in enumerate(tqdm(pages, desc="Processing images")):
            page_num = page_idx + 1
            img_path_str = page["img_path"]
            
            # 画像パスを解決
            img_path = resolve_image_path(img_path_str, image_root)
            if img_path is None:
                print(f"Warning: Image not found: {img_path_str}")
                continue
            
            # 画像を読み込み
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"Warning: Failed to load image: {img_path}")
                continue
            
            # crops生成
            if args.write_crops and page["blocks"]:
                page_crops_dir = crops_dir / f"{page_num:04d}"
                page_crops_dir.mkdir(parents=True, exist_ok=True)
                
                for block_idx, block in enumerate(page["blocks"]):
                    crop = crop_block(img, block["box"], args.crop_padding)
                    crop_path = page_crops_dir / f"{page_num:04d}_{block_idx:03d}.png"
                    cv2.imwrite(str(crop_path), crop)
            
            # overlay生成
            if args.write_overlay:
                overlay = draw_overlay(img, page["blocks"])
                overlay_path = debug_dir / f"{page_num:04d}_overlay.png"
                cv2.imwrite(str(overlay_path), overlay)
    
    print("Export complete!")
    print(f"Output directory: {out_dir}")


if __name__ == "__main__":
    main()
