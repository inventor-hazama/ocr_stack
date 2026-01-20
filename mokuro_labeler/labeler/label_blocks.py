"""
label_blocks.py
mokuroのOCR結果に吹き出し検出とルールベース分類を適用してラベル付けを行う（改善版）
"""
import argparse
import json
import os
from pathlib import Path
import orjson
from tqdm import tqdm

from detector import BubbleDetector, dump_bubbles_json
from heuristics import classify_outside, calc_page_stats
from vis_utils import create_debug_overlay


def to_extended_path(path: Path) -> str:
    """Windows拡張パス形式に変換（特殊文字を含むパスでも動作するように）"""
    resolved = str(path.resolve())
    prefix = r'\\?'  # Extended-length path prefix
    if os.name == 'nt' and not resolved.startswith(prefix + '\\'):
        return prefix + '\\' + resolved
    return resolved


def safe_makedirs(path: Path) -> None:
    """特殊文字を含むパスでも動作するディレクトリ作成"""
    os.makedirs(to_extended_path(path), exist_ok=True)


def safe_open(path: Path, mode: str):
    """特殊文字を含むパスでも動作するファイルオープン"""
    return open(to_extended_path(path), mode)


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "rb") as f:
        return [orjson.loads(line) for line in f]


def save_jsonl(data: list[dict], path: Path):
    safe_makedirs(path.parent)
    with safe_open(path, "wb") as f:
        for item in data:
            f.write(orjson.dumps(item) + b"\n")

def resolve_img_path(base_dir: Path, img_rel_path: str) -> Path | None:
    # 単純結合
    p = base_dir / img_rel_path
    if p.exists(): return p
    
    # ファイル名のみで検索
    name = Path(img_rel_path).name
    candidates = list(base_dir.rglob(name))
    if candidates: return candidates[0]
    
    return None

def calc_block_center(box: list) -> tuple:
    """ブロックの中心座標を計算"""
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

def calc_distance(box_a: list, box_b: list) -> float:
    """2つのブロック間のユークリッド距離を計算"""
    cx_a, cy_a = calc_block_center(box_a)
    cx_b, cy_b = calc_block_center(box_b)
    return round(((cx_a - cx_b)**2 + (cy_a - cy_b)**2) ** 0.5, 2)

def sort_blocks_reading_order(blocks: list) -> list:
    """
    ブロックを漫画の読み順（右上→左下）でソート
    簡易版: Y座標を行バンドに量子化し、同一行内は右から左へ
    """
    def sort_key(b):
        box = b["box"]
        cx = (box[0] + box[2]) / 2
        cy = (box[1] + box[3]) / 2
        # Y座標を30pxごとにバンド化、行内は右から左（xが大きい順）
        y_band = int(cy / 30)
        return (y_band, -cx)
    
    return sorted(blocks, key=sort_key)

def add_neighbor_distances(page_blocks: list) -> list:
    """
    ページ内のブロックに前後ブロックとの距離情報を追加
    """
    sorted_blocks = sort_blocks_reading_order(page_blocks)
    
    for i, block in enumerate(sorted_blocks):
        neighbor_info = {
            "order_index": i,
            "prev_dist": None,
            "next_dist": None,
            "prev_block_idx": None,
            "next_block_idx": None
        }
        
        if i > 0:
            prev_block = sorted_blocks[i - 1]
            neighbor_info["prev_dist"] = calc_distance(block["box"], prev_block["box"])
            neighbor_info["prev_block_idx"] = prev_block.get("block_idx")
        
        if i < len(sorted_blocks) - 1:
            next_block = sorted_blocks[i + 1]
            neighbor_info["next_dist"] = calc_distance(block["box"], next_block["box"])
            neighbor_info["next_block_idx"] = next_block.get("block_idx")
        
        block["neighbor"] = neighbor_info
    
    return sorted_blocks

def main():
    parser = argparse.ArgumentParser(description="Label mokuro blocks with bubble detection and heuristics")
    parser.add_argument("--manifest", required=True, help="volume_manifest.json path")
    parser.add_argument("--blocks", required=True, help="blocks.jsonl path")
    parser.add_argument("--img_dir", required=False, help="Image directory (default: folder of manifest)")
    parser.add_argument("--model", required=True, help="YOLOv8 weights path")
    parser.add_argument("--out", required=True, help="Output labeled jsonl path")
    parser.add_argument("--debug_dir", required=False, help="Directory for debug overlay images")
    parser.add_argument("--device", default="0", help="Inference device (0 or cpu)")
    parser.add_argument("--conf", type=float, default=0.10, help="YOLO confidence threshold (default: 0.10)")
    parser.add_argument("--imgsz", type=int, default=1024, help="YOLO inference image size (default: 1024)")
    parser.add_argument("--coverage_thr", type=float, default=0.70, help="Coverage threshold for bubble matching (default: 0.70)")
    parser.add_argument("--iou_thr", type=float, default=0.30, help="IoU threshold (deprecated, use coverage_thr)")
    parser.add_argument("--dump_bubbles", action="store_true", help="Dump bubble detection results to JSON files")
    parser.add_argument("--panel_model", required=False, help="YOLOv8 panel detection model path (optional)")
    parser.add_argument("--panel_conf", type=float, default=0.25, help="Panel detection confidence threshold (default: 0.25)")
    parser.add_argument("--panel_class", type=int, default=0, help="Class ID for panel/frame in the model (default: 0)")
    
    args = parser.parse_args()
    
    manifest_path = Path(args.manifest)
    blocks_path = Path(args.blocks)
    img_dir = Path(args.img_dir) if args.img_dir else manifest_path.parent
    model_path = Path(args.model)
    out_path = Path(args.out)
    debug_dir = Path(args.debug_dir) if args.debug_dir else None
    
    print("="*60)
    print("Label Blocks - Improved Version")
    print("="*60)
    print(f"manifest: {manifest_path}")
    print(f"blocks: {blocks_path}")
    print(f"img_dir: {img_dir}")
    print(f"model: {model_path}")
    print(f"conf: {args.conf}, imgsz: {args.imgsz}, coverage_thr: {args.coverage_thr}")
    print("="*60)
    
    print(f"Loading manifest: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
        
    print(f"Loading blocks: {blocks_path}")
    blocks = load_jsonl(blocks_path)
    
    # ページごとのブロック辞書を作成
    blocks_by_page = {}
    for b in blocks:
        pn = b["page_num"]
        blocks_by_page.setdefault(pn, []).append(b)
        
    # YOLOモデルのロード（吹き出し検出）
    detector = BubbleDetector(model_path, args.device, args.conf, args.imgsz)
    
    # パネル検出器の初期化（オプション）
    panel_detector = None
    if args.panel_model:
        panel_model_path = Path(args.panel_model)
        if panel_model_path.exists():
            print(f"Loading panel detection model: {panel_model_path}")
            panel_detector = BubbleDetector(str(panel_model_path), args.device, args.panel_conf, args.imgsz)
        else:
            print(f"[WARN] Panel model not found: {panel_model_path}")
    
    labeled_blocks = []
    
    # 統計
    total_bubbles_detected = 0
    total_dialogue_matched = 0
    pages_with_no_bubbles = []
    
    # ページごとに処理
    total_pages = manifest["total_pages"]
    pages_info = {p["page_num"]: p for p in manifest["pages"]}
    
    for page_num in tqdm(range(1, total_pages + 1), desc="Processing pages"):
        page_info = pages_info.get(page_num)
        if not page_info: continue
        
        # 画像パス解決
        img_path = resolve_img_path(img_dir, page_info["img_path"])
        
        # 吹き出し検出（改善版：詳細情報を返す）
        detection_result = {"bubbles": [], "raw_count": 0, "used_count": 0}
        bubbles = []
        
        if img_path:
            detection_result = detector.detect(img_path, page_num)
            bubbles = detection_result["bubbles"]
            total_bubbles_detected += detection_result["used_count"]
            
            if detection_result["used_count"] == 0:
                pages_with_no_bubbles.append(page_num)
        else:
            print(f"[WARN] Image not found for page {page_num}: {page_info['img_path']}")
            
        # dump_bubblesオプション
        if args.dump_bubbles and debug_dir:
            bubble_json_path = debug_dir / f"bubbles_p{page_num:04d}.json"
            dump_bubbles_json(detection_result, bubble_json_path)
        
        # パネル検出（オプション）
        panels = []
        if panel_detector and img_path:
            panel_result = panel_detector.detect(img_path, page_num)
            # 指定クラスのみ抽出（例: frame=0）
            panels = [p for p in panel_result["bubbles"] if p["cls"] == args.panel_class]
            
        page_blocks = blocks_by_page.get(page_num, [])
        if not page_blocks: continue
        
        # ページ統計情報の計算
        page_stats = calc_page_stats(page_blocks)
        # bubbleがないページではSFX判定を弱める
        page_stats["has_bubbles"] = len(bubbles) > 0
        
        # 各ブロックの分類
        for block in page_blocks:
            # 1. 吹き出しマッチング（coverage_textベースに変更）
            best_coverage_text = 0.0
            best_coverage_info = None
            best_bubble = None
            
            text_bbox = block["box"]  # [x1, y1, x2, y2]
            
            for bubble in bubbles:
                coverage = detector.compute_coverage(text_bbox, bubble["bbox"])
                if coverage["coverage_text"] > best_coverage_text:
                    best_coverage_text = coverage["coverage_text"]
                    best_coverage_info = coverage
                    best_bubble = bubble
            
            # bubble情報を記録（coverage情報を追加）
            bubble_info = {
                "matched": False,
                "best_coverage_text": round(best_coverage_text, 4),
                "best_iou": best_coverage_info["iou"] if best_coverage_info else 0.0,
                "bubble_id": best_bubble["bubble_id"] if best_bubble else None,
                "bubble_bbox": best_bubble["bbox"] if best_bubble else None,
                "bubble_conf": best_bubble["conf"] if best_bubble else None
            }
            
            # Classification（coverage_textベース）
            if best_coverage_text >= args.coverage_thr:
                # 吹き出し内 = Dialogue
                block["label_hint"] = "dialogue"
                # coverage_textが高いほど自信あり
                conf = min(1.0, 0.5 + best_coverage_text * 0.5)
                block["label_confidence"] = round(conf, 2)
                block["features"] = {}
                
                bubble_info["matched"] = True
                total_dialogue_matched += 1
            else:
                # 吹き出し外 = Heuristics
                res = classify_outside(block, page_stats)
                block["label_hint"] = res["label_hint"]
                block["label_confidence"] = res["label_confidence"]
                block["features"] = res["features"]
            
            block["bubble"] = bubble_info
            
            # パネルマッチング（ブロックがどのパネルに属するか）
            panel_info = {
                "matched": False,
                "panel_id": None,
                "panel_bbox": None,
                "coverage_text": 0.0
            }
            
            if panels:
                text_bbox = block["box"]
                best_panel_coverage = 0.0
                best_panel = None
                
                for panel in panels:
                    coverage = detector.compute_coverage(text_bbox, panel["bbox"])
                    if coverage["coverage_text"] > best_panel_coverage:
                        best_panel_coverage = coverage["coverage_text"]
                        best_panel = panel
                
                if best_panel and best_panel_coverage > 0.3:  # 30%以上で所属判定
                    panel_info = {
                        "matched": True,
                        "panel_id": best_panel["bubble_id"],  # bubble_idを再利用
                        "panel_bbox": best_panel["bbox"],
                        "coverage_text": round(best_panel_coverage, 4)
                    }
            
            block["panel"] = panel_info
            
            labeled_blocks.append(block)
        
        # 前後ブロック距離情報の追加
        add_neighbor_distances(page_blocks)
            
        # デバッグ画像の生成
        if debug_dir and img_path:
            out_img_name = f"{page_num:04d}_overlay{img_path.suffix}"
            create_debug_overlay(
                img_path, 
                page_blocks, 
                bubbles, 
                debug_dir / out_img_name,
                panels=panels
            )

    # 結果サマリ
    print("="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Total pages: {total_pages}")
    print(f"Total blocks: {len(labeled_blocks)}")
    print(f"Total bubbles detected: {total_bubbles_detected}")
    print(f"Total dialogue matched: {total_dialogue_matched}")
    if pages_with_no_bubbles:
        print(f"[WARN] Pages with 0 bubbles: {pages_with_no_bubbles}")
    print("="*60)
    
    # 結果保存
    print(f"Saving labeled blocks to: {out_path}")
    save_jsonl(labeled_blocks, out_path)
    print("Done!")

if __name__ == "__main__":
    main()
