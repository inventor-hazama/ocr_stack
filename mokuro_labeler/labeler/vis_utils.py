"""
vis_utils.py
デバッグ用オーバーレイ画像の生成
"""
import cv2
import numpy as np
from pathlib import Path

def create_debug_overlay(
    img_path: Path, 
    blocks: list[dict], 
    bubbles: list[dict], 
    out_path: Path,
    panels: list[dict] = None
) -> None:
    """
    画像に検出結果を描画して保存
    blocks: ラベル付与済みのブロックリスト
    bubbles: 検出された吹き出しリスト
    panels: 検出されたコマ（パネル）リスト（オプション）
    """
    if not img_path.exists():
        return

    # 日本語ファイル名対応のため numpy 経由で読み込み
    try:
        n = np.fromfile(str(img_path), np.uint8)
        img = cv2.imdecode(n, cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"Error loading image {img_path}: {e}")
        return

    if img is None:
        return

    # 0. パネル（コマ）を描画（緑の太線）
    if panels:
        for panel in panels:
            box = panel["bbox"]
            x1, y1, x2, y2 = [int(v) for v in box]
            conf = panel.get("conf", 0.0)
            
            # 緑の太線（太さ4）でコマ境界を描画
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 4)
            cv2.putText(img, f"Panel {panel['bubble_id']} {conf:.2f}", (x1+5, y1+20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)

    # 1. 吹き出しを描画（青）
    for bubble in bubbles:
        box = bubble["bbox"]
        x1, y1, x2, y2 = [int(v) for v in box]
        conf = bubble.get("conf", 0.0)
        
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(img, f"Bubble {bubble['bubble_id']} {conf:.2f}", (x1, y1-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    # 2. テキストブロックを描画（ラベルごとに色分け）
    for block in blocks:
        box = block["box"]
        x1, y1, x2, y2 = [int(v) for v in box]
        
        label = block.get("label_hint", "unknown")
        conf = block.get("label_confidence", 0.0)
        block_id = block.get("block_id", "")[-3:] # 下3桁のみ
        
        # ラベルによって色を変える
        color = (0, 0, 255) # 赤 (Unknown)
        if label == "dialogue": color = (0, 255, 0) # 緑
        elif label == "dialogue_candidate": color = (0, 200, 100) # 薄緑
        elif label == "sfx": color = (0, 255, 255) # 黄
        elif label == "caption": color = (255, 0, 255) # マゼンタ
        elif label == "narration": color = (255, 255, 0) # シアン
        
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        # テキスト情報
        info_text = f"{block_id}:{label} {conf:.2f}"
        cv2.putText(img, info_text, (x1, y2+15), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        # 吹き出しマッチ情報
        bubble_info = block.get("bubble", {})
        if bubble_info and bubble_info.get("matched"):
            b_id = bubble_info.get("bubble_id")
            iou = bubble_info.get("best_iou", 0)
            cv2.putText(img, f"-> B{b_id} (IoU {iou:.2f})", (x1, y2+30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    # 保存（日本語パス対応）
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix
    _, buf = cv2.imencode(ext, img)
    with open(out_path, "wb") as f:
        buf.tofile(f)
