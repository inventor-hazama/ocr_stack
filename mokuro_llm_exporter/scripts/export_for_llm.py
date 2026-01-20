#!/usr/bin/env python
"""
export_for_llm.py (v2)
トークン数削減のための最適化版
- Panel→Block→Line の3層ソート
- SFX/caption を本文から分離
- 近接ブロックの統合
- 最小限の出力フォーマット
"""
import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path


# ============================================================
# Step 0: 前処理
# ============================================================
def normalize_block(block: dict) -> dict:
    """ブロックを正規化し、中心座標・幅・高さを追加"""
    box = block.get("box", [0, 0, 0, 0])
    x1, y1, x2, y2 = box
    
    block["cx"] = (x1 + x2) / 2
    block["cy"] = (y1 + y2) / 2
    block["w"] = x2 - x1
    block["h"] = y2 - y1
    block["x1"], block["y1"], block["x2"], block["y2"] = x1, y1, x2, y2
    
    return block


def is_noise(text: str) -> bool:
    """ノイズ判定（空、記号のみ、1文字のみ）"""
    if not text or not text.strip():
        return True
    
    # 記号のみかチェック
    cleaned = re.sub(r'[\s\u3000．。、，！？!?・…―ー\-～~「」『』【】（）()〈〉《》""'']+', '', text)
    if not cleaned:
        return True
    
    # 1文字のみ（ただしひらがな/カタカナ/漢字の1文字は許容することもあるが、厳しめにする）
    if len(cleaned) <= 1:
        return True
    
    return False


def is_sfx_or_caption(block: dict) -> bool:
    """SFX/caption判定"""
    label = block.get("label_hint", "")
    return label in ("sfx", "caption", "sfx_candidate")


def calc_iou(box_a: list, box_b: list) -> float:
    """2つのbboxのIoU（Intersection over Union）を計算"""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    
    if x2 <= x1 or y2 <= y1:
        return 0.0
    
    inter = (x2 - x1) * (y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    
    return inter / union if union > 0 else 0.0


def calc_containment(box_a: list, box_b: list) -> float:
    """box_aがbox_bにどれだけ含まれているか（Intersection / min(area_a, area_b)）"""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    
    if x2 <= x1 or y2 <= y1:
        return 0.0
    
    inter = (x2 - x1) * (y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    min_area = min(area_a, area_b)
    
    return inter / min_area if min_area > 0 else 0.0


def text_similarity(text_a: str, text_b: str) -> float:
    """テキスト類似度（部分文字列 or Jaccard）"""
    a = text_a.replace("\n", "").replace(" ", "").strip()
    b = text_b.replace("\n", "").replace(" ", "").strip()
    
    if not a or not b:
        return 0.0
    
    # 一方が他方の部分文字列
    if a in b or b in a:
        return 1.0
    
    # Jaccard similarity（文字単位）
    set_a = set(a)
    set_b = set(b)
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    
    return intersection / union if union > 0 else 0.0


def remove_duplicates(blocks: list[dict], iou_thr: float = 0.5, containment_thr: float = 0.8, text_sim_thr: float = 0.7) -> list[dict]:
    """
    重複ブロックを除去
    条件: 高いIoU OR 高い包含率 AND テキスト類似度が高い
    より信頼度の高いブロックを残す
    """
    if len(blocks) <= 1:
        return blocks
    
    # 信頼度でソート（高い順）
    sorted_blocks = sorted(blocks, key=lambda b: -b.get("label_confidence", 0.5))
    
    keep = []
    removed_indices = set()
    
    for i, block_a in enumerate(sorted_blocks):
        if i in removed_indices:
            continue
        
        keep.append(block_a)
        box_a = block_a.get("box", [0, 0, 0, 0])
        text_a = block_a.get("text", "")
        
        # 後続のブロックと比較
        for j in range(i + 1, len(sorted_blocks)):
            if j in removed_indices:
                continue
            
            block_b = sorted_blocks[j]
            box_b = block_b.get("box", [0, 0, 0, 0])
            text_b = block_b.get("text", "")
            
            # 空間的重複チェック
            iou = calc_iou(box_a, box_b)
            containment = calc_containment(box_a, box_b)
            
            spatial_overlap = iou > iou_thr or containment > containment_thr
            
            if spatial_overlap:
                # テキスト類似度チェック
                text_sim = text_similarity(text_a, text_b)
                if text_sim > text_sim_thr:
                    # 重複と判定、block_bを除去
                    removed_indices.add(j)
    
    return keep


def preprocess_blocks(blocks: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """
    ブロックを前処理し、3つのリストに分類
    Returns: (main_blocks, sfx_blocks, noise_blocks)
    """
    main_blocks = []
    sfx_blocks = []
    noise_blocks = []
    
    for block in blocks:
        block = normalize_block(block)
        text = block.get("text", "")
        
        if is_noise(text):
            noise_blocks.append(block)
        elif is_sfx_or_caption(block):
            sfx_blocks.append(block)
        else:
            main_blocks.append(block)
    
    # 重複除去
    main_blocks = remove_duplicates(main_blocks)
    sfx_blocks = remove_duplicates(sfx_blocks)
    
    return main_blocks, sfx_blocks, noise_blocks


# ============================================================
# Step 1: パネル順を確定する
# ============================================================
def cluster_by_value(items: list, key_func, gap_threshold: float) -> list[list]:
    """値でクラスタリング（1次元）"""
    if not items:
        return []
    
    sorted_items = sorted(items, key=key_func)
    clusters = [[sorted_items[0]]]
    
    for item in sorted_items[1:]:
        prev_val = key_func(clusters[-1][-1])
        curr_val = key_func(item)
        
        if abs(curr_val - prev_val) <= gap_threshold:
            clusters[-1].append(item)
        else:
            clusters.append([item])
    
    return clusters


def get_panel_bbox(blocks: list[dict]) -> tuple[float, float, float, float]:
    """パネル内ブロックの外接矩形を取得"""
    if not blocks:
        return (0, 0, 0, 0)
    
    x1 = min(b["x1"] for b in blocks)
    y1 = min(b["y1"] for b in blocks)
    x2 = max(b["x2"] for b in blocks)
    y2 = max(b["y2"] for b in blocks)
    
    return (x1, y1, x2, y2)


def order_panels(panels: dict[int, list[dict]], page_height: float) -> list[tuple[int, list[dict]]]:
    """
    パネルを読み順でソート
    - 行クラスタリング（y方向）
    - 行内は右→左（x降順）
    - 行は上→下（y昇順）
    """
    if not panels:
        return []
    
    # パネルごとの代表点を計算
    panel_info = []
    for panel_id, blocks in panels.items():
        x1, y1, x2, y2 = get_panel_bbox(blocks)
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        h = y2 - y1
        panel_info.append({
            "panel_id": panel_id,
            "blocks": blocks,
            "cx": cx,
            "cy": cy,
            "h": h,
            "y1": y1
        })
    
    # 行の分割しきい値
    heights = [p["h"] for p in panel_info if p["h"] > 0]
    if heights:
        row_gap = statistics.median(heights) * 0.7
    else:
        row_gap = page_height * 0.15
    
    # 行クラスタリング
    rows = cluster_by_value(panel_info, lambda p: p["cy"], row_gap)
    
    # 行を上→下でソート
    rows.sort(key=lambda row: min(p["y1"] for p in row))
    
    # 各行内を右→左でソート
    ordered = []
    for row in rows:
        row.sort(key=lambda p: -p["cx"])  # 右が先（cx降順）
        for p in row:
            ordered.append((p["panel_id"], p["blocks"]))
    
    return ordered


# ============================================================
# Step 2: パネル内のブロック順を確定する
# ============================================================
def order_blocks_in_panel(blocks: list[dict]) -> list[dict]:
    """
    パネル内ブロックを読み順でソート
    - 列クラスタリング（x方向）
    - 列内は上→下（cy昇順）
    - 列は右→左（cx降順）
    """
    if not blocks:
        return []
    
    # 列の分割しきい値
    widths = [b["w"] for b in blocks if b["w"] > 0]
    if widths:
        col_gap = statistics.median(widths) * 0.9
    else:
        col_gap = 50  # デフォルト
    
    # 列クラスタリング
    cols = cluster_by_value(blocks, lambda b: b["cx"], col_gap)
    
    # 列を右→左でソート
    cols.sort(key=lambda col: -statistics.mean(b["cx"] for b in col))
    
    # 各列内を上→下でソート
    ordered = []
    for col in cols:
        col.sort(key=lambda b: b["cy"])
        ordered.extend(col)
    
    return ordered


# ============================================================
# Step 4: 連続ブロックの統合
# ============================================================
def merge_close_blocks(blocks: list[dict], page_short_side: float) -> list[dict]:
    """
    近接する同種ブロックを統合
    条件: 同一panel_id, 近距離, 同じlabel_hint
    """
    if not blocks:
        return []
    
    d_thr = page_short_side * 0.03  # ページ短辺の3%
    
    merged = []
    current = None
    
    for block in blocks:
        if current is None:
            current = block.copy()
            current["texts"] = [block.get("text", "")]
            continue
        
        # 統合条件チェック
        same_panel = block.get("panel", {}).get("panel_id") == current.get("panel", {}).get("panel_id")
        
        # 距離計算
        dx = block["cx"] - current["cx"]
        dy = block["cy"] - current["cy"]
        dist = (dx**2 + dy**2) ** 0.5
        close_enough = dist < d_thr
        
        # ラベル一致
        same_label = block.get("label_hint", "") == current.get("label_hint", "")
        
        if same_panel and close_enough and same_label:
            # 統合
            current["texts"].append(block.get("text", ""))
            # bbox更新
            current["x2"] = max(current["x2"], block["x2"])
            current["y2"] = max(current["y2"], block["y2"])
            current["cx"] = (current["x1"] + current["x2"]) / 2
            current["cy"] = (current["y1"] + current["y2"]) / 2
        else:
            # 現在のブロックを確定
            merged.append(current)
            current = block.copy()
            current["texts"] = [block.get("text", "")]
    
    if current:
        merged.append(current)
    
    return merged


def join_texts(texts: list[str]) -> str:
    """テキストを結合（句読点で調整）"""
    result = []
    for t in texts:
        t = t.strip().replace("\n", "")
        if not t:
            continue
        result.append(t)
    return "｜".join(result)


# ============================================================
# 出力生成
# ============================================================
def format_output(pages_data: dict, page_sizes: dict) -> str:
    """最終出力フォーマットを生成"""
    lines = []
    
    for page_num in sorted(pages_data.keys()):
        page_blocks = pages_data[page_num]
        page_size = page_sizes.get(page_num, (1000, 1500))
        page_short_side = min(page_size)
        page_height = page_size[1]
        
        # 前処理
        main_blocks, sfx_blocks, _ = preprocess_blocks(page_blocks)
        
        # パネルごとにグループ化
        panels = defaultdict(list)
        no_panel = []
        
        for block in main_blocks:
            panel_info = block.get("panel", {})
            if panel_info.get("matched"):
                panel_id = panel_info.get("panel_id", 0)
                panels[panel_id].append(block)
            else:
                no_panel.append(block)
        
        # パネル順序確定
        ordered_panels = order_panels(dict(panels), page_height)
        
        # パネルなしブロックも処理
        if no_panel:
            ordered_panels.insert(0, (-1, no_panel))
        
        page_lines = []
        
        # 各パネルを処理
        for panel_idx, (panel_id, panel_blocks) in enumerate(ordered_panels):
            # パネル内ブロック順序確定
            ordered_blocks = order_blocks_in_panel(panel_blocks)
            
            # 統合
            merged_blocks = merge_close_blocks(ordered_blocks, page_short_side)
            
            # テキスト結合
            texts = []
            for block in merged_blocks:
                if "texts" in block:
                    t = join_texts(block["texts"])
                else:
                    t = block.get("text", "").strip().replace("\n", "")
                if t:
                    texts.append(t)
            
            if texts:
                if panel_id >= 0:
                    panel_label = f"P{page_num:02d}#PANEL{panel_idx:02d}"
                else:
                    panel_label = f"P{page_num:02d}#BG"
                
                page_lines.append(f"{panel_label}: {'｜'.join(texts)}")
        
        # SFX処理
        if sfx_blocks:
            sfx_texts = [b.get("text", "").strip().replace("\n", "") for b in sfx_blocks]
            sfx_texts = [t for t in sfx_texts if t and not is_noise(t)]
            if sfx_texts:
                page_lines.append(f"P{page_num:02d}#SFX: {', '.join(sfx_texts)}")
        
        if page_lines:
            lines.extend(page_lines)
            lines.append("")  # ページ区切り
    
    return "\n".join(lines)


# ============================================================
# メイン
# ============================================================
def load_jsonl(path: Path) -> list[dict]:
    """JSONLファイルを読み込み"""
    blocks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                blocks.append(json.loads(line))
    return blocks


def main():
    parser = argparse.ArgumentParser(description="Export labeled blocks to LLM-optimized format")
    parser.add_argument("input", help="Input blocks_labeled.jsonl path")
    parser.add_argument("output", help="Output markdown path")
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_path = Path(args.output)
    
    # 読み込み
    blocks = load_jsonl(input_path)
    
    # ページごとにグループ化
    pages_data = defaultdict(list)
    page_sizes = {}
    
    for block in blocks:
        page_num = block.get("page_num", 1)
        pages_data[page_num].append(block)
        
        # ページサイズ推定（最大bbox から）
        box = block.get("box", [0, 0, 0, 0])
        if page_num not in page_sizes:
            page_sizes[page_num] = (box[2], box[3])
        else:
            page_sizes[page_num] = (
                max(page_sizes[page_num][0], box[2]),
                max(page_sizes[page_num][1], box[3])
            )
    
    # 出力生成
    output_text = format_output(dict(pages_data), page_sizes)
    
    # 保存
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(output_text)
    
    print(f"Exported to {output_path}")


if __name__ == "__main__":
    main()
