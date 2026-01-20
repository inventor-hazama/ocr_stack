"""
transcribe_labeled_jsonl_v3.py
マンガの読み順（Layout Analysis）をRecursive XY Cutアルゴリズムで実装し、
自然な会話順序での書き起こしを行う。
"""
import argparse
import orjson
from pathlib import Path
import re
import math

class Block:
    def __init__(self, data):
        self.data = data
        self.box = data["box"] # [x1, y1, x2, y2]
        self.x1, self.y1, self.x2, self.y2 = self.box
        self.cx = (self.x1 + self.x2) / 2
        self.cy = (self.y1 + self.y2) / 2
        self.area = (self.x2 - self.x1) * (self.y2 - self.y1)

    def __repr__(self):
        return f"Block({self.data.get('text', '')[:10]})"

def has_overlap(interval_a, interval_b):
    """1次元区間 [s1, e1], [s2, e2] が重なるか（隙間がないか）"""
    return max(interval_a[0], interval_b[0]) < min(interval_a[1], interval_b[1])

def get_projection_profile(blocks, axis='y'):
    """
    指定軸への射影プロファイル（区間のリスト）を作成し、
    空白部分（分割点）を検出してグループ化する。
    
    axis='y': Y軸に投影（水平分割線を探す） -> 上下の段に分ける
    axis='x': X軸に投影（垂直分割線を探す） -> 左右のコマに分ける
    """
    if not blocks:
        return []

    # 座標の抽出
    intervals = []
    for b in blocks:
        if axis == 'y':
            intervals.append((b.y1, b.y2, b))
        else:
            intervals.append((b.x1, b.x2, b))
    
    # 座標順にソート
    intervals.sort(key=lambda x: x[0])
    
    # 区間の結合（重なり合う区間をマージしてグループ化）
    groups = []
    if not intervals:
        return []
        
    current_group_min = intervals[0][0]
    current_group_max = intervals[0][1]
    current_group_blocks = [intervals[0][2]]
    
    for start, end, block in intervals[1:]:
        # 少しのマージン（例えば 10px）を許容して重なり判定
        margin = 15
        if start < current_group_max + margin:
            # 重なっている（または近い） -> グループ拡張
            current_group_max = max(current_group_max, end)
            current_group_blocks.append(block)
        else:
            # 離れている -> 新しいグループ
            groups.append(current_group_blocks)
            current_group_min = start
            current_group_max = end
            current_group_blocks = [block]
    
    groups.append(current_group_blocks)
    return groups

def recursive_xy_cut(blocks, depth=0):
    """
    再帰的にブロック群を分割して並び替える
    """
    if not blocks:
        return []
    if len(blocks) == 1:
        return blocks

    # 1. まずY軸（水平分割）を試みる -> 上から下へ
    y_groups = get_projection_profile(blocks, axis='y')
    
    if len(y_groups) > 1:
        # 分割できた場合、各グループ（段）を上から順に処理
        # y_groupsは既にY座標順になっているはず
        sorted_blocks = []
        for group in y_groups:
            sorted_blocks.extend(recursive_xy_cut(group, depth + 1))
        return sorted_blocks

    # 2. 次にX軸（垂直分割）を試みる -> **右から左へ**
    x_groups = get_projection_profile(blocks, axis='x')
    
    if len(x_groups) > 1:
        # 分割できた場合、各グループ（列）を**右から順**に処理
        # x_groupsはX座標順（左から右）になっているので、逆順にする
        sorted_blocks = []
        for group in reversed(x_groups):
            sorted_blocks.extend(recursive_xy_cut(group, depth + 1))
        return sorted_blocks

    # 3. これ以上分割できない場合（最小単位のコマなど）
    # コマ内では「右上 -> 左下」が基本
    # 重み付けソート: Y（上）とX（右）を考慮
    # 通常の文章は縦書きなら「右から左」、横書きなら「上から下」だが
    # 漫画のフキダシ配置は、高い位置にあるものが先か、右にあるものが先かケースバイケース
    # ここでは「右にあるもの優先、ただしYの差が大きいなら上が優先」というロジックにする？
    # いや、単純に「右上から」で良い場合が多い。
    # Sort Key: (Y - X) みたいな斜めの走査線
    # マンガの視線移動: 右上 -> 左下
    # Key: (-x + y * 2) ? Yの重みを大きくすると行優先。
    # 一般的には: 上にあるものが先。同じ高さなら右にあるものが先。
    blocks.sort(key=lambda b: (b.y1 // 30, -b.x1)) # Yを少し荒く量子化して行判定、行内は右から
    return blocks

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if not args.input_path.exists():
        print(f"Error: {args.input_path} not found")
        return

    with open(args.input_path, "rb") as f:
        raw_blocks = [orjson.loads(line) for line in f]

    pages = {}
    for rb in raw_blocks:
        pn = rb.get("page_num", 0)
        pages.setdefault(pn, []).append(Block(rb))

    sorted_page_nums = sorted(pages.keys())

    output_lines = []
    output_lines.append(f"# Transcription (v3 - Layout Analysis): {args.input_path.parent.parent.name}")
    output_lines.append("-" * 40)

    for pn in sorted_page_nums:
        page_objects = pages[pn]
        
        # --- Layout Analysis (R-XY Cut) ---
        sorted_objects = recursive_xy_cut(page_objects)
        
        output_lines.append(f"\n## Page {pn}")
        
        for obj in sorted_objects:
            block = obj.data
            text = block.get("text", "").replace("\n", "")
            label = block.get("label_hint", "unknown")
            
            # 簡易フィルタ
            if len(text) < 2 and re.match(r'^[a-zA-Z0-9]$', text): continue
            
            # 誤字修正（前回と同じ辞書）
            corrections = {
                "リァ充": "リア充", "ハジいて": "ハジけて", "いって": "いっても",
                "置いや": "いや", "置それに": "それに", "園でも": "それにしても",
                "こそう": "そう", "量もし": "もし", "ッタルック": "ルックス",
                "はがないい": "はがない", "シケイト": "＞ケイト", "失輩": "先輩",
                "小鳩一幸村": "小鳩→幸村"
            }
            for w, r in corrections.items():
                text = text.replace(w, r)
            text = re.sub(r'[．\.]{2,}', '...', text)

            line = text
            if label in ["dialogue", "dialogue_candidate"]:
                line = f"「{text}」"
            elif label == "sfx":
                line = f"（音：{text}）"
            elif label == "caption":
                line = f"（{text}）"
            elif label == "narration":
                line = f"{text}"
            
            if not line.strip(): continue
            output_lines.append(line)

    content = "\n".join(output_lines)
    
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"Saved v3 transcription to {args.out}")
    else:
        print(content)

if __name__ == "__main__":
    main()
