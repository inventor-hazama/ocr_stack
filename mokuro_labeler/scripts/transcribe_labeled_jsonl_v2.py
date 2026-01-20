"""
transcribe_labeled_jsonl_v2.py
ラベル付きblocks.jsonlからテキストを書き起こす（改善版）
- 読み順の補正（右→左、上→下）
- OCR誤字の簡易修正
"""
import argparse
import orjson
from pathlib import Path
import re

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if not args.input_path.exists():
        print(f"Error: {args.input_path} not found")
        return

    # 読み込み
    with open(args.input_path, "rb") as f:
        blocks = [orjson.loads(line) for line in f]

    # ページごとに整理
    pages = {}
    for block in blocks:
        pn = block["page_num"]
        pages.setdefault(pn, []).append(block)

    sorted_page_nums = sorted(pages.keys())

    output_lines = []
    
    # Header
    output_lines.append(f"# Transcription (Corrected): {args.input_path.parent.parent.name}")
    output_lines.append(f"Source: {args.input_path.name}")
    output_lines.append("-" * 40)

    for pn in sorted_page_nums:
        page_blocks = pages[pn]
        
        # ---------------------------------------------------------
        # 1. 読み順ソート (Manga Reading Order)
        # ---------------------------------------------------------
        # 基本戦略: ページを縦のカラム（短冊）に分けて、右のカラムから処理する。
        # カラム内では上から下に処理する。
        
        # まず右端(x2)で降順ソートしておく
        page_blocks.sort(key=lambda b: b["box"][2], reverse=True)
        
        # 簡易カラム分割
        # x座標の中心(cx)を使って、近いものをグループ化
        columns = []
        current_col = []
        
        # x座標で大まかにクラスタリングするための閾値（ページ幅の1/10程度？）
        # ここでは動的に決定せず固定値（例えば50px）で判定してみる
        # が、もっと単純に: 「右にあるブロック優先、ただしY座標が重なっているなら...」と複雑になるので、
        # 重み付けソートを採用する。
        # Score = -1.0 * (right_x) + 0.05 * (top_y) 
        # 右にある(x大)ほどスコア小(=先)。下にある(y大)ほどスコア大(=後)。
        # しかし段組みの場合、左上のコマは右下のコマより後。
        # つまりYのペナルティよりXのボーナスを大きくする。
        
        # 座標変換: 右上を原点(0,0)とし、左下に向かって増える座標系を考える
        # Manga Order: Nodes are visited in topological order.
        # Simple heuristic: Split into primary columns.
        
        # 今回は単純な「再帰的XYカット」の代用として、重み付けソートを使用
        # 通常の漫画: 右上 -> 右下 -> 左上 -> 左下
        # 以下のキーでソート:
        # 1. 大まかなXエリア (ページを右、中、左に分割 1000px幅なら300pxごととか)
        # 2. Y座標
        
        def sort_key(b):
            box = b["box"]
            cx = (box[0] + box[2]) / 2
            cy = (box[1] + box[3]) / 2
            
            # X座標を「バンド」に量子化 (例: 150px単位)
            # 右側からバンドIDを振る (0, 1, 2...)
            # xが大きい(右)ほどバンドIDは小さい
            # ページ幅がわからないので、絶対座標で量子化
            x_band_width = 200 # 一般的な同人誌サイズ想定
            x_band = int(cx / x_band_width)
            
            # ソート順: バンドID(降順) -> Y座標(昇順)
            # x_bandが大きい(=右)ほど先に読む
            return (-x_band, cy)

        page_blocks.sort(key=sort_key)
        
        output_lines.append(f"\n## Page {pn}")
        
        for block in page_blocks:
            text = block.get("text", "").replace("\n", "")
            label = block.get("label_hint", "unknown")
            
            # ---------------------------------------------------------
            # 2. テキスト修正・補完 (Simple Fixes)
            # ---------------------------------------------------------
            
            # ゴミ除去
            if len(text) < 2 and re.match(r'^[a-zA-Z0-9]$', text):
                continue # 1文字の英数字ごみは無視
            if "ｌａｍｉｎｅ" in text: continue # 謎のocrゴミ除去
            if "rｅｓｐｅｃｔ" in text: continue
            
            # 誤字修正マップ
            corrections = {
                "リァ充": "リア充",
                "ハジいて": "ハジけて",
                "いって": "いっても",
                "置いや": "いや",
                "置それに": "それに",
                "園でも": "それにしても", # 文脈推測
                "こそう": "そう",
                "量もし": "もし",
                "ッタルック": "ルックス",
                "はがないい": "はがない",
                "理科": "理科", # そのまま
                "小鳩一幸村": "小鳩→幸村",
                "シケイト": "＞ケイト",
                "失輩": "先輩",
                "学性": "学生",
            }
            
            for wrong, right in corrections.items():
                if wrong in text:
                    text = text.replace(wrong, right)

            # ノイズ除去
            text = re.sub(r'[．\.]{2,}', '...', text) # リーダー罫の正規化
            
            # ラベルごとのフォーマット
            line = text
            if label in ["dialogue", "dialogue_candidate"]:
                line = f"「{text}」"
            elif label == "sfx":
                line = f"（音：{text}）"
            elif label == "caption":
                line = f"（{text}）"
            elif label == "narration":
                line = f"{text}"
             
            # 空行は出さない
            if not line.strip(): continue
                
            output_lines.append(line)

    content = "\n".join(output_lines)
    
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"Saved corrected transcription to {args.out}")
    else:
        print(content)

if __name__ == "__main__":
    main()
