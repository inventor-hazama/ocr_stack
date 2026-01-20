"""
transcribe_labeled_jsonl.py
ラベル付きblocks.jsonlからテキストを書き起こす
"""
import argparse
import orjson
from pathlib import Path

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

    # ページ順にソート
    sorted_page_nums = sorted(pages.keys())

    output_lines = []
    
    output_lines.append(f"# Transcription: {args.input_path.parent.parent.name}")
    output_lines.append(f"Source: {args.input_path.name}")
    output_lines.append("-" * 40)

    for pn in sorted_page_nums:
        page_blocks = pages[pn]
        # block_idx順にソート
        page_blocks.sort(key=lambda x: x["block_idx"])

        output_lines.append(f"\n## Page {pn}")
        
        for block in page_blocks:
            text = block.get("text", "").replace("\n", " ") # 改行は除去して1行に
            label = block.get("label_hint", "unknown")
            
            # ラベルごとのフォーマット
            if label in ["dialogue", "dialogue_candidate"]:
                line = f"「{text}」"
            elif label == "narration":
                line = f"{text}"
            elif label == "sfx":
                line = f"（音：{text}）"
            elif label == "caption":
                line = f"（{text}）"
            else:
                line = f"{text}"
            
            output_lines.append(line)

    content = "\n".join(output_lines)
    
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"Saved transcription to {args.out}")
    else:
        print(content)

if __name__ == "__main__":
    main()
