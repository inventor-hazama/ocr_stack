"""
heuristics.py
吹き出し外のブロックに対するルールベース分類ロジック（改善版）
"""
import re
import numpy as np

def classify_outside(block: dict, page_stats: dict) -> dict:
    """
    吹き出し外のブロックを分類する
    
    page_stats:
        - median_font_size
        - mean_font_size
        - has_bubbles: bool  # そのページで吹き出しが検出されたか
    
    Returns:
        {
            "label_hint": str, # sfx, caption, narration, dialogue_candidate, unknown
            "label_confidence": float,
            "features": dict
        }
    """
    text = block.get("text", "").strip()
    font_size = block.get("font_size", 0)
    
    # 特徴量の計算
    features = _calc_features(text, font_size, page_stats)
    
    # ページに吹き出しがあるかどうか（SFX判定の強さを調整）
    has_bubbles = page_stats.get("has_bubbles", True)
    
    # ルール判定
    label_hint = "unknown"
    confidence = 0.5
    
    # ========================================
    # 1. SFX判定（擬音・効果音）
    # ========================================
    # 条件: 短い かつ (フォントサイズ大 or カタカナ多 or 記号多)
    is_sfx_candidate = False
    sfx_confidence = 0.5
    
    if features["len"] <= 6:  # SFXは短い
        # カタカナ100%は強くSFX判定
        if features["katakana_ratio"] >= 1.0:
            is_sfx_candidate = True
            sfx_confidence = 0.9
        # カタカナ80%以上
        elif features["katakana_ratio"] >= 0.8:
            is_sfx_candidate = True
            sfx_confidence = 0.8
        # フォントサイズが平均より50%以上大きい
        elif features["font_size_rel"] > 1.5:
            is_sfx_candidate = True
            sfx_confidence = 0.7
        # 特定の擬音パターン（カタカナ + 長音/促音/記号のみ）
        elif re.match(r'^[ァ-ンーッ!！？・♪]+$', text):
            is_sfx_candidate = True
            sfx_confidence = 0.85
    
    # bubbleがないページではSFX判定を弱める
    # （後書きページなどで誤ってSFX判定されるのを防ぐ）
    if not has_bubbles and is_sfx_candidate:
        # カタカナ100%の場合のみSFXを維持、それ以外はnarrationに流す
        if features["katakana_ratio"] < 1.0:
            is_sfx_candidate = False
    
    if is_sfx_candidate:
        return {
            "label_hint": "sfx",
            "label_confidence": sfx_confidence,
            "features": features
        }

    # ========================================
    # 2. Caption判定（行動ラベル等）
    # ========================================
    # 条件: 短い、漢字/ひらがな主体、動作語っぽい
    is_caption_candidate = False
    
    if features["len"] <= 4:
        # 動作を表す短い漢字（投函、回想、等）
        if re.match(r'^[一-龥]{2,4}$', text):
            # 特定の動作語パターン
            if text in ["投函", "移動", "回想", "場面", "場所", "時間", "一方", "沈黙", "握手"]:
                is_caption_candidate = True
    
    if is_caption_candidate:
        return {
            "label_hint": "caption",
            "label_confidence": 0.75,
            "features": features
        }

    # ========================================
    # 3. Narration判定（地の文）
    # ========================================
    # 条件: 長い、句読点や助詞を含む
    is_narration_candidate = False
    narration_confidence = 0.6
    
    if features["len"] >= 10:
        # 句読点を含む
        if re.search(r'[。、]', text):
            is_narration_candidate = True
            narration_confidence = 0.8
        # 助詞を含む（は、が、を、に、で、と、へ、より、から、まで）
        elif re.search(r'[はがをにでとへ]', text):
            is_narration_candidate = True
            narration_confidence = 0.7
        else:
            # 長い文章は基本的にナレーション
            is_narration_candidate = True
            narration_confidence = 0.6
    elif features["len"] >= 6:
        # 中程度の長さで句読点を含む
        if re.search(r'[。、]', text):
            is_narration_candidate = True
            narration_confidence = 0.65

    if is_narration_candidate:
        return {
            "label_hint": "narration",
            "label_confidence": narration_confidence,
            "features": features
        }
    
    # ========================================
    # 4. Dialogue Candidate（吹き出し検出漏れの可能性）
    # ========================================
    # 短くて、ひらがな主体で、会話っぽいもの
    # 例: 「ここねっ」「まぁ…いっか」「あれあっ」
    is_dialogue_candidate = False
    
    if features["len"] <= 8:
        # ひらがな比率が高い短い文字列 = 台詞の可能性
        hiragana_ratio = features["kanji_hiragana_ratio"] - (len(re.findall(r'[一-龥]', text)) / max(1, features["len"]))
        if hiragana_ratio > 0.6:
            is_dialogue_candidate = True
        # 「っ」「ー」で終わる（感嘆表現が多い）
        if text.endswith(('っ', 'ー', '！', '？', '?', '!')):
            is_dialogue_candidate = True
    
    if is_dialogue_candidate:
        return {
            "label_hint": "dialogue_candidate",
            "label_confidence": 0.5,
            "features": features
        }
        
    # ========================================
    # 5. 未分類
    # ========================================
    return {
        "label_hint": "unknown",
        "label_confidence": 0.3,
        "features": features
    }


def _calc_features(text: str, font_size: float, page_stats: dict) -> dict:
    """特徴量を計算"""
    length = len(text)
    if length == 0:
        return {
            "len": 0, "font_size_rel": 0.0, "katakana_ratio": 0.0, 
            "symbol_ratio": 0.0, "kanji_hiragana_ratio": 0.0
        }
    
    # フォントサイズの相対値
    median_fs = page_stats.get("median_font_size", font_size)
    if median_fs == 0: median_fs = 1.0  # avoid div/0
    font_size_rel = font_size / median_fs
    
    # 文字種比率
    katakana = len(re.findall(r'[ァ-ンー]', text))
    hiragana = len(re.findall(r'[ぁ-ん]', text))
    kanji = len(re.findall(r'[一-龥]', text))
    symbols = len(re.findall(r'[!！\?？・。、「」♪]', text))
    
    return {
        "len": int(length),
        "font_size_rel": float(round(font_size_rel, 2)),
        "katakana_ratio": float(round(katakana / length, 2)),
        "symbol_ratio": float(round(symbols / length, 2)),
        "kanji_hiragana_ratio": float(round((kanji + hiragana) / length, 2))
    }

def calc_page_stats(blocks: list) -> dict:
    """ページの統計情報を計算"""
    if not blocks:
        return {"median_font_size": 0.0, "mean_font_size": 0.0, "has_bubbles": False}
        
    font_sizes = [b.get("font_size", 0) for b in blocks]
    return {
        "median_font_size": float(np.median(font_sizes)),
        "mean_font_size": float(np.mean(font_sizes)),
        "has_bubbles": False  # label_blocks.pyで設定される
    }
