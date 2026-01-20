"""
detector.py
YOLOv8による吹き出し検出ラッパー（改善版）
"""
from pathlib import Path
from ultralytics import YOLO
import numpy as np
import json

class BubbleDetector:
    def __init__(self, model_path: str, device: str = "0", conf_thr: float = 0.25, imgsz: int = 1024):
        self.model_path = model_path
        self.device = device
        self.conf_thr = conf_thr
        self.imgsz = imgsz
        self.model = None
        
        self._load_model()
        
    def _load_model(self):
        path = Path(self.model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        
        print(f"Loading YOLOv8 model from {path}...")
        print(f"  conf_thr: {self.conf_thr}, imgsz: {self.imgsz}, device: {self.device}")
        self.model = YOLO(str(path))
        
    def detect(self, img_path: Path, page_num: int = 0) -> dict:
        """
        画像から吹き出しを検出する
        
        Returns:
            {
                "bubbles": [...],
                "raw_count": int,  # フィルタ前の検出数
                "used_count": int, # フィルタ後の検出数
                "classes": [...],  # 検出されたクラスID一覧
                "confs": [...],    # 検出された確信度一覧
                "img_path": str,
                "page_num": int
            }
        """
        result_info = {
            "bubbles": [],
            "raw_count": 0,
            "used_count": 0,
            "classes": [],
            "confs": [],
            "img_path": str(img_path),
            "page_num": page_num
        }
        
        # img_pathが存在するか確認
        if not img_path.exists():
            print(f"[WARN] Image not found for detection: {img_path}")
            return result_info
            
        # 推論（imgsz指定を追加）
        results = self.model.predict(
            source=str(img_path),
            device=self.device,
            conf=self.conf_thr,
            imgsz=self.imgsz,
            verbose=False
        )
        
        if not results:
            print(f"[WARN] Page {page_num}: No results from YOLO inference")
            return result_info
            
        result = results[0]
        boxes = result.boxes
        
        result_info["raw_count"] = len(boxes)
        
        bubbles = []
        all_classes = []
        all_confs = []
        
        for i, box in enumerate(boxes):
            # xyxy形式で取得
            xyxy = box.xyxy[0].cpu().numpy().tolist()
            conf = float(box.conf[0].cpu().numpy())
            cls = int(box.cls[0].cpu().numpy())
            
            all_classes.append(cls)
            all_confs.append(round(conf, 3))
            
            # 全クラスをbubbleとして扱う（専用モデル前提）
            # 必要に応じてクラスフィルタを追加可能
            
            bubbles.append({
                "bubble_id": i,
                "bbox": [int(v) for v in xyxy],
                "conf": round(conf, 3),
                "cls": cls
            })
        
        result_info["bubbles"] = bubbles
        result_info["used_count"] = len(bubbles)
        result_info["classes"] = all_classes[:10]  # 最初の10件
        result_info["confs"] = all_confs[:10]
        
        # ログ出力
        if len(bubbles) == 0:
            print(f"[WARN] Page {page_num}: 0 bubbles detected! (raw_count={result_info['raw_count']}, img={img_path.name})")
        else:
            print(f"[INFO] Page {page_num}: {len(bubbles)} bubbles detected (classes={all_classes[:5]}, confs={all_confs[:5]})")
            
        return result_info

    def compute_iou(self, box1, box2) -> float:
        """IoUを計算"""
        intersection = self._compute_intersection(box1, box2)
        area1 = self._compute_area(box1)
        area2 = self._compute_area(box2)
        union = area1 + area2 - intersection
        
        if union <= 0:
            return 0.0
        return intersection / union
    
    def compute_coverage(self, text_box, bubble_box) -> dict:
        """
        テキストbboxと吹き出しbboxのカバレッジを計算
        
        Returns:
            {
                "coverage_text": float,   # テキストbboxがどれだけ吹き出しに覆われているか
                "coverage_bubble": float, # 吹き出しbboxのうちどれだけがテキストで占められているか
                "intersection": float,
                "iou": float
            }
        """
        intersection = self._compute_intersection(text_box, bubble_box)
        area_text = self._compute_area(text_box)
        area_bubble = self._compute_area(bubble_box)
        
        coverage_text = intersection / area_text if area_text > 0 else 0.0
        coverage_bubble = intersection / area_bubble if area_bubble > 0 else 0.0
        
        union = area_text + area_bubble - intersection
        iou = intersection / union if union > 0 else 0.0
        
        return {
            "coverage_text": round(coverage_text, 4),
            "coverage_bubble": round(coverage_bubble, 4),
            "intersection": intersection,
            "iou": round(iou, 4)
        }
    
    def _compute_intersection(self, box1, box2) -> float:
        """交差領域の面積を計算"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        return max(0, x2 - x1) * max(0, y2 - y1)
    
    def _compute_area(self, box) -> float:
        """ボックスの面積を計算"""
        return max(0, box[2] - box[0]) * max(0, box[3] - box[1])

def dump_bubbles_json(bubbles_info: dict, out_path: Path):
    """吹き出し検出結果をJSONファイルに出力"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(bubbles_info, f, indent=2, ensure_ascii=False)
