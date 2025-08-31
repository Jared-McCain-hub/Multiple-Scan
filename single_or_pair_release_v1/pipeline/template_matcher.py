from __future__ import annotations

import os
import json
import re
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from difflib import SequenceMatcher
from .ocr_paddle import PaddleOCREngine


class TemplateMatcher:
    """在扫描后阶段，基于标题区域 OCR 文本与模板名称进行模糊匹配。

    用法：
      matcher = TemplateMatcher()
      best_path, score = matcher.select_best_template(image_path, templates_dir, threshold=0.8)

    说明：
      - 仅使用 PaddleOCR 进行文字识别（需安装 paddleocr/paddlepaddle）
      - 模板名称优先从 JSON 的 meta/name/templateName 读取，否则退化为文件名
      - 标题区域：优先使用固定坐标（业务指定），否则可扩展为模板标注框
    """

    def __init__(self, ocr_engine: Optional[PaddleOCREngine] = None) -> None:
        # 复用全局 PaddleOCR 引擎；若未提供则内部初始化
        self._paddle_ocr: Optional[PaddleOCREngine] = ocr_engine

    def select_best_template(
        self,
        image_path: str,
        templates_dir: str,
        threshold: float = 0.8,
    ) -> Tuple[Optional[str], float]:
        if not os.path.isdir(templates_dir):
            raise NotADirectoryError(f"模板目录不存在: {templates_dir}")

        from units.simple_crop_resize import imread_unicode
        image = imread_unicode(image_path)
        if image is None:
            raise FileNotFoundError(f"无法读取图片: {image_path}")

        best_path: Optional[str] = None
        best_score: float = 0.0
        ocr_results = []

        # 遍历所有模板，尝试多种策略进行匹配
        for filename in os.listdir(templates_dir):
            if not filename.lower().endswith('.json'):
                continue
            json_path = os.path.join(templates_dir, filename)
            
            # 固定区域提取标题文本
            ocr_text = self._extract_title_text(image, json_path)
            template_name = self._load_template_name(json_path)
            
            # 计算相似度；若OCR为空，则使用图像相似度作为备选
            if not ocr_text:
                print(f"  ❌ {filename} 标题区域OCR失败，尝试图像相似度")
                score = self._image_similarity_score(image, json_path)
            else:
                score = self._fuzzy_ratio(ocr_text, template_name)
            
            ocr_results.append(f"📋 {filename}: OCR='{ocr_text}' vs 模板='{template_name}' 相似度={score:.3f}")
            
            if score > best_score:
                best_score = score
                best_path = json_path

        # 打印匹配过程（便于调试）
        print("🔍 模板匹配过程:")
        for result in ocr_results:
            print(f"  {result}")

        if best_path and best_score >= threshold:
            return best_path, best_score
        return None, best_score

    # --- helpers ---

    def _extract_title_text(self, image: np.ndarray, template_path: str) -> str:
        """使用固定区域进行 OCR 识别（仅 PaddleOCR）。"""
        try:
            # 直接使用固定的标题区域坐标 [754, 144, 1768, 414]
            # 这个区域是经过验证的标题位置
            patch = self._crop_fixed_title_region(image)
            
            if patch is None or patch.size == 0:
                print(f"⚠️ 固定标题区域裁剪失败，使用兜底区域")
                patch = self._crop_default_title_region(image)
            
            if patch is None or patch.size == 0:
                return ""
            
            return self._ocr_patch(patch)
            
        except Exception as e:
            print(f"⚠️ 提取标题失败 {template_path}: {e}")
            return ""

    def _crop_fixed_title_region(self, image: np.ndarray) -> Optional[np.ndarray]:
        """裁剪固定的标题区域 [754, 144, 1768, 414]"""
        h, w = image.shape[:2]
        
        # 原始坐标（基于某个基准尺寸）
        base_coords = [754, 144, 1768, 414]
        
        # 假设原始标注基于的图片尺寸（可以从模板JSON中读取）
        # 这里先用一个常见的A4扫描尺寸作为基准
        base_w, base_h = 2481, 3507  # 从你的模板中看到的canvas_size
        
        # 按比例缩放到当前图片尺寸
        scale_x = w / base_w
        scale_y = h / base_h
        
        x1 = int(base_coords[0] * scale_x)
        y1 = int(base_coords[1] * scale_y)
        x2 = int(base_coords[2] * scale_x)
        y2 = int(base_coords[3] * scale_y)
        
        # 确保坐标在有效范围内
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h, y2))
        
        print(f"🎯 使用固定标题区域: [{x1}, {y1}, {x2}, {y2}] (原始: {base_coords})")
        
        if x2 > x1 and y2 > y1:
            return image[y1:y2, x1:x2]
        else:
            return None

    def _find_title_region(self, template_data: Dict) -> Optional[Dict]:
        """在模板中查找标题区域"""
        shapes = template_data.get("shapes", [])
        for shape in shapes:
            # 查找标记为标题的区域
            label = shape.get("label", "").lower()
            attributes = shape.get("attributes", {})
            task = attributes.get("task", "").lower()
            shape_id = attributes.get("id", "").lower()
            
            if (label in ["标题", "title", "文档标题"] or 
                task in ["title", "标题"] or 
                shape_id in ["title", "document_title"]):
                return shape
        return None

    def _crop_region_by_points(self, image: np.ndarray, points: list) -> Optional[np.ndarray]:
        """根据坐标点裁剪区域"""
        if not points:
            return None
        
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
        
        h, w = image.shape[:2]
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h, y2))
        
        return image[y1:y2, x1:x2]

    def _crop_default_title_region(self, image: np.ndarray) -> Optional[np.ndarray]:
        """裁剪默认标题区域（顶部15%）"""
        h, w = image.shape[:2]
        top_h = max(1, int(h * 0.15))
        x1, x2 = int(w * 0.05), int(w * 0.95)
        return image[0:top_h, x1:x2]

    def _ocr_patch(self, patch: np.ndarray) -> str:
        """对图像块执行 OCR 识别（PaddleOCR）。"""
        if patch is None or patch.size == 0:
            return ""
        engine = self._get_paddle_ocr()
        try:
            results = engine.recognize(patch)
            texts = [t for (t, _c) in results if t]
            return self._normalize_text(" ".join(texts))
        except Exception as e:
            print(f"⚠️ PaddleOCR 识别异常: {e}")
            return ""

    def _get_paddle_ocr(self) -> PaddleOCREngine:
        if self._paddle_ocr is None:
            # 标题区域通常水平，关闭角度分类以提速
            self._paddle_ocr = PaddleOCREngine(lang="ch", use_angle_cls=False, show_log=False)
        return self._paddle_ocr

    # 额外补充：若 OCR 文本为空，使用图像匹配作为辅助手段
    def _image_similarity_score(self, image: np.ndarray, template_json_path: str) -> float:
        try:
            stem = os.path.splitext(os.path.basename(template_json_path))[0]
            jpg_path = os.path.join(os.path.dirname(template_json_path), f"{stem}.jpg")
            if not os.path.exists(jpg_path):
                return 0.0
            from units.simple_crop_resize import imread_unicode
            tmpl = imread_unicode(jpg_path, cv2.IMREAD_GRAYSCALE)
            if tmpl is None:
                return 0.0
            img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            # ORB 特征匹配
            orb = cv2.ORB_create(nfeatures=1500)
            kp1, des1 = orb.detectAndCompute(img_gray, None)
            kp2, des2 = orb.detectAndCompute(tmpl, None)
            if des1 is None or des2 is None or len(kp1) == 0 or len(kp2) == 0:
                return 0.0
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            matches = bf.knnMatch(des1, des2, k=2)
            # 比率测试
            good = []
            for m, n in matches:
                if m.distance < 0.75 * n.distance:
                    good.append(m)
            # 归一化得分
            denom = max(1, min(len(kp1), len(kp2)))
            return float(len(good)) / float(denom)
        except Exception:
            return 0.0

    def _load_template_name(self, json_path: str) -> str:
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data: Dict = json.load(f)
            # 常见字段尝试顺序
            for key_path in [
                ("templateName",),
                ("name",),
                ("meta", "name"),
                ("meta", "templateName"),
                ("info", "name"),
            ]:
                val = self._deep_get(data, key_path)
                if isinstance(val, str) and val.strip():
                    return self._normalize_text(val)
        except Exception:
            pass
        # 退化为文件名
        stem = os.path.splitext(os.path.basename(json_path))[0]
        return self._normalize_text(stem)

    def _deep_get(self, obj: Dict, path: Tuple[str, ...]):
        cur = obj
        for key in path:
            if not isinstance(cur, dict) or key not in cur:
                return None
            cur = cur[key]
        return cur

    def _normalize_text(self, text: str) -> str:
        text = text.lower().strip()
        # 去除多余空白和常见分隔符
        text = re.sub(r"\s+", "", text)
        text = re.sub(r"[\-_/|:：,，.。]", "", text)
        return text

    def _fuzzy_ratio(self, a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        return float(SequenceMatcher(None, a, b).ratio())


