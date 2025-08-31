# -*- coding: utf-8 -*-
"""
面向对象 API：构造一次，多次调用。
- 单张 -> 单页流程
- 两张 -> 双页流程
"""

from __future__ import annotations
from typing import Optional, Dict, Any
import os, os.path as osp

from .evaluator import DocumentEvaluationPipeline
from .template_matcher import TemplateMatcher
from .multi_page_handler import MultiPageHandler
import cv2


class MultiPageAPI:
    def __init__(self, template_dir: str, weights_path: str, device: str = "cpu"):
        if not osp.isdir(template_dir):
            raise FileNotFoundError(f"模板目录不存在: {template_dir}")
        if not osp.exists(weights_path):
            raise FileNotFoundError(f"权重不存在: {weights_path}")
        self.template_dir = template_dir
        self.pipeline = DocumentEvaluationPipeline(weights_path=weights_path, device=device)
        self.matcher = TemplateMatcher()
        self.mph = MultiPageHandler(template_dir=template_dir)

    def process_document(
        self,
        image_path: str,
        image_path2: Optional[str] = None,
        debug: bool = False,
    ) -> Dict[str, Any]:
        if image_path2:
            return self._process_two_images(image_path, image_path2, debug)
        return self._process_single_image(image_path, debug)

    # ---------- 内部实现 ----------

    def _process_single_image(self, image_path: str, debug: bool) -> Dict[str, Any]:
        img = cv2.imread(image_path)
        if img is None:
            return {"success": False, "error": "图片读取失败"}
        best, score = self.matcher.select_best_template(img, self.template_dir, threshold=0.3)
        if not best:
            return {"success": False, "error": "未匹配到模板"}
        res = self.pipeline.evaluate(image_path, best, debug=debug)
        res["success"] = True
        res["is_multi_page"] = False
        res["processing_mode"] = "单页"
        res["matched_template"] = os.path.basename(best)
        return res

    def _process_two_images(self, image_path1: str, image_path2: str, debug: bool) -> Dict[str, Any]:
        img1 = cv2.imread(image_path1)
        if img1 is None:
            return {"success": False, "error": "第1张图片读取失败"}
        best1, _ = self.matcher.select_best_template(img1, self.template_dir, threshold=0.3)
        if not best1:
            return {"success": False, "error": "第1张未匹配到模板"}

        base = os.path.splitext(os.path.basename(best1))[0]
        cand = self.mph.find_multi_page_templates(base)
        if len(cand) >= 2:
            best2 = cand[1]
        else:
            img2 = cv2.imread(image_path2)
            if img2 is None:
                return {"success": False, "error": "第2张图片读取失败"}
            best2, _ = self.matcher.select_best_template(img2, self.template_dir, threshold=0.3)
            if not best2:
                return {"success": False, "error": "第2张未匹配到模板"}

        r1 = self.pipeline.evaluate(image_path1, best1, debug=debug); r1["page_number"] = 1; r1["matched_template"] = os.path.basename(best1)
        r2 = self.pipeline.evaluate(image_path2, best2, debug=debug); r2["page_number"] = 2; r2["matched_template"] = os.path.basename(best2)
        out = {
            "success": True,
            "is_multi_page": True,
            "processing_mode": "双页（两张独立图片）",
            "total_pages": 2,
            "page_results": [r1, r2],
            "regions": [],
            "evidence": [],
        }
        if isinstance(r1.get("regions"), list): out["regions"].extend(r1["regions"])
        if isinstance(r1.get("evidence"), list): out["evidence"].extend(r1["evidence"])
        if isinstance(r2.get("regions"), list): out["regions"].extend(r2["regions"])
        if isinstance(r2.get("evidence"), list): out["evidence"].extend(r2["evidence"])
        return out
