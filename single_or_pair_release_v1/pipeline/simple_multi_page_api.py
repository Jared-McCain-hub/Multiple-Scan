# -*- coding: utf-8 -*-
"""
简单多页识别 API（按定制需求）
- 只支持“单次调用”：传一张图走单页；传两张图走双页（将两张当作第1/2页）
- 不做批量处理，不做“图内”上下/左右自动切分
- 双页逻辑：第1页自动匹配模板A；第2页优先 A2.json，找不到则对第2页再自动匹配
"""

from __future__ import annotations
import os
from typing import Dict, Any, Optional, List

import cv2
from .evaluator import DocumentEvaluationPipeline
from .template_matcher import TemplateMatcher
from .multi_page_handler import MultiPageHandler


def quick_process(
    image_path: str,
    template_dir: str,
    weights_path: str,
    image_path2: Optional[str] = None,
    device: str = "cpu",
    debug: bool = False,
) -> Dict[str, Any]:
    """
    便捷入口：传一张=单页；传两张=双页
    """
    return process_document(
        image_path=image_path,
        template_dir=template_dir,
        weights_path=weights_path,
        image_path2=image_path2,
        device=device,
        debug=debug,
    )


def process_document(
    image_path: str,
    template_dir: str,
    weights_path: str,
    image_path2: Optional[str] = None,
    device: str = "cpu",
    debug: bool = False,
) -> Dict[str, Any]:
    """
    单/双页识别入口（单次调用）：
      - 只传 image_path -> 单页
      - 同时传 image_path + image_path2 -> 双页
    """
    try:
        # 基础校验
        if not os.path.exists(image_path):
            return {"success": False, "error": f"图片不存在: {image_path}"}
        if image_path2 is not None and not os.path.exists(image_path2):
            return {"success": False, "error": f"第二张图片不存在: {image_path2}"}
        if not os.path.isdir(template_dir):
            return {"success": False, "error": f"模板目录不存在: {template_dir}"}
        if not os.path.exists(weights_path):
            return {"success": False, "error": f"权重不存在: {weights_path}"}

        pipeline = DocumentEvaluationPipeline(weights_path=weights_path, device=device)
        if image_path2:
            return _process_two_images(image_path, image_path2, template_dir, pipeline, debug)
        else:
            return _process_single_image(image_path, template_dir, pipeline, debug)

    except Exception as e:
        return {"success": False, "error": f"处理失败: {e}"}


# ----------------- 具体实现 -----------------

def _process_single_image(
    image_path: str,
    template_dir: str,
    pipeline: DocumentEvaluationPipeline,
    debug: bool
) -> Dict[str, Any]:
    """单页逻辑：对整张图做模板匹配 + 评估"""
    img = cv2.imread(image_path)
    if img is None:
        return {"success": False, "error": "图片读取失败"}

    matcher = TemplateMatcher()
    best, score = matcher.select_best_template(img, template_dir, threshold=0.3)
    if not best:
        return {"success": False, "error": "未匹配到模板"}

    res = pipeline.evaluate(image_path, best, debug=debug)
    res["success"] = True
    res["is_multi_page"] = False
    res["processing_mode"] = "单页"
    res["matched_template"] = os.path.basename(best)
    return res


def _process_two_images(
    image_path1: str,
    image_path2: str,
    template_dir: str,
    pipeline: DocumentEvaluationPipeline,
    debug: bool
) -> Dict[str, Any]:
    """
    双页逻辑（两张独立图片）：
      - 第1张自动匹配模板A
      - 第2张优先 A2.json；找不到就对第2张再自动匹配
      - 评估两张并合并输出
    """
    matcher = TemplateMatcher()
    mph = MultiPageHandler(template_dir=template_dir)

    # 第1张匹配模板A
    img1 = cv2.imread(image_path1)
    if img1 is None:
        return {"success": False, "error": "第1张图片读取失败"}
    best1, score1 = matcher.select_best_template(img1, template_dir, threshold=0.3)
    if not best1:
        return {"success": False, "error": "第1张未匹配到模板"}

    base_name = os.path.splitext(os.path.basename(best1))[0]
    # 第2张优先 A2.json
    candidates = mph.find_multi_page_templates(base_name)
    if len(candidates) >= 2:
        best2 = candidates[1]
    else:
        img2 = cv2.imread(image_path2)
        if img2 is None:
            return {"success": False, "error": "第2张图片读取失败"}
        best2, score2 = matcher.select_best_template(img2, template_dir, threshold=0.3)
        if not best2:
            return {"success": False, "error": "第2张未匹配到模板"}

    # 评估两张
    r1 = pipeline.evaluate(image_path1, best1, debug=debug)
    r1["page_number"] = 1
    r1["matched_template"] = os.path.basename(best1)

    r2 = pipeline.evaluate(image_path2, best2, debug=debug)
    r2["page_number"] = 2
    r2["matched_template"] = os.path.basename(best2)

    # 合并
    out: Dict[str, Any] = {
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
