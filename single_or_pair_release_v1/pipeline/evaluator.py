import base64
import json
import os
from typing import Any, Dict, List, Tuple, Optional, Union

import cv2

from .preprocess import Preprocessor
from .template_parser import TemplateParser
from .classifier import BinaryRegionClassifier
from .operators import OPERATOR_REGISTRY, get_operator
from units.simple_crop_resize import imread_unicode, imwrite_unicode
# try:
from .ocr_paddle import PaddleOCREngine  # 优先使用 PP-OCRv5
# except Exception:
#     PaddleOCREngine = None  # type: ignore


class DocumentEvaluationPipeline:
    """评估主流程：
    输入：原始图片路径、模板 JSON 路径
    流程：预处理→模板解析→区域裁剪→二分类→扣分与证据
    输出：结构化 JSON（区域结果与证据）
    """

    def __init__(
        self,
        classifier_weights: str,
        device: str = "cpu",
        ocr: Any = None,
        binary_threshold: float = 0.5,
        threshold_overrides: Optional[Dict[str, Dict[str, float]]] = None,
        padding_overrides: Optional[Dict[str, Union[Dict[str, int], int]]] = None,
    ) -> None:
        self.preprocessor = Preprocessor()
        self.device = device
        
        # 初始化共享资源
        ocr_engine = None
        if ocr is not None:
            ocr_engine = ocr
        else:
            # 默认尝试初始化 PaddleOCR（PP-OCRv5）；若不可用则置空，算子内走兜底路径
            if PaddleOCREngine is not None:
                try:
                    # 中文手写/印刷通用；如需手写专用可自定义模型目录
                    ocr_engine = PaddleOCREngine(lang="ch", use_angle_cls=True, show_log=False, use_gpu=(device=="cuda"))
                except Exception:
                    ocr_engine = None

        # 分模板阈值：默认全局阈值，可在算子内按模板名再细化
        # 载入判定要素标准（可选）。优先从模板同目录的 standards.json，再退化为项目根目录 main/standards.json
        standards: Optional[Dict[str, Any]] = None
        try:
            std_paths = []
            std_paths.append(os.path.join(os.path.dirname(__file__), "..", "standards.json"))
            # 归一化路径
            std_paths = [os.path.normpath(os.path.abspath(p)) for p in std_paths]
            for p in std_paths:
                if os.path.exists(p):
                    with open(p, "r", encoding="utf-8") as f:
                        standards = json.load(f)
                    break
        except Exception:
            standards = None

        self.resources = {
            "binary_classifier": BinaryRegionClassifier(classifier_weights, device=device),
            "ocr_engine": ocr_engine,
            "device": device,
            "binary_threshold": float(binary_threshold),
            # 结构：{"模板名": {"*": 0.3, "某字段": 0.25}}
            "threshold_overrides": threshold_overrides or {
                "贴面修复知情同意书": {
                    "*": 0.25,  # 降低全局阈值，提高召回率
                    "需要识别": 0.2,  # 对于手写文字区域使用更低阈值
                    "tick": 0.3,  # 勾选框使用稍高阈值
                },
                "牙周治疗知情同意书": {
                    "*": 0.35,  # 稍微降低阈值
                    "需要识别": 0.25,
                    "tick": 0.4,
                },
            },
            # 结构：{"模板名": 全局padding 或 {"*":8, "字段A":12}}
            "padding_overrides": padding_overrides or {
                "贴面修复知情同意书": {
                    "*": 12,  # 增加padding，避免边界裁剪问题
                    "需要识别": 15,  # 手写文字区域需要更多padding
                },
            },
            # 判定要素标准
            "standards": standards,
        }

    @staticmethod
    def _crop_rect(image, rect: Tuple[int, int, int, int]):
        x1, y1, x2, y2 = rect
        h, w = image.shape[:2]
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h, y2))
        return image[y1:y2, x1:x2]

    @staticmethod
    def _b64_from_patch(patch_bgr) -> str:
        _, buf = cv2.imencode(".jpg", patch_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def evaluate(self, image_path: str, template_json_path: str, debug: bool = False) -> Dict[str, Any]:
        # 读取模板
        with open(template_json_path, "r", encoding="utf-8") as f:
            template_json = json.load(f)
        parser = TemplateParser(template_json)
        canvas_w, canvas_h = parser.get_canvas_size()

        # 预处理并对齐到模板尺寸
        preprocessed_path = self.preprocessor.process(
            image_path=image_path,
            template_image_size=(canvas_w, canvas_h) if (canvas_w and canvas_h) else None,
            debug=debug,
        )
        image = imread_unicode(preprocessed_path)
        if image is None:
            raise FileNotFoundError(f"无法读取预处理后的图片: {preprocessed_path}")

        # 遍历所有区域，按任务类型派发
        region_results: List[Dict[str, Any]] = []
        context = {
            "image_path": preprocessed_path,
            "template_path": template_json_path,
            "resources": self.resources,
        }
        
        for shp in parser.iter_all_regions():
            task_name = parser.get_task_name(shp)
            
            # 获取对应的算子
            operator_cls = get_operator(task_name)
            if not operator_cls:
                # 未知任务类型，记录但不中断
                result = {
                    "field": parser.get_field_name(shp),
                    "task": task_name,
                    "region": parser.get_region_area(shp),
                    "status": "未支持任务",
                    "value": None,
                    "evidence": {
                        "rect": parser.rect_from_points(shp.get("points", [])),
                        "error": f"未支持的任务类型: {task_name}",
                    },
                    "rule_hits": ["unsupported_task"],
                    "deduction": 0.0,  # 未知任务不扣分
                }
                region_results.append(result)
                continue
            
            # 执行算子
            try:
                operator = operator_cls(resources=self.resources)
                result = operator.run(image, shp, context)
                # 应用判定要素标准（若配置），可能追加 rule_hits 并调整 status
                template_stem = os.path.splitext(os.path.basename(template_json_path))[0]
                result = self._apply_standards_if_any(result, template_stem)
                
                # 计算扣分（简化版，后续接入 standards.yaml）
                deduction = self._calculate_deduction(result)
                result["deduction"] = deduction
                
                region_results.append(result)
                
            except Exception as e:
                # 算子执行失败
                result = {
                    "field": parser.get_field_name(shp),
                    "task": task_name,
                    "region": parser.get_region_area(shp),
                    "status": "执行失败",
                    "value": None,
                    "evidence": {
                        "rect": parser.rect_from_points(shp.get("points", [])),
                        "error": f"算子执行失败: {e}",
                    },
                    "rule_hits": ["operator_failed"],
                    "deduction": 0.5,  # 执行失败按0.5分扣分
                }
                region_results.append(result)

        # 汇总
        total_deduction = sum(item.get("deduction", 0.0) for item in region_results)
        
        # 按区域分组统计
        region_stats = {"全文": 0.0, "头部": 0.0, "尾部": 0.0}
        for item in region_results:
            region = item.get("region", "全文")
            region_stats[region] += item.get("deduction", 0.0)

        # 若需要，导出区域截图到分类目录
        if debug:
            try:
                base_dir = os.path.dirname(os.path.abspath(image_path))
                image_stem = os.path.splitext(os.path.basename(image_path))[0]
                template_stem = os.path.splitext(os.path.basename(template_json_path))[0]

                for idx, item in enumerate(region_results, start=1):
                    status = str(item.get("status", ""))
                    rule_hits = item.get("rule_hits", []) or []
                    # 类别划分
                    if status == "缺失" or ("missing" in rule_hits):
                        bucket = "missing"
                    elif status == "格式错误" or ("format_error" in rule_hits):
                        bucket = "format_error"
                    elif status in ("识别失败", "执行失败"):
                        bucket = "failed"
                    else:
                        bucket = "normal"

                    rect = None
                    evidence = item.get("evidence", {}) or {}
                    rect = evidence.get("rect")
                    if rect and isinstance(rect, (list, tuple)) and len(rect) == 4:
                        try:
                            crop = self._crop_rect(image, tuple(map(int, rect)))
                            if crop.size > 0:
                                field_name = str(item.get("field", "field")).strip() or "field"
                                safe_field = "".join(c for c in field_name if c.isalnum() or c in ("_","-"))[:50]
                                export_dir = os.path.join(base_dir, "debug_exports", template_stem, bucket, image_stem)
                                os.makedirs(export_dir, exist_ok=True)
                                out_name = f"{idx:03d}_{safe_field}_{rect[0]}_{rect[1]}_{rect[2]}_{rect[3]}.jpg"
                                out_path = os.path.join(export_dir, out_name)
                                imwrite_unicode(out_path, crop)
                        except Exception:
                            continue
            except Exception:
                pass
        
        return {
            "image": preprocessed_path,
            "template": os.path.basename(template_json_path),
            "canvas_size": {"width": canvas_w, "height": canvas_h},
            "regions": region_results,
            "total_deduction": total_deduction,
            "region_deductions": region_stats,
        }
    
    def _calculate_deduction(self, result: Dict[str, Any]) -> float:
        """计算扣分（简化版，后续接入配置文件）。"""
        status = result.get("status", "")
        rule_hits = result.get("rule_hits", [])
        
        if status == "识别失败" or status == "执行失败":
            return 1.0
        elif status == "缺失":
            return 1.0
        elif status == "格式错误":
            return 0.5
        elif status == "涂改" or status == "遮挡":
            return 2.0  # 涂改/遮挡扣分更重
        elif status == "正常":
            return 0.0
        else:
            return 0.0

    def _apply_standards_if_any(self, result: Dict[str, Any], template_stem: str) -> Dict[str, Any]:
        """根据 standards.json（若存在）对结果进行标准化校验与状态/规则调整。

        standards.json 结构示例：
        {
          "贴面修复知情同意书": {
            "*": {"required": true, "status_deduction": {"缺失": 1.0, "格式错误": 0.5}},
            "数字识别": {"required": true, "pattern": "\\d+(?:\\.\\d+)?"}
          }
        }
        """
        try:
            standards = self.resources.get("standards")
            if not standards or template_stem not in standards:
                return result
            tpl_std = standards.get(template_stem, {}) or {}
            field = str(result.get("field", ""))
            field_std = tpl_std.get(field, tpl_std.get("*", {})) or {}

            # 必填校验
            required = bool(field_std.get("required", False))
            status = str(result.get("status", ""))
            value = result.get("value")
            rule_hits = list(result.get("rule_hits", []) or [])

            if required and (status in ("缺失", "识别失败") or value in (None, "")):
                if "missing_required" not in rule_hits:
                    rule_hits.append("missing_required")
                result["status"] = "缺失"

            # 正则校验（若提供）
            pattern = field_std.get("pattern")
            if pattern and isinstance(value, str):
                import re as _re
                if not _re.search(pattern, value):
                    if "pattern_mismatch" not in rule_hits:
                        rule_hits.append("pattern_mismatch")
                    result["status"] = "格式错误"

            # 追加规则命中
            if rule_hits:
                result["rule_hits"] = rule_hits
            return result
        except Exception:
            return result


