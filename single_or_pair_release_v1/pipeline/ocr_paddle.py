from __future__ import annotations

"""PaddleOCR 引擎适配器（PP-OCRv5 兼容）。

统一接口：
- recognize(patch: np.ndarray) -> list[tuple[str, float]]

说明：
- 运行前请安装依赖：
  pip install paddlepaddle paddleocr
"""

from typing import List, Tuple, Optional

import numpy as np  # type: ignore


class PaddleOCREngine:
    """轻量适配器，封装 PaddleOCR 推理并返回统一格式。"""

    def __init__(
        self,
        lang: str = "ch",
        use_angle_cls: bool = True,
        show_log: bool = False,
        det_model_dir: Optional[str] = None,
        rec_model_dir: Optional[str] = None,
        cls_model_dir: Optional[str] = None,
        use_gpu: bool = False,
    ) -> None:
        self._ocr = None
        self._init_kwargs = {
            "lang": lang,
            "use_angle_cls": use_angle_cls,
            "show_log": show_log,
            "det_model_dir": det_model_dir,
            "rec_model_dir": rec_model_dir,
            "cls_model_dir": cls_model_dir,
            "use_gpu": use_gpu,
        }

    def _ensure_ocr(self):
        if self._ocr is not None:
            return
        try:
            from paddleocr import PaddleOCR  # type: ignore
            # 过滤掉 None 的参数，避免覆盖默认配置
            kwargs = {k: v for k, v in self._init_kwargs.items() if v is not None}
            self._ocr = PaddleOCR(**kwargs)
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                f"PaddleOCR 初始化失败，请确认已安装 paddlepaddle 与 paddleocr: {e}"
            )

    def recognize(self, patch_bgr: np.ndarray) -> List[Tuple[str, float]]:
        """对 BGR 图像块进行识别，返回 [(text, conf), ...]。

        PaddleOCR 返回结构：list[list[([[x,y],...], (text, score))]]
        这里统一抽取 (text, score)。
        """
        if patch_bgr is None or patch_bgr.size == 0:
            return []
        self._ensure_ocr()
        # PaddleOCR 接受 RGB/BGR 均可（内部会处理路径/ndarray），直接传 ndarray
        # 在裁剪块上关闭检测，直接识别；角度分类按初始化参数决定
        use_cls = bool(self._init_kwargs.get("use_angle_cls", True))
        result = self._ocr.ocr(patch_bgr, det=False, cls=use_cls)
        texts: List[Tuple[str, float]] = []
        if not result:
            return texts
        # result 形如 [ [ [box, (text, score)], ... ] ]
        lines = result[0] if isinstance(result, list) else []
        for item in lines:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            text_info = item[1]
            if isinstance(text_info, (list, tuple)) and len(text_info) >= 2:
                txt = str(text_info[0]).strip()
                try:
                    conf = float(text_info[1])
                except Exception:
                    conf = 0.0
                if txt:
                    texts.append((txt, conf))
        return texts


