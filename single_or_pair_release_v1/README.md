# 双页识别功能 / Multi-Page Consent Form Pipeline（单/双页按输入决定）

本工程按你的需求实现：
- **传一张图片** → 走**单页**逻辑；
- **传两张图片** → 走**双页**逻辑（把两张当作第1/第2页处理）；
- 不做批量处理，不做“图内切分”。

---

## 1) 我应该准备什么？

### 1.1 环境
- Python ≥ 3.8
- 依赖：
  ```bash
  pip install opencv-python numpy paddlepaddle paddleocr torch torchvision
  # 用 GPU：装与你 CUDA 版本匹配的 paddlepaddle-gpu 与 PyTorch CUDA
  ```

### 1.2 模板文件（必需）
- 放 `./templates/`；
- 每种版式一份 `*.json`；有第二页模板则**同名+2**：
  ```
  拔牙手术知情同意书.json
  拔牙手术知情同意书2.json
  ```
- 建议在模板 `shapes` 里**标注“标题区域”**（`label/task/attributes.id` 包含 `title/标题/document_title` 任一），可提供 `canvas_size:[w,h]` 便于按比例映射。

### 1.3 二分类权重（必需）
- 用于区域“合格/不合格”二分类（签名/日期等），默认：`./weights/binary_cls.pt`。  
- 由你们团队提供或自行训练（PyTorch）。

### 1.4 目录结构建议
```
your-project/
├─ pipeline/
│  ├─ simple_multi_page_api.py
│  ├─ multi_page_api.py
│  ├─ multi_page_handler.py
│  ├─ template_matcher.py
│  ├─ evaluator.py
│  └─ ocr_paddle.py
├─ templates/
│  ├─ 拔牙手术知情同意书.json
│  ├─ 拔牙手术知情同意书2.json
│  └─ 拔牙手术知情同意书.png   # 可选：模板底图，供 ORB 兜底
├─ weights/
│  └─ binary_cls.pt
├─ tests/
│  └─ page1.jpg / page2.jpg
└─ cli_single_or_pair.py           # 命令行入口（单张/两张）
```

---

## 2) 该如何使用 API？

### 2.1 命令行（单张/两张）

- **单张（单页）**
  ```bash
  python cli_single_or_pair.py     --image1 tests/page1.jpg     --templates ./templates     --weights ./weights/binary_cls.pt     --device cpu --debug
  ```

- **两张（双页）**
  ```bash
  python cli_single_or_pair.py     --image1 tests/page1.jpg     --image2 tests/page2.jpg     --templates ./templates     --weights ./weights/binary_cls.pt     --device cuda --out ./result.json
  ```

### 2.2 在代码里（函数式，一次调用）

```python
from pipeline.simple_multi_page_api import quick_process

# 单张 -> 单页
res_single = quick_process(
    image_path="tests/page1.jpg",
    template_dir="./templates",
    weights_path="./weights/binary_cls.pt",
    device="cpu",
    debug=False
)

# 两张 -> 双页
res_pair = quick_process(
    image_path="tests/page1.jpg",
    image_path2="tests/page2.jpg",
    template_dir="./templates",
    weights_path="./weights/binary_cls.pt",
    device="cpu",
    debug=False
)
```

### 2.3 在代码里（面向对象，复用实例）

```python
from pipeline.multi_page_api import MultiPageAPI

api = MultiPageAPI("./templates", "./weights/binary_cls.pt", device="cpu")

# 单张
res_single = api.process_document("tests/page1.jpg", debug=False)

# 两张
res_pair = api.process_document("tests/page1.jpg", image_path2="tests/page2.jpg", debug=True)
```

### 2.4 返回结果（示例）
```json
{
  "success": true,
  "is_multi_page": true,
  "processing_mode": "双页（两张独立图片）",
  "total_pages": 2,
  "page_results": [
    {"page_number": 1, "matched_template": "A.json", "...": "..."},
    {"page_number": 2, "matched_template": "A2.json", "...": "..."}
  ],
  "regions": [...],
  "evidence": [...]
}
```

---

## 3) 更换识别模型（替换 PaddleOCR ）

支持。**最省改动**的做法：用 EasyOCR 替换 `pipeline/ocr_paddle.py` 的实现（保持类名/方法签名不变）。

1) 安装：
```bash
pip install easyocr torch torchvision
```

2) 将 `pipeline/ocr_paddle.py` 替换为（示例，保持 `PaddleOCREngine` 接口）：
```python
from typing import List, Tuple
import numpy as np, easyocr, torch

class PaddleOCREngine:
    def __init__(self, lang: str="ch", use_angle_cls: bool=False, show_log: bool=False, **kwargs):
        lang_map={"ch":"ch_sim","zh":"ch_sim","ch_sim":"ch_sim","ch_tra":"ch_tra","en":"en"}
        main=lang_map.get(lang, lang); langs=[main]+([] if main=="en" else ["en"])
        self.reader = easyocr.Reader(langs, gpu=torch.cuda.is_available())
    def recognize(self, image: np.ndarray) -> List[Tuple[str,float]]:
        if image is None or getattr(image,"size",0)==0: return []
        res=self.reader.readtext(image, detail=1, paragraph=False)
        return [(r[1], float(r[2])) for r in res if r and r[1]]
```

> 其它文件**无需修改**。如果你想更灵活（随时切 Paddle/Easy），可以加一个 `ocr_factory.py`，用“工厂”按名字创建 OCR 引擎。

---

