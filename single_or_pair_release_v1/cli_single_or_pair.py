# cli_single_or_pair.py
# -*- coding: utf-8 -*-
import argparse, json, os, sys

# 兼容导入
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(SCRIPT_DIR); sys.path.append(os.path.join(SCRIPT_DIR, "pipeline"))

from pipeline.simple_multi_page_api import process_document

def main():
    ap = argparse.ArgumentParser("Single or Pair Document")
    ap.add_argument("--image1", required=True, help="必填，单张/第一页")
    ap.add_argument("--image2", default=None, help="可选，第二页")
    ap.add_argument("--templates", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--out", default=None, help="可选，输出 json 路径")
    args = ap.parse_args()

    res = process_document(
        image_path=args.image1,
        image_path2=args.image2,
        template_dir=args.templates,
        weights_path=args.weights,
        device=args.device,
        debug=args.debug
    )

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print("✅ 已保存：", args.out)
    else:
        print(json.dumps(res, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
