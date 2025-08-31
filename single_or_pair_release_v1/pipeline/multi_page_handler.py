"""
多页模板处理器：处理双页或多页的知情同意书模板。
"""

import os
import json
import re
from typing import Dict, List, Tuple, Optional, Any
import cv2
import numpy as np
from .template_matcher import TemplateMatcher


class MultiPageHandler:
    """多页文档处理器"""
    
    def __init__(self, template_dir: str):
        self.template_dir = template_dir
        self.template_matcher = TemplateMatcher()
        
        # 已知的双页模板标题列表
        self.multi_page_titles = {
            "牙种植修复治疗知情同意书",
            "口腔颌面外壳门诊手术治疗知情同意书", 
            "显微根管外科手术知情同意书",
            "拔牙手术知情同意书"
        }
        
        # 标题关键词匹配（更灵活的匹配）
        self.multi_page_keywords = {
            "牙种植", "种植修复", "种植治疗",
            "口腔颌面", "颌面外科", "门诊手术",
            "显微根管", "根管外科", "根管手术",
            "拔牙手术", "拔牙治疗"
        }
    
    def detect_multi_page(self, image_path: str) -> bool:
        """检测是否为多页文档"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                return False
                
            h, w = image.shape[:2]
            aspect_ratio = h / w
            
            # 方法1：基于宽高比的快速检测
            if aspect_ratio > 1.4:
                print(f"🔍 图片宽高比 {aspect_ratio:.2f} > 1.4，可能是多页文档")
                return True
            
            # 方法2：基于标题识别的智能检测
            if self._detect_multi_page_by_title(image):
                print(f"🔍 通过标题识别检测到多页文档")
                return True
            
            return False
            
        except Exception as e:
            print(f"⚠️ 多页检测失败: {e}")
            return False
    
    def _detect_multi_page_by_title(self, image: np.ndarray) -> bool:
        """基于标题识别检测多页文档"""
        try:
            # 提取标题区域（使用固定的标题区域坐标）
            title_region = self._extract_title_region(image)
            if title_region is None:
                return False
            
            # 使用OCR识别标题文本
            title_text = self._ocr_title_region(title_region)
            if not title_text:
                return False
            
            print(f"📝 识别到标题: '{title_text}'")
            
            # 检查是否匹配已知的双页模板标题
            for known_title in self.multi_page_titles:
                if self._fuzzy_match(title_text, known_title):
                    print(f"✅ 标题匹配双页模板: {known_title}")
                    return True
            
            # 检查是否包含双页关键词
            for keyword in self.multi_page_keywords:
                if keyword in title_text:
                    print(f"✅ 标题包含双页关键词: {keyword}")
                    return True
            
            return False
            
        except Exception as e:
            print(f"⚠️ 标题识别检测失败: {e}")
            return False
    
    def _extract_title_region(self, image: np.ndarray) -> Optional[np.ndarray]:
        """提取标题区域"""
        try:
            h, w = image.shape[:2]
            
            # 标题区域坐标（基于A4文档的常见标题位置）
            # 可以根据实际文档调整这些坐标
            title_x1 = int(w * 0.1)  # 左边10%
            title_x2 = int(w * 0.9)  # 右边90%
            title_y1 = int(h * 0.05)  # 顶部5%
            title_y2 = int(h * 0.15)  # 顶部15%
            
            # 确保坐标在有效范围内
            title_x1 = max(0, min(w - 1, title_x1))
            title_x2 = max(0, min(w, title_x2))
            title_y1 = max(0, min(h - 1, title_y1))
            title_y2 = max(0, min(h, title_y2))
            
            if title_x2 > title_x1 and title_y2 > title_y1:
                return image[title_y1:title_y2, title_x1:title_x2]
            
            return None
            
        except Exception as e:
            print(f"⚠️ 提取标题区域失败: {e}")
            return None
    
    def _ocr_title_region(self, title_region: np.ndarray) -> str:
        """OCR识别标题区域"""
        try:
            # 这里使用现有的OCR引擎
            # 如果没有OCR引擎，可以返回空字符串
            if hasattr(self.template_matcher, '_ocr_patch'):
                return self.template_matcher._ocr_patch(title_region)
            else:
                # 如果没有OCR，返回空字符串
                return ""
                
        except Exception as e:
            print(f"⚠️ OCR识别失败: {e}")
            return ""
    
    def _fuzzy_match(self, text1: str, text2: str) -> bool:
        """模糊匹配两个文本"""
        try:
            # 简单的模糊匹配：检查是否包含关键词
            text1_clean = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', '', text1.lower())
            text2_clean = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', '', text2.lower())
            
            # 检查是否相互包含
            if text1_clean in text2_clean or text2_clean in text1_clean:
                return True
            
            # 计算相似度（简单的字符重叠率）
            common_chars = set(text1_clean) & set(text2_clean)
            total_chars = set(text1_clean) | set(text2_clean)
            
            if total_chars:
                similarity = len(common_chars) / len(total_chars)
                return similarity > 0.6  # 相似度阈值60%
            
            return False
            
        except Exception:
            return False
    
    def split_multi_page(self, image_path: str) -> List[np.ndarray]:
        """分割多页文档"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                return []
                
            h, w = image.shape[:2]
            
            # 智能分割：基于文档内容分析
            # 对于双页文档，通常在中间位置有明显的分隔
            mid_y = h // 2
            
            # 在中间区域寻找最佳分割点
            best_split_y = self._find_best_split_point(image, mid_y)
            
            # 分割页面
            page1 = image[0:best_split_y, 0:w]
            page2 = image[best_split_y:h, 0:w]
            
            return [page1, page2]
            
        except Exception as e:
            print(f"⚠️ 页面分割失败: {e}")
            return []
    
    def _find_best_split_point(self, image: np.ndarray, mid_y: int) -> int:
        """寻找最佳分割点"""
        h, w = image.shape[:2]
        
        # 在中间区域附近寻找空白区域
        search_range = int(h * 0.1)  # 搜索中间10%的区域
        start_y = max(0, mid_y - search_range)
        end_y = min(h, mid_y + search_range)
        
        best_split = mid_y
        min_content = float('inf')
        
        for y in range(start_y, end_y, 10):  # 每10像素检查一次
            # 检查这一行的内容密度
            row = image[y:y+1, 0:w]
            gray = cv2.cvtColor(row, cv2.COLOR_BGR2GRAY)
            content_density = np.sum(gray < 200) / w  # 非白色像素比例
            
            if content_density < min_content:
                min_content = content_density
                best_split = y
        
        return best_split
    
    def find_multi_page_templates(self, base_template_name: str) -> List[str]:
        """查找多页模板文件"""
        templates = []
        
        base_path = os.path.join(self.template_dir, f"{base_template_name}.json")
        if os.path.exists(base_path):
            templates.append(base_path)
        
        page2_path = os.path.join(self.template_dir, f"{base_template_name}2.json")
        if os.path.exists(page2_path):
            templates.append(page2_path)
        
        return templates
    
    def analyze_template_coordinates(self, template_path: str) -> Dict[str, Any]:
        """分析模板坐标分布"""
        try:
            with open(template_path, 'r', encoding='utf-8') as f:
                template_data = json.load(f)
            
            shapes = template_data.get("shapes", [])
            if not shapes:
                return {}
            
            # 收集所有坐标
            all_points = []
            for shape in shapes:
                points = shape.get("points", [])
                all_points.extend(points)
            
            if not all_points:
                return {}
            
            xs = [p[0] for p in all_points]
            ys = [p[1] for p in all_points]
            
            return {
                "shape_count": len(shapes),
                "x_range": (min(xs), max(xs)),
                "y_range": (min(ys), max(ys)),
                "x_span": max(xs) - min(xs),
                "y_span": max(ys) - min(ys),
                "y_center": (min(ys) + max(ys)) / 2
            }
            
        except Exception as e:
            print(f"⚠️ 分析模板坐标失败 {template_path}: {e}")
            return {}
    
    def is_second_page_template(self, template_path: str) -> bool:
        """判断是否为第二页模板"""
        analysis = self.analyze_template_coordinates(template_path)
        if not analysis:
            return False
        
        # 第二页模板的特征：
        # 1. Y坐标起始值较大（通常在1500以上）
        # 2. Y坐标跨度相对较小
        y_start = analysis["y_range"][0]
        y_span = analysis["y_span"]
        
        return y_start > 1500 and y_span < 2500
    
    def get_template_page_info(self, template_path: str) -> Dict[str, Any]:
        """获取模板页面信息"""
        analysis = self.analyze_template_coordinates(template_path)
        if not analysis:
            return {}
        
        is_second_page = self.is_second_page_template(template_path)
        
        return {
            "template_path": template_path,
            "template_name": os.path.basename(template_path),
            "is_second_page": is_second_page,
            "shape_count": analysis["shape_count"],
            "y_range": analysis["y_range"],
            "y_span": analysis["y_span"],
            "y_center": analysis["y_center"]
        }
    
    def find_matching_templates(self, base_template_name: str) -> Dict[str, Any]:
        """查找匹配的模板对"""
        templates = self.find_multi_page_templates(base_template_name)
        
        if len(templates) < 2:
            return {
                "has_multi_page": False,
                "templates": templates
            }
        
        # 分析每个模板
        template_info = []
        for template_path in templates:
            info = self.get_template_page_info(template_path)
            if info:
                template_info.append(info)
        
        # 按Y坐标中心排序
        template_info.sort(key=lambda x: x["y_center"])
        
        return {
            "has_multi_page": True,
            "templates": templates,
            "template_info": template_info,
            "page_count": len(template_info)
        }
    
    def get_optimal_split_point(self, image_path: str, template_info: List[Dict[str, Any]]) -> int:
        """根据模板信息获取最优分割点"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                return image.shape[0] // 2
            
            h, w = image.shape[:2]
            
            if len(template_info) < 2:
                return h // 2
            
            # 根据模板的Y坐标范围计算分割点
            first_page_y_end = template_info[0]["y_range"][1]
            second_page_y_start = template_info[1]["y_range"][0]
            
            # 计算分割点（考虑缩放）
            # 假设模板基于标准A4尺寸
            template_height = 3507  # 标准A4高度
            scale = h / template_height
            
            split_point = int((first_page_y_end + second_page_y_start) / 2 * scale)
            
            # 确保分割点在合理范围内
            split_point = max(h * 0.3, min(h * 0.7, split_point))
            
            return int(split_point)
            
        except Exception as e:
            print(f"⚠️ 计算分割点失败: {e}")
            return image.shape[0] // 2
