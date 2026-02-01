# File: logic/detector.py
# Version: 2.6.0
# Last Updated: 2025-12-31
# Description: Advanced Detector supporting YOLOv8, SAM2, and Heuristic pipelines.
# Includes logic for Wall Merging, Virtual Door Closing, and Model Fallbacks.

import cv2
import numpy as np
import os
import torch
import math
import traceback

class FloorPlanDetector:
    def __init__(self, config_name=None, checkpoint_path=None, deep_model_path=None, model_type="auto", debug_mode=False, output_dir="."):
        self.debug = debug_mode
        self.output_dir = output_dir
        self.sam_model = None
        self.mask_generator = None
        self.deep_model = None
        self.yolo_model = None
        self.model_type = model_type

        # 1. Initialize Deep/YOLO Model
        if deep_model_path:
            if model_type == "yolo" or (model_type == "auto" and "yolo" in deep_model_path.lower()):
                self._init_yolo(deep_model_path)
                self.model_type = "yolo"
            else:
                self._init_deep_model(deep_model_path)
                self.model_type = "deep"

        # 2. Initialize SAM2 (Fallback/Auxiliary)
        if config_name and checkpoint_path:
            self._init_sam2(config_name, checkpoint_path)

    def _init_yolo(self, model_path):
        print(f"Loading YOLOv8 Model from {model_path}...")
        try:
            from ultralytics import YOLO
            self.yolo_model = YOLO(model_path)
            print("YOLOv8 Loaded successfully.")
        except ImportError:
            print("Error: 'ultralytics' library not found. Install with `pip install ultralytics`.")
        except Exception as e:
            print(f"Error loading YOLO model: {e}")

    def _init_deep_model(self, model_path):
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
            
        print(f"Loading Deep Model from {model_path} on {self.device}...")
        try:
            self.deep_model = torch.jit.load(model_path, map_location=self.device)
            self.deep_model.eval()
            print("Deep Model Loaded (TorchScript).")
        except:
            try:
                self.deep_model = torch.load(model_path, map_location=self.device)
                if hasattr(self.deep_model, 'eval'): self.deep_model.eval()
                print("Deep Model Loaded (PyTorch).")
            except Exception as e:
                print(f"Error loading Deep Model: {e}")
                self.deep_model = None

    def _init_sam2(self, config_name, checkpoint_path):
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        
        print(f"Loading SAM2 on {self.device}...")
        try:
            from sam2.build_sam import build_sam2
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
            self.sam_model = build_sam2(config_name, checkpoint_path, device=self.device, apply_postprocessing=False)
            self.mask_generator = SAM2AutomaticMaskGenerator(self.sam_model)
            print("SAM2 Loaded successfully.")
        except Exception as e:
            print(f"Error loading SAM2: {e}")
            self.mask_generator = None

    def clean_image(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        cleaned = cv2.bilateralFilter(gray, 9, 75, 75)
        thresh = cv2.adaptiveThreshold(cleaned, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY_INV, 31, 10)
        kernel_clean = np.ones((3,3), np.uint8)
        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_clean, iterations=2)
        kernel_fill = np.ones((5,5), np.uint8)
        closed = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel_fill, iterations=1)
        if self.debug:
            cv2.imwrite(os.path.join(self.output_dir, "debug_01_cleaned.jpg"), closed)
        return closed

    def _filter_and_merge_walls(self, lines):
        if lines is None: return []
        horizontal = []
        vertical = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
            if angle < -90: angle += 180
            if angle > 90: angle -= 180
            if abs(angle) < 5:
                horizontal.append([x1, y1, x2, y2])
            elif abs(abs(angle) - 90) < 5:
                vertical.append([x1, y1, x2, y2])
        
        def merge_lines(segments, is_vertical=False):
            if not segments: return []
            idx_p = 0 if is_vertical else 1 
            idx_s = 1 if is_vertical else 0
            segments.sort(key=lambda l: (l[idx_p], l[idx_s]))
            merged = []
            curr = segments[0]
            for next_seg in segments[1:]:
                if abs(curr[idx_p] - next_seg[idx_p]) < 20: 
                    if next_seg[idx_s] <= curr[idx_s+2] + 40: 
                        curr[idx_s+2] = max(curr[idx_s+2], next_seg[idx_s+2])
                        curr[idx_p] = (curr[idx_p] + next_seg[idx_p]) // 2
                        curr[idx_p+2] = curr[idx_p]
                    else:
                        merged.append(curr)
                        curr = next_seg
                else:
                    merged.append(curr)
                    curr = next_seg
            merged.append(curr)
            return merged

        final_h = merge_lines(horizontal, is_vertical=False)
        final_v = merge_lines(vertical, is_vertical=True)
        
        processed_walls = []
        for w in final_h + final_v:
            length = math.sqrt((w[2]-w[0])**2 + (w[3]-w[1])**2)
            if length > 40:
                processed_walls.append((w[0], w[1], w[2], w[3], 0.2))
        return processed_walls

    def _close_doors_virtual(self, binary_map, doors):
        closed_map = binary_map.copy()
        for door_cnt in doors:
            x, y, w, h = cv2.boundingRect(door_cnt)
            if w > h: cv2.line(closed_map, (x, y + h//2), (x + w, y + h//2), 255, 3)
            else: cv2.line(closed_map, (x + w//2, y), (x + w//2, y + h), 255, 3)
        return closed_map

    def _detect_doors_heuristic(self, binary_map):
        doors = []
        cnts, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < 50 or area > 5000: continue
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area == 0: continue
            solidity = float(area)/hull_area
            x,y,w,h = cv2.boundingRect(cnt)
            aspect_ratio = float(w)/h
            if solidity < 0.7: doors.append(cnt)
            elif (aspect_ratio > 3 or aspect_ratio < 0.33) and solidity > 0.8: doors.append(cnt)
        return doors

    def _recover_rooms_from_walls(self, shape, walls_list):
        h, w = shape
        wall_map = np.zeros((h, w), dtype=np.uint8)
        thickness = int(min(h, w) * 0.02)
        if thickness < 5: thickness = 5
        for (x1, y1, x2, y2, _) in walls_list:
            cv2.line(wall_map, (int(x1), int(y1)), (int(x2), int(y2)), 255, thickness)
        gap_size = int(max(h, w) * 0.05)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (gap_size, gap_size))
        closed_map = cv2.morphologyEx(wall_map, cv2.MORPH_CLOSE, kernel)
        space_map = cv2.bitwise_not(closed_map)
        cnts, hierarchy = cv2.findContours(space_map, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        recovered_rooms = []
        total_area = h * w
        if hierarchy is not None:
            for i, cnt in enumerate(cnts):
                area = cv2.contourArea(cnt)
                if area > (total_area * 0.01) and area < (total_area * 0.90):
                    recovered_rooms.append(cnt)
        return recovered_rooms

    def _detect_with_yolo(self, image):
        """Runs inference using YOLOv8-Seg."""
        print("Running YOLOv8 Inference...")
        results = self.yolo_model(image, verbose=False)
        result = results[0]
        
        output = {"walls": [], "rooms": [], "furniture": [], "doors": [], "windows": []}
        
        if result.masks:
            masks = result.masks.data.cpu().numpy()
            boxes = result.boxes.data.cpu().numpy()
            
            if masks.shape[1:] != image.shape[:2]:
                masks_resized = []
                for m in masks:
                    masks_resized.append(cv2.resize(m, (image.shape[1], image.shape[0])))
                masks = np.array(masks_resized)

            for i, box in enumerate(boxes):
                cls_id = int(box[5])
                conf = box[4]
                if conf < 0.25: continue
                
                mask = (masks[i] > 0.5).astype(np.uint8) * 255
                cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not cnts: continue
                cnt = cnts[0]
                
                if cls_id == 0: # Wall
                    lines = cv2.HoughLinesP(mask, 1, np.pi/180, 20, minLineLength=10, maxLineGap=5)
                    output["walls"].extend(self._filter_and_merge_walls(lines))
                elif cls_id == 1: output["windows"].append(cnt)
                elif cls_id == 2: output["doors"].append(cnt)
                elif cls_id == 3: output["rooms"].append(cnt)
                else: output["furniture"].append(cnt)
        return output

    def detect(self, image):
        # 1. YOLO (Priority)
        if self.model_type == "yolo" and self.yolo_model:
            try: return self._detect_with_yolo(image)
            except Exception as e: print(f"YOLO Failed: {e}")

        # --- FALLBACK PIPELINE ---
        binary_map = self.clean_image(image)
        img_h, img_w = binary_map.shape
        total_area = img_h * img_w
        
        walls = []
        rooms = []
        furniture = []
        doors = []
        windows = []

        # Wall Detection
        min_len = int(max(img_h, img_w) * 0.03) 
        wall_map = cv2.dilate(binary_map, np.ones((3,3), np.uint8), iterations=1)
        raw_lines = cv2.HoughLinesP(wall_map, 1, np.pi/180, threshold=50, 
                                minLineLength=min_len, maxLineGap=30)
        walls = self._filter_and_merge_walls(raw_lines)

        # Doors
        doors = self._detect_doors_heuristic(binary_map)
        room_detection_map = self._close_doors_virtual(binary_map, doors)
        room_detection_img = cv2.cvtColor(room_detection_map, cv2.COLOR_GRAY2BGR)

        # SAM2 / Heuristic
        if self.mask_generator:
            try:
                masks = self.mask_generator.generate(room_detection_img)
                masks = sorted(masks, key=lambda x: x['area'], reverse=True)
                for mask_data in masks:
                    area = mask_data['area']
                    seg = mask_data['segmentation'].astype(np.uint8) * 255
                    cnts, _ = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if not cnts: continue
                    cnt = cnts[0]
                    if area > (total_area * 0.015) and area < (total_area * 0.95):
                        rooms.append(cnt)
                    elif area > (total_area * 0.001) and area < (total_area * 0.015):
                        x,y,w,h = cv2.boundingRect(cnt)
                        ar = float(w)/h
                        if 0.5 < ar < 3.0: furniture.append(cnt)
            except: pass

        # Logic Recovery
        if len(rooms) < 2 and len(walls) > 4:
            rooms = self._recover_rooms_from_walls((img_h, img_w), walls)

        # Windows
        if len(walls) > 0:
            walls_mask = np.zeros_like(binary_map)
            for w in walls: cv2.line(walls_mask, (int(w[0]), int(w[1])), (int(w[2]), int(w[3])), 255, 5)
            candidates, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in candidates:
                area = cv2.contourArea(cnt)
                if area < 50: continue
                mask_temp = np.zeros_like(binary_map)
                cv2.drawContours(mask_temp, [cnt], -1, 255, -1)
                if cv2.countNonZero(cv2.bitwise_and(mask_temp, walls_mask)) > 0:
                    x,y,w,h = cv2.boundingRect(cnt)
                    if float(w)/h > 3 or float(w)/h < 0.33: windows.append(cnt)

        return {"walls": walls, "rooms": rooms, "furniture": furniture, "doors": doors, "windows": windows}

class SAM2FloorPlanDetector(FloorPlanDetector):
    pass
