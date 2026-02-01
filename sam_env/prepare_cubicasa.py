# File: prepare_cubicasa.py
# Version: 1.0.0
# Last Updated: 2025-12-31
# Description: Converts raw CubiCasa5K dataset into YOLOv8 Segmentation Format.
# Removes leading slashes from file paths and parses SVG annotations.

import os
import shutil
import numpy as np
import xml.etree.ElementTree as ET
from tqdm import tqdm
import cv2

# --- CONFIGURATION ---
RAW_DATA_ROOT = "cubicasa5k"
OUTPUT_ROOT = "cubicasa_yolo_format"

CLASS_MAP = { 'Wall': 0, 'Window': 1, 'Door': 2, 'Room': 3, 'Furniture': 4 }
SVG_TO_YOLO = {
    'Wall': 'Wall', 'Window': 'Window', 'Door': 'Door',
    'Space': 'Room', 'FixedFurniture': 'Furniture', 'MovableFurniture': 'Furniture'
}

def parse_svg_polygon(poly_str):
    points = []
    cleaned_str = poly_str.replace(',', ' ')
    raw_coords = cleaned_str.split()
    for i in range(0, len(raw_coords), 2):
        if i + 1 < len(raw_coords):
            x = float(raw_coords[i])
            y = float(raw_coords[i+1])
            points.append([x, y])
    return np.array(points)

def normalize_coords(points, img_w, img_h):
    points = points.astype(float)
    points[:, 0] /= img_w
    points[:, 1] /= img_h
    points = np.clip(points, 0, 1)
    return points.flatten()

def process_split(split_name, txt_file):
    img_dir = os.path.join(OUTPUT_ROOT, 'images', split_name)
    lbl_dir = os.path.join(OUTPUT_ROOT, 'labels', split_name)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    txt_path = os.path.join(RAW_DATA_ROOT, txt_file)
    if not os.path.exists(txt_path):
        print(f"Warning: {txt_path} not found.")
        return

    with open(txt_path, 'r') as f:
        folders = [line.strip().lstrip('/') for line in f.readlines()]

    print(f"Processing {len(folders)} items for {split_name}...")
    success_count = 0
    for folder_rel_path in tqdm(folders):
        folder_path = os.path.join(RAW_DATA_ROOT, folder_rel_path)
        image_candidates = ["F1_scaled.png", "F1_original.png", "original.png"]
        image_path = None
        for cand in image_candidates:
            p = os.path.join(folder_path, cand)
            if os.path.exists(p):
                image_path = p
                break
        
        if not image_path: continue
        svg_path = os.path.join(folder_path, "model.svg")
        if not os.path.exists(svg_path): continue

        file_id = folder_rel_path.replace('/', '_')
        dest_img_path = os.path.join(img_dir, f"{file_id}.jpg")
        img = cv2.imread(image_path)
        if img is None: continue
        h, w = img.shape[:2]
        cv2.imwrite(dest_img_path, img)

        try:
            tree = ET.parse(svg_path)
            root = tree.getroot()
            yolo_labels = []
            for elem in root.iter():
                if elem.tag.endswith('g'):
                    elem_class = elem.attrib.get('class')
                    if elem_class in SVG_TO_YOLO:
                        class_id = CLASS_MAP[SVG_TO_YOLO[elem_class]]
                        for child in elem.iter():
                            if child.tag.endswith('polygon') or child.tag.endswith('polyline'):
                                points_str = child.attrib.get('points')
                                if points_str:
                                    points = parse_svg_polygon(points_str)
                                    if len(points) < 3: continue
                                    norm_points = normalize_coords(points, w, h)
                                    label_str = f"{class_id} " + " ".join(map(str, norm_points))
                                    yolo_labels.append(label_str)
            if yolo_labels:
                dest_lbl_path = os.path.join(lbl_dir, f"{file_id}.txt")
                with open(dest_lbl_path, 'w') as lf: lf.write("\n".join(yolo_labels))
                success_count += 1
        except Exception: pass
    print(f"Successfully processed {success_count} files for {split_name}.")

if __name__ == "__main__":
    if not os.path.exists(RAW_DATA_ROOT):
        print(f"Error: {RAW_DATA_ROOT} not found.")
    else:
        process_split('train', 'train.txt')
        process_split('val', 'val.txt')
        process_split('test', 'test.txt')
        print("Conversion Complete!")
