# File: main.py
# Version: 1.2.0
# Last Updated: 2025-12-31
# Description: Main entry point. Handles arguments, loads detection models (YOLO/SAM2/Deep), 
# runs topology analysis, visualizes results with legends/room numbers, and triggers IFC generation.

import os
import argparse
import logging
from datetime import datetime
import cv2
import sys
import glob
import traceback
import numpy as np

# --- PATH SETUP ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

sam2_path = os.path.join(parent_dir, "sam2")
if os.path.exists(sam2_path):
    sys.path.append(sam2_path)
sys.path.insert(0, parent_dir)
sys.path.append(current_dir)

from logic.detector import FloorPlanDetector, SAM2FloorPlanDetector
from logic.topology import TopologyAnalyzer
from bim.ifc_builder import IFCBuilder

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger()

def get_config_for_checkpoint(ckpt_path):
    ckpt_name = os.path.basename(ckpt_path).lower()
    prefix = "configs/sam2.1/"
    if "tiny" in ckpt_name: return prefix + "sam2.1_hiera_t.yaml"
    elif "small" in ckpt_name: return prefix + "sam2.1_hiera_s.yaml"
    elif "base" in ckpt_name or "b_plus" in ckpt_name: return prefix + "sam2.1_hiera_b+.yaml"
    elif "large" in ckpt_name: return prefix + "sam2.1_hiera_l.yaml"
    return prefix + "sam2.1_hiera_l.yaml"

def draw_legend(image):
    """Draws a color legend on the top-left of the image."""
    legend_items = [
        ("Walls", (0, 0, 255)),      # Red
        ("Rooms", (0, 255, 0)),      # Green
        ("Furniture", (255, 255, 0)),# Cyan
        ("Windows", (255, 0, 255))   # Magenta
    ]
    
    # Setup background
    x, y = 10, 10
    w, h = 150, len(legend_items) * 30 + 10
    cv2.rectangle(image, (x, y), (x + w, y + h), (255, 255, 255), -1)
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 0), 1)
    
    y_offset = y + 25
    for text, color in legend_items:
        cv2.rectangle(image, (x + 10, y_offset - 15), (x + 30, y_offset), color, -1)
        cv2.putText(image, text, (x + 40, y_offset - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        y_offset += 30
    return image

def main():
    try:
        parser = argparse.ArgumentParser(description="Convert 2D Floor Plan to IFC")
        parser.add_argument("--input", default="floor_plan.jpg", help="Path to input image")
        parser.add_argument("--out_dir", default="outputs", help="Directory for results")
        parser.add_argument("--debug", action="store_true", default=True, help="Save intermediate debugging images")
        
        # Models
        parser.add_argument("--deep_model", default=None, help="Path to Deep Learning Model (.pt)")
        parser.add_argument("--model_type", default="auto", choices=["auto", "yolo", "deep", "sam"], help="Type of deep model")
        
        # SAM2
        parser.add_argument("--use_sam", action="store_true", default=True, help="Attempt to use SAM2 (if model_type is sam or auto-fallback)")
        parser.add_argument("--sam_conf", default=None, help="SAM2 Config")
        parser.add_argument("--sam_ckpt", default=None, help="SAM2 Checkpoint")
        
        args = parser.parse_args()

        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(args.out_dir, f"run_{timestamp}")
            os.makedirs(output_path, exist_ok=True)
            logger.info(f"--- Output Directory Created: {output_path} ---")
        except OSError as e:
            logger.error(f"Failed to create output directory: {e}")
            return

        if not os.path.exists(args.input):
            logger.error(f"Error: Input file '{args.input}' not found.")
            return
        
        logger.info(f"Processing: {args.input}")
        original_img = cv2.imread(args.input)
        
        # 1. DETECTION PHASE
        results = { "walls": [], "rooms": [], "furniture": [], "doors": [], "windows": [] }
        detector_args = { 
            "debug_mode": args.debug, 
            "output_dir": output_path,
            "deep_model_path": args.deep_model,
            "model_type": args.model_type
        }

        # Setup SAM2 Configs even if using YOLO (as fallback)
        if args.use_sam:
            try:
                checkpoint = args.sam_ckpt
                # Auto-find logic
                if checkpoint and os.path.isdir(checkpoint):
                    possibles = glob.glob(os.path.join(checkpoint, "*.pt"))
                    if possibles:
                        possibles.sort(key=lambda p: 0 if "large" in p else 1)
                        checkpoint = possibles[0]
                if not checkpoint and os.path.exists(sam2_path):
                    possibles = glob.glob(os.path.join(sam2_path, "**", "*tiny*.pt"), recursive=True)
                    if not possibles: possibles = glob.glob(os.path.join(sam2_path, "**", "*.pt"), recursive=True)
                    if possibles: checkpoint = possibles[0]

                if checkpoint and os.path.exists(checkpoint):
                    config = args.sam_conf
                    if config and (config.endswith(".pt") or config.endswith(".pth")): config = None
                    if config:
                        if "sam2.1" in config and not config.startswith("configs/"):
                            config = f"configs/sam2.1/{os.path.basename(config)}"
                        elif "sam2" in config and "sam2.1" not in config and not config.startswith("configs/"):
                            config = f"configs/sam2/{os.path.basename(config)}"
                    
                    ckpt_basename = os.path.basename(checkpoint)
                    if "sam2.1" in ckpt_basename:
                        if config and "sam2.1" not in config: config = None 
                    if not config: config = get_config_for_checkpoint(checkpoint)

                    logger.info(f"SAM2 Configured: {os.path.basename(checkpoint)}")
                    detector_args["config_name"] = config
                    detector_args["checkpoint_path"] = checkpoint
            except Exception: pass

        detector = SAM2FloorPlanDetector(**detector_args)
        results = detector.detect(original_img)

        # 2. TOPOLOGY
        try:
            logger.info("--- Topological Analysis ---")
            topology = TopologyAnalyzer(results['walls'], results['rooms'], results['doors'], results['windows'])
            topology.analyze()
            topology.print_report()
        except: pass

        # 3. VISUALIZATION
        logger.info(f"Rooms: {len(results['rooms'])}, Walls: {len(results['walls'])}, Furniture: {len(results['furniture'])}")
        vis_img = original_img.copy()
        for i, cnt in enumerate(results["rooms"]):
            cv2.drawContours(vis_img, [cnt], -1, (0, 255, 0), 2)
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cv2.putText(vis_img, str(i + 1), (int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        cv2.drawContours(vis_img, results["furniture"], -1, (255, 255, 0), 2)
        cv2.drawContours(vis_img, results["windows"], -1, (255, 0, 255), 2)
        for w in results["walls"]:
            cv2.line(vis_img, (int(w[0]), int(w[1])), (int(w[2]), int(w[3])), (0, 0, 255), 3)

        vis_img = draw_legend(vis_img)
        cv2.imwrite(os.path.join(output_path, "final_output_marked.jpg"), vis_img)

        # 4. IFC
        ifc_filename = os.path.join(output_path, "model.ifc")
        logger.info(f"--- Creating IFC: {ifc_filename} ---")
        try:
            builder = IFCBuilder(output_dir=output_path)
            builder.create_project("FloorPlanProject")
            for w in results["walls"]: builder.add_wall(w[0], w[1], w[2], w[3], w[4])
            for i, r in enumerate(results["rooms"]): builder.add_space(r, f"Room_{i+1}")
            for i, f in enumerate(results["furniture"]): builder.add_furniture(f, f"Furn_{i+1}")
            for i, w in enumerate(results["windows"]):
                x,y,w_w,h_w = cv2.boundingRect(w)
                builder.add_window(x, y, f"Win_{i+1}")
            builder.save(ifc_filename)
            logger.info("IFC generation complete.")
        except Exception as e:
            logger.error(f"IFC Error: {e}")

    except Exception as e:
        logger.error(f"Error: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    main()
