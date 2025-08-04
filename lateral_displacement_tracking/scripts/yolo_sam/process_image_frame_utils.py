import argparse
import cv2
import numpy as np
import torch
from pathlib import Path
from ultralytics import YOLO
from segment_anything import sam_model_registry, SamPredictor


def load_models(yolo_weights: Path, sam_weights: Path, sam_variant: str, device: str):
    """
    Load YOLO and SAM models onto the specified device.
    """
    yolo_model = YOLO(str(yolo_weights)).to(device)
    sam_model = sam_model_registry[sam_variant](checkpoint=str(sam_weights)).to(device)
    sam_predictor = SamPredictor(sam_model)
    return yolo_model, sam_predictor


def process_frame_centroids(image_rgb: np.ndarray, yolo_model, sam_predictor,
                             conf: float, iou: float):
    """
    Run YOLO detection and SAM segmentation to produce a combined mask and object centroids.
    """
    results = yolo_model(image_rgb, conf=conf, iou=iou)[0]
    sam_predictor.set_image(image_rgb)

    h, w = image_rgb.shape[:2]
    full_mask = np.zeros((h, w), dtype=np.uint8)
    centroids = []

    for box in results.boxes.xyxy.cpu().numpy():
        x1, y1, x2, y2 = map(int, box)
        masks, _, _ = sam_predictor.predict(
            box=np.array([x1, y1, x2, y2]),
            multimask_output=False
        )
        mask = masks[0].astype(np.uint8)
        full_mask = np.logical_or(full_mask, mask).astype(np.uint8)

        M = cv2.moments(mask)
        if M["m00"]:
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            centroids.append([cx, cy])

    return (full_mask * 255).astype(np.uint8), np.array(centroids, dtype=np.float32)


def process_frame_corners(image_rgb: np.ndarray, yolo_model, sam_predictor,
                          conf: float, iou: float):
    """
    Run YOLO detection and SAM segmentation to produce a combined mask and object bounding-corners.
    """
    results = yolo_model(image_rgb, conf=conf, iou=iou)[0]
    sam_predictor.set_image(image_rgb)

    h, w = image_rgb.shape[:2]
    full_mask = np.zeros((h, w), dtype=np.uint8)
    corners = []

    for box in results.boxes.xyxy.cpu().numpy():
        x1, y1, x2, y2 = map(int, box)
        masks, _, _ = sam_predictor.predict(
            box=np.array([x1, y1, x2, y2]),
            multimask_output=False
        )
        mask = masks[0].astype(np.uint8)
        full_mask = np.logical_or(full_mask, mask).astype(np.uint8)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        x, y, w_box, h_box = cv2.boundingRect(c)
        corners.extend([
            [x, y],
            [x + w_box, y],
            [x + w_box, y + h_box],
            [x, y + h_box],
        ])

    return (full_mask * 255).astype(np.uint8), np.array(corners, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(
        description="Generate binary masks and feature points using YOLOv8 + SAM"
    )
    parser.add_argument("--yolo-weights", type=Path, required=True,
                        help="Path to YOLOv8 .pt weights file")
    parser.add_argument("--sam-weights", type=Path, required=True,
                        help="Path to SAM .pth checkpoint file")
    parser.add_argument("--sam-variant", choices=["vit_b", "vit_l", "vit_h"],
                        default="vit_h", help="SAM model variant")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Compute device")
    parser.add_argument("--conf-thresh", type=float, default=0.4,
                        help="YOLO detection confidence threshold")
    parser.add_argument("--iou-thresh", type=float, default=0.1,
                        help="YOLO NMS IoU threshold")
    parser.add_argument("--mode", choices=["centroids", "corners"], default="centroids",
                        help="Output centroids or corners")
    parser.add_argument("--input-image", type=Path, required=True,
                        help="Input RGB image path")
    parser.add_argument("--output-mask", type=Path, default=Path("mask.png"),
                        help="Path to save binary mask PNG")
    parser.add_argument("--output-points", type=Path, default=Path("points.npy"),
                        help="Path to save output points as .npy")
    args = parser.parse_args()

    yolo_model, sam_predictor = load_models(
        args.yolo_weights, args.sam_weights, args.sam_variant, args.device
    )
    image_bgr = cv2.imread(str(args.input_image))
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    if args.mode == "centroids":
        mask, points = process_frame_centroids(
            image_rgb, yolo_model, sam_predictor, args.conf_thresh, args.iou_thresh
        )
    else:
        mask, points = process_frame_corners(
            image_rgb, yolo_model, sam_predictor, args.conf_thresh, args.iou_thresh
        )

    args.output_mask.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output_mask), mask)
    np.save(str(args.output_points), points)
    print(f"Mask saved to {args.output_mask}")
    print(f"Points saved to {args.output_points}")


if __name__ == "__main__":
    main()
