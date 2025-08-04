#!/usr/bin/env python3
"""grid_preprocess.py

Batch preprocessor for grid images:
- Illumination correction (grey‑world)
- Speckle removal
- CLAHE contrast enhancement
- Unsharp mask sharpening
- Border cropping
- Binary mask creation

Usage:
    python grid_preprocess.py
"""

from __future__ import annotations
from pathlib import Path
import argparse
import logging

import cv2
import numpy as np


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    return logging.getLogger(__name__)


def correct_illumination(frame: np.ndarray, crop_margin: float) -> np.ndarray:
    h, w = frame.shape[:2]
    y0, y1 = int(crop_margin*h), int((1-crop_margin)*h)
    x0, x1 = int(crop_margin*w), int((1-crop_margin)*w)
    crop = frame[y0:y1, x0:x1]

    # grey-world gains
    b, g, r = [np.mean(c) + 1e-6 for c in cv2.split(crop)]
    avg = (b + g + r) / 3.0
    wb = frame.astype(np.float32)
    wb[:,:,0] *= avg/b
    wb[:,:,1] *= avg/g
    wb[:,:,2] *= avg/r
    return np.clip(wb, 0, 255).astype(np.uint8)


def remove_speckles(gray: np.ndarray, kernel_size: int) -> np.ndarray:
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)


def enhance_contrast(gray: np.ndarray, clip_limit: float) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8,8))
    return clahe.apply(gray)


def sharpen(gray: np.ndarray, radius: float, amount: float) -> np.ndarray:
    if amount <= 0:
        return gray.copy()
    blurred = cv2.GaussianBlur(gray, (0,0), radius)
    sharp = cv2.addWeighted(gray, 1+amount, blurred, -amount, 0)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def crop_border(img: np.ndarray, percent: float) -> np.ndarray:
    h, w = img.shape[:2]
    dy, dx = int(percent*h), int(percent*w)
    return img[dy:h-dy, dx:w-dx]


def create_mask(gray: np.ndarray) -> np.ndarray:
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    kernel = np.ones((6,6), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=3)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    if areas.size == 0:
        return mask
    med = float(np.median(areas))
    keep = (areas >= 0.3*med)
    filtered = np.zeros_like(mask)
    for idx, comp in enumerate(keep, start=1):
        if comp:
            filtered[labels==idx] = 255
    return filtered


def process_file(path: Path, out_dir: Path, crop_pct: float,
                 illum_margin: float, speckle_k: int,
                 clahe_clip: float, sharp_r: float, sharp_amt: float) -> None:
    logger = logging.getLogger()
    logger.info("Processing %s", path.name)

    img = cv2.imread(str(path))
    if img is None:
        logger.warning("Skipping unreadable file: %s", path)
        return

    # pipeline
    wb = correct_illumination(img, illum_margin)
    gray = cv2.cvtColor(wb, cv2.COLOR_BGR2GRAY)
    speck = remove_speckles(gray, speckle_k)
    cont = enhance_contrast(speck, clahe_clip)
    sharp = sharpen(cont, sharp_r, sharp_amt)
    cropped = crop_border(sharp, crop_pct)
    mask = create_mask(cropped)

    out_dir.mkdir(parents=True, exist_ok=True)
    proc_path = out_dir / f"{path.stem}_processed.png"
    mask_path = out_dir / f"{path.stem}_mask.png"
    cv2.imwrite(str(proc_path), cropped)
    cv2.imwrite(str(mask_path), mask)


def main():
    parser = argparse.ArgumentParser(description="Batch grid image preprocessing")
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="Folder of input images")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Folder for processed outputs")
    parser.add_argument("--ext", type=str, default=".png",
                        help="Image file extension filter")
    parser.add_argument("--crop-pct", type=float, default=0.10,
                        help="Border crop percentage")
    parser.add_argument("--illum-margin", type=float, default=0.10,
                        help="Fractional margin for illumination correction")
    parser.add_argument("--speckle-k", type=int, default=2,
                        help="Kernel size for speckle removal")
    parser.add_argument("--clahe-clip", type=float, default=7.0,
                        help="CLAHE clip limit")
    parser.add_argument("--sharp-r", type=float, default=10.0,
                        help="Sharpen Gaussian blur sigma")
    parser.add_argument("--sharp-amt", type=float, default=1.0,
                        help="Sharpen amount")
    args = parser.parse_args()

    logger = setup_logging()

    paths = sorted(args.input_dir.glob(f"*{args.ext}"))
    if not paths:
        logger.error("No images found in %s with extension %s", args.input_dir, args.ext)
        return

    for path in paths:
        process_file(path, args.output_dir, args.crop_pct,
                     args.illum_margin, args.speckle_k,
                     args.clahe_clip, args.sharp_r, args.sharp_amt)

if __name__ == "__main__":
    main()
