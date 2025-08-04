import shutil
from pathlib import Path

import cv2
import numpy as np
from skimage import measure

__all__ = [
    'refresh_dir', 'grayworld_white_balance', 'find_marker', 'find_marker_centers',
    'find_marker_props', 'find_grid_squares', 'plot_displacements', 'plot_centers'
]


def refresh_dir(dirpath: Path) -> None:
    """
    Delete and recreate a directory.

    Args:
        dirpath: Path to the directory to refresh.
    """
    if dirpath.exists():
        shutil.rmtree(dirpath)
    dirpath.mkdir(parents=True, exist_ok=True)


def grayworld_white_balance(frame: np.ndarray, crop_margin: float = 0.1) -> np.ndarray:
    """
    Apply gray-world white balance to an RGB image.

    Args:
        frame: HxWx3 RGB image (uint8).
        crop_margin: Fractional margin to exclude from stats.

    Returns:
        White-balanced RGB image.
    """
    h, w = frame.shape[:2]
    y0, y1 = int(crop_margin * h), int((1 - crop_margin) * h)
    x0, x1 = int(crop_margin * w), int((1 - crop_margin) * w)
    crop = frame[y0:y1, x0:x1]

    eps = 1e-6
    avg = np.mean(crop.reshape(-1, 3), axis=0) + eps
    gray_avg = avg.mean()

    wb = frame.astype(np.float32)
    for c in range(3):
        wb[..., c] *= gray_avg / avg[c]
    return np.clip(wb, 0, 255).astype(np.uint8)


def find_marker(
    frame: np.ndarray,
    morph_open_size: int = 5,
    morph_close_size: int = 5,
    dilate_size: int = 5,
    mask_range: tuple[int, int] = (150, 255),
    min_value: int = 70,
    open_iter: int = 1,
    close_iter: int = 2,
    dilate_iter: int = 1
) -> np.ndarray:
    """
    Segment marker blobs in an RGB image.

    Args:
        frame: HxWx3 RGB image.
        morph_open_size: Kernel size for opening.
        morph_close_size: Kernel size for closing.
        dilate_size: Kernel size for dilation.
        mask_range: Intensity range for blur-based mask.
        min_value: Threshold on HSV value channel.
        open_iter: Opening iterations.
        close_iter: Closing iterations.
        dilate_iter: Dilation iterations.

    Returns:
        Binary mask (0/255 uint8) of detected markers.
    """
    # grayscale and V channel
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    hsv_v = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)[..., 2]

    # blur subtract
    blur = cv2.GaussianBlur(gray, (15, 15), 5)
    diff = blur - gray + 128
    mask1 = (diff >= mask_range[0]) & (diff <= mask_range[1])
    mask2 = hsv_v < min_value
    mask = np.uint8((mask1 | mask2) * 255)

    # morphology
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_open_size,)*2)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_close_size,)*2)
    k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size,)*2)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=open_iter)
    if dilate_iter > 0:
        mask = cv2.dilate(mask, k_dilate, iterations=dilate_iter)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=close_iter)
    return mask


def find_marker_centers(marker_mask: np.ndarray) -> list[list[float]]:
    """
    Compute centroids of connected components in a binary mask.

    Args:
        marker_mask: HxW binary mask.

    Returns:
        List of [x, y] centroids.
    """
    labels = measure.label(marker_mask)
    props = measure.regionprops(labels)
    return [[p.centroid[1], p.centroid[0]] for p in props]


def find_marker_props(marker_mask: np.ndarray) -> list[measure._regionprops.RegionProps]:
    """
    Return skimage region props for mask components.
    """
    labels = measure.label(marker_mask)
    return measure.regionprops(labels)


def find_grid_squares(
    frame: np.ndarray,
    clahe_clip: float = 4.0,
    clahe_grid: tuple[int, int] = (18, 18),
    thr_method: str = 'percentile',
    thr_value: float = 85.0,
    invert: bool = False,
    morph_close: tuple[int, int] = (6, 6),
    close_iter: int = 3,
    morph_open: tuple[int, int] = (6, 6),
    open_iter: int = 2,
    min_area: int = 900,
    max_area: int = 9000,
    max_aspect: float = 2.0
) -> np.ndarray:
    """
    Detect roughly square grid cells in a grayscale or RGB image.

    Returns a binary mask of kept regions.
    """
    # to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) if frame.ndim == 3 else frame.copy()

    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=clahe_grid)
    eq = clahe.apply(gray)

    # threshold
    if thr_method == 'percentile':
        thresh = np.percentile(eq, thr_value)
    elif thr_method == 'otsu':
        _, thresh = cv2.threshold(eq, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    else:
        thresh = thr_value
    flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, mask = cv2.threshold(eq, int(thresh), 255, flag)

    # morphology
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, morph_close)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, morph_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=close_iter)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=open_iter)

    # filter by area and aspect
    out = np.zeros_like(mask)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        area = cv2.contourArea(c)
        if not (min_area < area < max_area):
            continue
        x, y, w, h = cv2.boundingRect(c)
        ar = max(w, h) / max(1.0, min(w, h))
        if ar > max_aspect:
            continue
        cv2.drawContours(out, [c], -1, 255, -1)
    return out


def plot_centers(
    image: np.ndarray,
    centers: list[list[float]],
    color: tuple[int, int, int] = (0, 255, 0),
    radius: int = 3
) -> np.ndarray:
    """
    Draw circles at given centers on an image.

    Args:
        image: HxW or HxWx3 array.
        centers: List of [x, y] coordinates.
    """
    out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    for x, y in centers:
        cv2.circle(out, (int(x), int(y)), radius, color, -1)
    return out


def plot_displacements(
    image: np.ndarray,
    starts: np.ndarray,
    deltas: np.ndarray,
    color_pt: tuple[int, int, int] = (0, 255, 0),
    color_arrow: tuple[int, int, int] = (255, 0, 0),
    scale: float = 1.0
) -> np.ndarray:
    """
    Draw displacement vectors from starts by deltas scaled on an image.
    """
    out = image.copy()
    for (x, y), (dx, dy) in zip(starts, deltas):
        p0 = (int(x), int(y))
        p1 = (int(x + dx*scale), int(y + dy*scale))
        cv2.circle(out, p0, 3, color_pt, -1)
        cv2.arrowedLine(out, p0, p1, color_arrow, 2, tipLength=0.2)
    return out
