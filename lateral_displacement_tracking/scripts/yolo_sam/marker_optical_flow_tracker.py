import os
import sys
import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from segment_anything import sam_model_registry, SamPredictor

# Add path to gelsight_tools utils
sys.path.insert(0, str(Path(__file__).resolve().parent / '../gelsight_tools'))
from utils import grayworld_white_balance, plot_marker_delta, generate_mask_and_corners


def parse_args():
    parser = argparse.ArgumentParser(
        description='YOLO + SAM optical flow tracker and recorder'
    )
    parser.add_argument('--camera', type=int, default=0,
                        help='Camera device ID')
    parser.add_argument('--output-dir', type=Path, default=Path.cwd() / 'output',
                        help='Directory for logs, images, and videos')
    parser.add_argument('--version', type=str, default='v1.0',
                        help='Version suffix for output files')
    parser.add_argument('--fps', type=float, default=20.0,
                        help='Frame rate for video recording')
    parser.add_argument('--codec', type=str, default='MJPG',
                        help='FourCC codec for video writer')
    parser.add_argument('--win-size', type=int, default=51,
                        help='Search window size (pixels)')
    parser.add_argument('--max-level', type=int, default=1,
                        help='Max pyramid levels for LK tracker')
    parser.add_argument('--clahe-clip', type=float, default=8.0,
                        help='CLAHE clip limit')
    parser.add_argument('--clahe-grid', type=int, default=18,
                        help='CLAHE tile grid size')
    return parser.parse_args()


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    return logging.getLogger(__name__)


def remove_shadow(frame: np.ndarray, clahe) -> np.ndarray:
    balanced = grayworld_white_balance(frame)
    gray = cv2.cvtColor(balanced, cv2.COLOR_BGR2GRAY)
    enhanced = clahe.apply(gray)
    return enhanced


def start_video_writer(path: Path, fourcc: int, fps: float, size: tuple) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    if not writer.isOpened():
        raise IOError(f"Could not open video writer for {path}")
    return writer


def main():
    args = parse_args()
    logger = setup_logging()

    # Prepare directories
    out_dir = args.output_dir
    video_dir = out_dir / 'videos'
    img_dir = out_dir / 'images'
    shift_dir = out_dir / 'marker_shift'
    for d in [video_dir, img_dir, shift_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Initialize camera
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        logger.error('Failed to open camera %d', args.camera)
        sys.exit(1)

    # Read reference frame
    ret, ref_bgr = cap.read()
    if not ret:
        logger.error('Failed to read reference frame')
        sys.exit(1)

    # Setup CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=args.clahe_clip,
        tileGridSize=(args.clahe_grid, args.clahe_grid)
    )

    # Preprocess reference
    ref_gray = remove_shadow(ref_bgr, clahe)

    # Generate mask and initial keypoints
    ref_mask, p0 = generate_mask_and_corners(ref_bgr)
    p0 = p0.astype(np.float32)

    # Optical flow parameters
    lk_params = {
        'winSize': (args.win_size, args.win_size),
        'maxLevel': args.max_level,
        'criteria': (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    }

    # Recording variables
    recording = False
    video_writer = None
    fourcc = cv2.VideoWriter_fourcc(*args.codec)
    h, w = ref_bgr.shape[:2]
    version = args.version
    fps = args.fps

    retention_log = []
    fb_error_log = []
    frame_idx = 0

    cv2.namedWindow('Tracker', cv2.WINDOW_NORMAL)
    logger.info('Starting main loop')

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            logger.info('End of stream')
            break

        frame_gray = remove_shadow(frame_bgr, clahe)

        # Forward flow
        p1, st, err = cv2.calcOpticalFlowPyrLK(
            ref_gray, frame_gray, p0, None, **lk_params
        )
        valid = st.flatten() == 1
        k0 = p0[valid]
        k1 = p1[valid]

        # Retention
        retention = len(k0) / len(p0) if p0.size else 0
        retention_log.append(retention)

        # Backward flow
        p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(
            frame_gray, ref_gray, k1, None, **lk_params
        )
        valid_back = st2.flatten() == 1
        fb_errs = np.linalg.norm(p0_back[valid_back] - k0[valid_back], axis=1)
        fb_error = float(np.mean(fb_errs)) if fb_errs.size else 0.0
        fb_error_log.append(fb_error)

        # Save shifts
        shifts = np.hstack((k0, (k1 - k0)))
        np.savetxt(shift_dir / f"{frame_idx:04d}_{version}.txt", shifts, fmt='%.4f')

        # Visualization
        vis = plot_marker_delta(frame_bgr, k1, (k1 - k0), scale=6)
        cv2.imshow('Tracker', vis)
        logger.info('[%04d] Retention: %.1f%%, FB error: %.3f',
                    frame_idx, retention * 100, fb_error)

        # Record
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            save_path = img_dir / f"{frame_idx:04d}_{version}.png"
            cv2.imwrite(str(save_path), vis)
            logger.info('Image saved to %s', save_path)
        elif key == ord(' '):  # Toggle recording
            recording = not recording
            if recording:
                video_path = video_dir / f"tracking_{version}.avi"
                video_writer = start_video_writer(video_path, fourcc, fps, (w, h))
                logger.info('Recording to %s', video_path)
            else:
                video_writer.release()
                logger.info('Recording stopped')

        if recording and video_writer:
            video_writer.write(vis)

        frame_idx += 1

    # Cleanup
    if video_writer:
        video_writer.release()
    cap.release()
    cv2.destroyAllWindows()

    # Save logs
    np.savetxt(out_dir / f"retention_{version}.txt", np.array(retention_log), fmt='%.4f')
    np.savetxt(out_dir / f"fb_error_{version}.txt", np.array(fb_error_log), fmt='%.4f')
    logger.info('Logs and outputs saved in %s', out_dir)


if __name__ == '__main__':
    main()
