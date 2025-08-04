import argparse
import logging
import os
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from utils import find_marker, find_marker_centers, refresh_dir, plot_marker_delta


def parse_args():
    parser = argparse.ArgumentParser(
        description="Marker-based optical flow tracker using Lucas-Kanade"
    )
    # I/O
    parser.add_argument("--cam-id", type=int, default=0,
                        help="Camera device ID")
    parser.add_argument("--output-dir", type=Path, default=Path("marker_shift"),
                        help="Directory to save shift logs and images")
    parser.add_argument("--save-images", action="store_true",
                        help="Save annotated frames to an 'images' subfolder")
    # LK params
    parser.add_argument("--win-size", type=int, nargs=2, default=[15, 15],
                        help="Lucas-Kanade search window size")
    parser.add_argument("--max-level", type=int, default=2,
                        help="Max pyramid levels")
    # Morphology params
    parser.add_argument("--morph-op-size", type=int, default=5,
                        help="Opening structuring element size")
    parser.add_argument("--morph-op-iter", type=int, default=1,
                        help="Opening iterations")
    parser.add_argument("--morph-close-size", type=int, default=5,
                        help="Closing structuring element size")
    parser.add_argument("--morph-close-iter", type=int, default=1,
                        help="Closing iterations")
    parser.add_argument("--dilate-size", type=int, default=3,
                        help="Dilation structuring element size")
    parser.add_argument("--dilate-iter", type=int, default=0,
                        help="Dilation iterations")
    parser.add_argument("--marker-range", type=int, nargs=2, default=[145, 255],
                        help="Grayscale threshold range for marker segmentation")
    parser.add_argument("--value-threshold", type=int, default=90,
                        help="Minimum pixel value for marker mask")
    return parser.parse_args()


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    return logging.getLogger(__name__)


def main():
    args = parse_args()
    logger = setup_logging()

    # Prepare output directories
    out_dir = args.output_dir
    refresh_dir(out_dir)
    images_dir = out_dir / 'images'
    if args.save_images:
        images_dir.mkdir(parents=True, exist_ok=True)

    # Build morphological kernels
    morph_op = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                        (args.morph_op_size, args.morph_op_size))
    morph_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                        (args.morph_close_size, args.morph_close_size))
    dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                        (args.dilate_size, args.dilate_size))

    # Partial marker calibration function
    calib_fn = partial(
        find_marker,
        morphop_kernel=morph_op,
        morphclose_kernel=morph_close,
        dilate_kernel=dilate,
        mask_range=tuple(args.marker_range),
        min_value=args.value_threshold,
        morphop_iter=args.morph_op_iter,
        morphclose_iter=args.morph_close_iter,
        dilate_iter=args.dilate_iter
    )

    # Optical flow function
    lk_fn = partial(
        cv2.calcOpticalFlowPyrLK,
        winSize=tuple(args.win_size),
        maxLevel=args.max_level,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
    )

    # Open camera
    cap = cv2.VideoCapture(args.cam_id, cv2.CAP_DSHOW)
    if not cap.isOpened():
        logger.error('Failed to open camera %d', args.cam_id)
        return

    # Read reference frame
    ret, ref_img = cap.read()
    if not ret:
        logger.error('Failed to read reference frame')
        return
    ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)

    # Find markers in reference
    ref_mask = calib_fn(ref_img)
    p0 = np.array(find_marker_centers(ref_mask), dtype=np.float32)
    if p0.size == 0:
        logger.error('No markers detected in reference frame')
        return

    frame_idx = 0
    logger.info('Starting tracking loop')
    cv2.namedWindow('Tracker', cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            logger.info('End of stream')
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        p1, st, err = lk_fn(ref_gray, gray, p0, None)
        valid = st.flatten() == 1
        k0 = p0[valid]
        k1 = p1[valid]

        # Save shift data
        shifts = np.hstack((k0, k1 - k0))
        np.savetxt(out_dir / f"{frame_idx:04d}.txt", shifts, fmt='%.4f')

        # Visualization
        vis = plot_marker_delta(frame, k1, k1 - k0, scale=6)
        cv2.imshow('Tracker', vis)

        # Save image if requested
        if args.save_images:
            cv2.imwrite(str(images_dir / f"{frame_idx:04d}.png"), vis)

        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'):
            break

        frame_idx += 1

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    logger.info('Tracking finished. Outputs saved to %s', out_dir)


if __name__ == '__main__':
    main()
