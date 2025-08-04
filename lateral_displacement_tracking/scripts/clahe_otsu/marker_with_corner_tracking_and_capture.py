import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from utils import refresh_dir, plot_marker_delta, grayworld_white_balance
from mask_generator import process_image_frame


def parse_args():
    parser = argparse.ArgumentParser(
        description="Gelsight optical flow tracker with CLAHE preprocessing"
    )
    # I/O
    io = parser.add_argument_group("I/O")
    io.add_argument("--cam-id", type=int, default=0,
                    help="Camera device ID")
    io.add_argument("--output-dir", type=Path,
                    default=Path("./metrics_clahe"),
                    help="Base directory for images, video, and metrics")
    io.add_argument("--version", type=str, default="v2.0",
                    help="Version suffix for output files")
    # Lucas–Kanade parameters
    lk = parser.add_argument_group("Lucas–Kanade")
    lk.add_argument("--win-size", type=int, nargs=2, default=[51, 51],
                    help="Optical flow window size")
    lk.add_argument("--max-level", type=int, default=1,
                    help="Max pyramid levels for LK tracker")
    lk.add_argument("--lk-iter", type=int, default=30,
                    help="LK iteration count")
    lk.add_argument("--lk-eps", type=float, default=0.01,
                    help="LK convergence epsilon")
    # CLAHE preprocessing
    clahe = parser.add_argument_group("CLAHE")
    clahe.add_argument("--clahe-clip", type=float, default=8.0,
                        help="CLAHE clip limit")
    clahe.add_argument("--clahe-grid", type=int, default=18,
                        help="CLAHE tile grid size")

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
    images_dir = out_dir / "images"
    video_dir = out_dir / "video"
    metrics_dir = out_dir / "metrics"
    refresh_dir(out_dir)
    for d in (images_dir, video_dir, metrics_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Open camera
    cap = cv2.VideoCapture(args.cam_id, cv2.CAP_DSHOW)
    if not cap.isOpened():
        logger.error("Failed to open camera %d", args.cam_id)
        return

    # Read reference frame
    ret, ref_img = cap.read()
    if not ret:
        logger.error("Cannot read from camera")
        return

    # Preprocess reference
    wb_ref = grayworld_white_balance(ref_img)
    gray_ref = cv2.cvtColor(wb_ref, cv2.COLOR_BGR2GRAY)
    clahe_inst = cv2.createCLAHE(
        clipLimit=args.clahe_clip,
        tileGridSize=(args.clahe_grid, args.clahe_grid)
    )
    gray_ref = clahe_inst.apply(gray_ref)

    # Generate initial mask and corners
    ref_mask = process_image_frame(ref_img)
    contours, _ = cv2.findContours(ref_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    corners = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        corners.extend([
            [x, y],
            [x + w, y],
            [x + w, y + h],
            [x, y + h],
        ])
    if not corners:
        logger.error("No markers found in reference frame")
        return
    p0 = np.array(corners, dtype=np.float32).reshape(-1, 1, 2)

    # LK parameters
    lk_params = dict(
        winSize=tuple(args.win_size),
        maxLevel=args.max_level,
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,
                  args.lk_iter, args.lk_eps)
    )

    # Video writer setup
    version = args.version
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    video_path = video_dir / f"tracking_{version}.avi"

    retention_log = []
    fb_error_log = []
    recording = False
    video_writer = None

    cv2.namedWindow("Tracker", cv2.WINDOW_NORMAL)
    frame_idx = 0
    logger.info("Starting tracking loop")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Preprocess frame
        wb = grayworld_white_balance(frame)
        gray = cv2.cvtColor(wb, cv2.COLOR_BGR2GRAY)
        gray_clahe = clahe_inst.apply(gray)

        # Forward LK
        p1, st, _ = cv2.calcOpticalFlowPyrLK(gray_ref, gray_clahe, p0, None, **lk_params)
        st = st.reshape(-1).astype(bool)
        k0 = p0.reshape(-1, 2)[st]
        k1 = p1.reshape(-1, 2)[st]

        # Retention
        retention = len(k0) / len(p0)
        retention_log.append(retention)

        # Backward flow for consistency error
        p0_back, st_back, _ = cv2.calcOpticalFlowPyrLK(gray_clahe, gray_ref,
                                                        k1.reshape(-1, 1, 2), None, **lk_params)
        st_back = st_back.reshape(-1).astype(bool)
        k0_cons = k0[st_back]
        k0_reproj = p0_back.reshape(-1, 2)[st_back]
        avg_fb = float(np.mean(np.linalg.norm(k0_reproj - k0_cons, axis=1))) if k0_reproj.size else 0.0
        fb_error_log.append(avg_fb)

        # Save shift data
        shifts = np.hstack((k0, (k1 - k0)))
        np.savetxt(out_dir / f"{frame_idx:04d}_{version}.txt", shifts, fmt="%.4f")

        # Visualization
        vis = plot_marker_delta(frame, k1, (k1 - k0), scale=6)
        cv2.imshow("Tracker", vis)
        logger.info("[%04d] Retention: %.2f%%, FB error: %.3f",
                    frame_idx, retention * 100, avg_fb)

        # Recording control
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            img_path = images_dir / f"{frame_idx:04d}_{version}.png"
            cv2.imwrite(str(img_path), vis)
            logger.info("Saved image: %s", img_path)
        elif key == 32:
            recording = not recording
            if recording:
                video_writer = cv2.VideoWriter(str(video_path), fourcc, 20.0,
                                               (frame.shape[1], frame.shape[0]))
                logger.info("Started recording to %s", video_path)
            else:
                if video_writer:
                    video_writer.release()
                logger.info("Stopped recording. Saved: %s", video_path)

        if recording and video_writer:
            video_writer.write(vis)

        frame_idx += 1

    # Cleanup
    cap.release()
    if video_writer:
        video_writer.release()
    cv2.destroyAllWindows()

    # Save metrics
    np.savetxt(metrics_dir / f"retention_{version}.txt",
               np.array(retention_log), fmt="%.4f")
    np.savetxt(metrics_dir / f"fb_error_{version}.txt",
               np.array(fb_error_log), fmt="%.4f")
    logger.info("Tracking finished. Metrics saved to %s", metrics_dir)


if __name__ == "__main__":
    main()
