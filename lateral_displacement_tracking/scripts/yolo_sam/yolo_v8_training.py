import os
import argparse
import logging
import multiprocessing
from pathlib import Path

import torch
from ultralytics import YOLO


def estimate_max_batch(imgsz: int, safety_margin: float, model_size: str) -> int:
    """Estimate a safe max batch size based on available VRAM."""
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        total_gb = pynvml.nvmlDeviceGetMemoryInfo(handle).total / 1e9
        pynvml.nvmlShutdown()
    except ImportError:
        return 32

    multipliers = {'n': 1.0, 's': 1.3, 'm': 1.7, 'l': 2.3, 'x': 2.8}
    factor = multipliers.get(model_size, 1.3)
    base = (total_gb * safety_margin) / ((imgsz / 640) ** 2)
    return max(1, int(base / factor))


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    return logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description='Train a YOLOv8 detection model with automatic batch sizing'
    )
    parser.add_argument('--model-size', choices=['n', 's', 'm', 'l', 'x'], default='l',
                        help='YOLOv8 model size')
    parser.add_argument('--weights', type=Path, default=Path('yolov8l.pt'),
                        help='Path to initial YOLO weights')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Input image size')
    parser.add_argument('--epochs', type=int, default=300,
                        help='Maximum number of training epochs')
    parser.add_argument('--patience', type=int, default=10,
                        help='Early stopping patience')
    parser.add_argument('--data', type=Path, required=True,
                        help='Path to data YAML file')
    parser.add_argument('--project', type=Path, default=Path.cwd(),
                        help='Root project directory for outputs')
    parser.add_argument('--run-name', type=str, default='detection_run',
                        help='Subdirectory name under project/<model_size>')
    parser.add_argument('--compile', action='store_true',
                        help='Enable torch.compile()')
    args = parser.parse_args()

    logger = setup_logging()

    assert torch.cuda.is_available(), 'CUDA is required for training.'
    torch.backends.cudnn.benchmark = True

    cpu_count = multiprocessing.cpu_count()
    workers = max(1, cpu_count - 1)
    batch = estimate_max_batch(args.imgsz, safety_margin=0.85, model_size=args.model_size)

    out_dir = args.project / 'models' / f'yolov8{args.model_size}'
    run_dir = out_dir / args.run_name
    metrics_dir = args.project / 'metrics' / f'yolov8{args.model_size}'
    for d in (run_dir, metrics_dir):
        d.mkdir(parents=True, exist_ok=True)

    logger.info('Loading YOLOv8%s model from %s', args.model_size, args.weights)
    model = YOLO(str(args.weights))
    model.ckpt = False

    if args.compile and hasattr(torch, 'compile'):
        logger.info('Compiling model with torch.compile()')
        model.model = torch.compile(model.model)

    logger.info('Starting training: imgsz=%d, batch=%d, workers=%d, epochs=%d',
                args.imgsz, batch, workers, args.epochs)
    model.train(
        data=str(args.data),
        imgsz=args.imgsz,
        epochs=args.epochs,
        patience=args.patience,
        batch=batch,
        device=0,
        project=str(out_dir),
        name=args.run_name,
        exist_ok=True,
        workers=workers,
        amp=True,
        val=True,
        save=True,
        resume=False
    )

    logger.info('Evaluating on val and test splits')
    val_metrics = model.val(split='val', save_json=True, device=0)
    test_metrics = model.val(split='test', save_json=True, device=0)

    (metrics_dir / 'val_metrics.txt').write_text(str(val_metrics))
    (metrics_dir / 'test_metrics.txt').write_text(str(test_metrics))
    logger.info('Metrics written to %s', metrics_dir)

    weights_dir = run_dir / 'weights'
    if weights_dir.exists():
        for f in weights_dir.iterdir():
            if f.suffix == '.pt' and not f.stem.startswith('best'):
                f.unlink()
        logger.info('Removed intermediate checkpoint files')

    logger.info('Training complete')

if __name__ == '__main__':
    main()
