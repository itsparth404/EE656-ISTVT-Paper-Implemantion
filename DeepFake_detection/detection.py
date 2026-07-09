from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file as load_safetensors
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from models.istvt import ISTVT

_TRANSFORM = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_model(model_path: Path, device: str) -> ISTVT:
    """
    Load ISTVT from either:
      - a model_dump/ directory  (model.safetensors + config.json)
      - a legacy .pth checkpoint (model_state_dict key)
    """
    if model_path.is_dir():
        cfg_path    = model_path / "config.json"
        weight_path = model_path / "model.safetensors"

        if not cfg_path.exists():
            raise FileNotFoundError(f"config.json not found in {model_path}")
        if not weight_path.exists():
            raise FileNotFoundError(f"model.safetensors not found in {model_path}")

        with open(cfg_path) as f:
            cfg = json.load(f)

        model = ISTVT(
            depth     = cfg["depth"],
            embed_dim = cfg["embed_dim"],
            num_heads = cfg["num_heads"],
            mlp_ratio = cfg["mlp_ratio"],
            dropout   = cfg["dropout"],
        ).to(device)

        state_dict = load_safetensors(str(weight_path), device=device)
        model.load_state_dict(state_dict)
        print(f"Loaded model from {weight_path}  (val_acc={cfg.get('best_val_acc', 'N/A')})")

    else:
        # Legacy .pth checkpoint fallback
        ckpt = torch.load(model_path, map_location=device)
        state_dict = ckpt.get("model_state_dict", ckpt)

        arch = ckpt.get("model_config", {})
        model = ISTVT(
            depth     = arch.get("depth",     config.DEPTH),
            embed_dim = arch.get("embed_dim", config.EMBED_DIM),
            num_heads = arch.get("num_heads", config.NUM_HEADS),
            mlp_ratio = arch.get("mlp_ratio", config.MLP_RATIO),
            dropout   = arch.get("dropout",   config.DROPOUT),
        ).to(device)

        model.load_state_dict(state_dict)
        print(f"Loaded model from {model_path}  (legacy .pth)")

    model.eval()
    return model


def extract_face_crops(video_path: Path, output_dir: Path, num_frames: int = 6) -> List[Path]:
    from facenet_pytorch import MTCNN

    detector = MTCNN(
        keep_all=True,
        min_face_size=20,
        thresholds=[0.6, 0.7, 0.8],
        factor=0.709,
        post_process=False,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"Video has no frames: {video_path}")

    indices = [
        max(0, min(total_frames - 1, int(i * (total_frames - 1) / max(1, num_frames - 1))))
        for i in range(num_frames)
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []

    for idx, frame_idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes, _ = detector.detect(Image.fromarray(rgb))

        if boxes is None or len(boxes) == 0:
            continue

        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
        x1, y1, x2, y2 = boxes[int(np.argmax(areas))]
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

        pad = 0.25
        w   = max(1, x2 - x1)
        h   = max(1, y2 - y1)
        x1  = max(0, int(x1 - pad * w))
        y1  = max(0, int(y1 - pad * h))
        x2  = min(rgb.shape[1], int(x2 + pad * w))
        y2  = min(rgb.shape[0], int(y2 + pad * h))

        crop = rgb[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        crop_resized = cv2.resize(crop, (300, 300), interpolation=cv2.INTER_LINEAR)
        out_path = output_dir / f"face_{idx:02d}.jpg"
        cv2.imwrite(str(out_path), cv2.cvtColor(crop_resized, cv2.COLOR_RGB2BGR))
        saved_paths.append(out_path)

    cap.release()
    return saved_paths


def load_clip_from_frames(frame_paths: List[Path]) -> torch.Tensor:
    if not frame_paths:
        raise ValueError("No frames were extracted from the video")

    if len(frame_paths) < config.SEQUENCE_LENGTH:
        frame_paths = frame_paths + [frame_paths[-1]] * (config.SEQUENCE_LENGTH - len(frame_paths))

    frames: List[torch.Tensor] = [_TRANSFORM(Image.open(p).convert("RGB")) for p in frame_paths[:config.SEQUENCE_LENGTH]]  # type: ignore[assignment]
    return torch.stack(frames, dim=0).unsqueeze(0)


def run_inference(model: torch.nn.Module, clip: torch.Tensor, device: str, threshold: float = 0.5) -> tuple[float, str]:
    with torch.no_grad():
        prob = torch.sigmoid(model(clip.to(device))).item()
    return prob, ("FAKE" if prob >= threshold else "REAL")


def main() -> None:
    default_model = ROOT / "checkpoints" / "model_dump"

    parser = argparse.ArgumentParser(description="Run ISTVT inference on one or more videos")
    parser.add_argument(
        "input_path",
        nargs="?",
        type=Path,
        default=ROOT / "DeepFake_detection" / "videos",
        help="Path to a video file or folder of videos (default: DeepFake_detection/videos)",
    )
    parser.add_argument(
        "--model", type=Path, default=default_model,
        help="model_dump/ directory (safetensors) or legacy .pth file "
             f"(default: {default_model})",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "DeepFake_detection" / "outputs",
        help="Directory for extracted face crops",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold")
    args = parser.parse_args()

    if not args.input_path.exists():
        raise FileNotFoundError(f"Input path not found: {args.input_path}")
    if not args.model.exists():
        raise FileNotFoundError(
            f"Model not found: {args.model}\n"
            "Run train.py first — it saves checkpoints/model_dump/ after training."
        )

    device = config.DEVICE
    print(f"Using device: {device}")

    model = load_model(args.model, device)

    video_paths = (
        [args.input_path] if args.input_path.is_file()
        else sorted(
            p for p in args.input_path.rglob("*")
            if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}
        )
    )

    if not video_paths:
        raise RuntimeError(f"No supported video files found in: {args.input_path}")

    print(f"Found {len(video_paths)} video(s)")
    print("-" * 60)

    for video_path in video_paths:
        try:
            frame_dir   = args.output_dir / video_path.stem
            frame_paths = extract_face_crops(video_path, frame_dir, num_frames=config.SEQUENCE_LENGTH)
            if not frame_paths:
                raise RuntimeError("No face crops were detected in the video")

            clip       = load_clip_from_frames(frame_paths)
            prob, label = run_inference(model, clip, device, threshold=args.threshold)

            print("\nPrediction summary")
            print("-" * 40)
            print(f"Video        : {video_path}")
            print(f"Frames saved : {frame_dir}")
            print(f"Probability  : {prob:.4f}")
            print(f"Prediction   : {label}")
            print("-" * 40)
        except Exception as exc:
            print(f"[ERROR] {video_path.name}: {exc}")


if __name__ == "__main__":
    main()
