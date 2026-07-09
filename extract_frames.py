import cv2
import os
from pathlib import Path

SOURCE_ROOT = Path("FaceForensics++_C23")
DEST_ROOT   = Path("extracted_frames")
CATEGORIES  = ["original", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
FRAMES_PER_VIDEO = 30
VIDEOS_PER_CATEGORY_FAKE = 5
VIDEOS_PER_CATEGORY_REAL = 15


def extract_frames(video_path: Path, out_dir: Path, n_frames: int) -> int:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return 0

    indices = [int(i * total / n_frames) for i in range(n_frames)]
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            out_path = out_dir / f"frame_{idx:05d}.jpg"
            cv2.imwrite(str(out_path), frame)
            saved += 1

    cap.release()
    return saved


def main():
    for category in CATEGORIES:
        src_dir = SOURCE_ROOT / category
        if not src_dir.exists():
            print(f"[SKIP] {src_dir} not found")
            continue

        if category == "original":
            videos = sorted(src_dir.glob("*.mp4"))[:VIDEOS_PER_CATEGORY_REAL]
            print(f"\n[{category}] {len(videos)} videos (capped at {VIDEOS_PER_CATEGORY_REAL})")
        else:
            videos = sorted(src_dir.glob("*.mp4"))[:VIDEOS_PER_CATEGORY_FAKE]
            print(f"\n[{category}] {len(videos)} videos (capped at {VIDEOS_PER_CATEGORY_FAKE})")

        for i, video in enumerate(videos, 1):
            clip_name = video.stem                        
            out_dir   = DEST_ROOT / category / clip_name
            saved     = extract_frames(video, out_dir, FRAMES_PER_VIDEO)
            print(f"  [{i}/{len(videos)}] {video.name} -> {saved} frames")

    print("\nDone.")


if __name__ == "__main__":
    main()
