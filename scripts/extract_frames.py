"""Extract sharp frames from a video for SfM.

The video is split into windows of 1/fps seconds and the sharpest frame
(highest variance of the Laplacian) of each window is kept, which avoids
motion-blurred frames from hand-held capture.

Example:
    uv run python scripts/extract_frames.py --video data/scene1/video.mp4 --out data/scene1/images --fps 2
"""

import argparse
from pathlib import Path

import cv2
from tqdm import tqdm


def sharpness(frame) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--fps", type=float, default=2.0, help="frames to keep per second of video")
    parser.add_argument("--max-frames", type=int, default=0, help="stop after this many frames (0 = all)")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video {args.video}")
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    window = max(1, round(video_fps / args.fps))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    saved, best, best_score, index = 0, None, -1.0, 0
    with tqdm(total=total, desc="Frames") as bar:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            score = sharpness(frame)
            if score > best_score:
                best, best_score = frame, score
            index += 1
            bar.update(1)
            if index % window == 0:
                cv2.imwrite(str(out / f"frame_{saved:05d}.jpg"), best, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
                saved += 1
                best, best_score = None, -1.0
                if args.max_frames and saved >= args.max_frames:
                    break
    if best is not None and (not args.max_frames or saved < args.max_frames):
        cv2.imwrite(str(out / f"frame_{saved:05d}.jpg"), best, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
        saved += 1
    cap.release()
    print(f"Saved {saved} frames to {out} (one per {window} video frames).")
    print("Video frames carry no EXIF focal length: run SfM with e.g. --set focal_35mm=26 or ba_refine_focal=true.")


if __name__ == "__main__":
    main()
