"""
Video segmentation with SAM3. Long videos load all frames into memory and can be
killed by the OS (OOM). If you see "Killed" after "frame loading", use a shorter
clip or subsampled frames.

Create a short clip with few frames (subsample to 1 fps, first 30 sec → ~30 frames):
  ffmpeg -y -i openai.mp4 -vf "fps=1" -t 30 openai_short.mp4

Usage:
  python video_seg.py --prompt "Doors"
  python video_seg.py --prompt "person"  # saves to folder "person/"
"""
import argparse
import os
import re

import numpy as np
import torch
from PIL import Image

from sam3.model_builder import build_sam3_video_predictor


def prompt_to_dirname(prompt: str) -> str:
    """Sanitize prompt for use as a folder name."""
    s = prompt.strip().lower()
    s = re.sub(r"[^\w\s-]", "", s)
    s = re.sub(r"[-\s]+", "_", s)
    return s or "output"


def run_segmentation(
    prompt: str,
    video_path: str,
    output_dir: str | None = None,
) -> str:
    """Run SAM3 video segmentation with a text prompt.

    Args:
        prompt: Text prompt for segmentation (e.g. 'Doors', 'Walls').
        video_path: Video file path or directory of frames.
        output_dir: Directory to save mask images. Defaults to sanitized prompt name.

    Returns:
        Path to the output directory containing mask PNGs.
    """
    if not os.path.isfile(video_path) and not os.path.isdir(video_path):
        raise FileNotFoundError(f"Video/frames path not found: {video_path}")

    if output_dir is None:
        output_dir = prompt_to_dirname(prompt)

    os.makedirs(output_dir, exist_ok=True)
    print(f"[SAM3] Segmenting '{prompt}' → {output_dir}/")

    video_predictor = build_sam3_video_predictor()

    response = video_predictor.handle_request(
        request=dict(
            type="start_session",
            resource_path=video_path,
        )
    )
    session_id = response["session_id"]

    video_predictor.handle_request(
        request=dict(
            type="add_prompt",
            session_id=session_id,
            frame_index=0,
            text=prompt,
        )
    )

    for chunk in video_predictor.handle_stream_request(
        request=dict(
            type="propagate_in_video",
            session_id=session_id,
            propagation_direction="both",
        )
    ):
        frame_idx = chunk["frame_index"]
        outputs = chunk["outputs"]
        if outputs is None:
            continue
        out_masks = outputs.get("out_binary_masks")
        if out_masks is not None and out_masks.size > 0:
            n, h, w = out_masks.shape
            seg = np.zeros((h, w), dtype=np.uint8)
            for i in range(n):
                seg[out_masks[i]] = 255
        else:
            h, w = (out_masks.shape[1], out_masks.shape[2]) if out_masks is not None and out_masks.ndim >= 2 else (480, 640)
            seg = np.zeros((h, w), dtype=np.uint8)
        img = Image.fromarray(seg)
        out_path = os.path.join(output_dir, f"{frame_idx:06d}.png")
        img.save(out_path)

    video_predictor.handle_request(request=dict(type="close_session", session_id=session_id))
    n_saved = len([f for f in os.listdir(output_dir) if f.endswith(".png")])
    print(f"[SAM3] Saved {n_saved} mask frames to {output_dir}/")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Run SAM3 video segmentation with a text prompt.")
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt for segmentation (e.g. 'Doors', 'person').")
    parser.add_argument("--video", type=str, default=None, help="Video path or folder of frames. Default: images/ or openai_short.mp4")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory for masks.")
    args = parser.parse_args()

    video_path = args.video
    if video_path is None or not (os.path.isfile(video_path) or os.path.isdir(video_path)):
        video_path = "images" if os.path.isdir("images") and os.listdir("images") else "openai_short.mp4"
    if not os.path.isdir(video_path) and not os.path.isfile(video_path):
        video_path = "openai.mp4"
        print("Warning: images/ and openai_short.mp4 not found, using openai.mp4. Long videos may cause OOM.")

    run_segmentation(prompt=args.prompt, video_path=video_path, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
