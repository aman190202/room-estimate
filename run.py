#!/usr/bin/env python3
"""
End-to-end floor plan estimation: Video → Floor Plan + 3D Mesh
==============================================================

Orchestrates the full pipeline:
  1. Extract video frames (ffmpeg)
  2. Run MapAnything 3D reconstruction → COLMAP format
  3. (Optional) Run SAM3 segmentation for doors / windows / walls
  4. Extract geometric cues from the COLMAP point cloud
  5. Call a VLM (GPT-4o or Claude) to reason about the floor plan layout
  6. Geometrically refine and export floor plan JSON + OBJ meshes

Usage examples:
    # Minimal – video + OpenAI GPT-4o (default):
    python run.py --video scene/openai.mp4

    # Use Anthropic Claude instead:
    python run.py --video scene/openai.mp4 --vlm anthropic

    # Two-stage VLM strategy (recommended for accuracy):
    python run.py --video scene/openai.mp4 --strategy two_stage

    # Also run SAM3 segmentation for doors & windows:
    python run.py --video scene/openai.mp4 --seg

    # Skip 3D reconstruction (use existing COLMAP data):
    python run.py --sparse output/apartment/sparse --frames output/apartment/images

    # Specify API key explicitly:
    python run.py --video scene/openai.mp4 --api-key sk-...

Environment variables:
    OPENAI_API_KEY      – OpenAI API key (default VLM)
    ANTHROPIC_API_KEY   – Anthropic API key (when --vlm anthropic)
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------

def extract_frames(
    video_path: str,
    output_dir: str,
    fps: float = 2.0,
    max_duration: float | None = None,
) -> str:
    """Extract frames from a video file using ffmpeg.

    Returns the output directory containing the extracted JPEGs.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if any(out.glob("*.jpg")) or any(out.glob("*.png")):
        n = len(list(out.glob("*.jpg"))) + len(list(out.glob("*.png")))
        print(f"[frames] Reusing {n} existing frames in {output_dir}")
        return output_dir

    cmd = ["ffmpeg", "-y", "-i", video_path, "-vf", f"fps={fps}"]
    if max_duration is not None:
        cmd += ["-t", str(max_duration)]
    cmd += ["-q:v", "2", str(out / "frame_%05d.jpg")]

    print(f"[frames] Extracting at {fps} fps → {output_dir}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{result.stderr[-500:]}")

    n = len(list(out.glob("*.jpg")))
    print(f"[frames] Extracted {n} frames")
    return output_dir


# ---------------------------------------------------------------------------
# 3D Reconstruction (MapAnything)
# ---------------------------------------------------------------------------

def run_reconstruction(
    images_dir: str,
    output_dir: str,
    voxel_fraction: float = 0.01,
    apache: bool = False,
) -> str:
    """Run MapAnything → COLMAP sparse reconstruction.

    Returns the path to the sparse/ directory.
    """
    sparse_dir = os.path.join(output_dir, "sparse")
    if (
        os.path.isfile(os.path.join(sparse_dir, "cameras.bin"))
        and os.path.isfile(os.path.join(sparse_dir, "images.bin"))
        and os.path.isfile(os.path.join(sparse_dir, "points3D.bin"))
    ):
        print(f"[reconstruction] Reusing existing COLMAP data in {sparse_dir}")
        return sparse_dir

    from demo_colmap import run_mapanything

    return run_mapanything(
        images_dir=images_dir,
        output_dir=output_dir,
        voxel_fraction=voxel_fraction,
        apache=apache,
    )


# ---------------------------------------------------------------------------
# SAM3 Segmentation (optional)
# ---------------------------------------------------------------------------

SAM3_MAX_FRAMES = 300  # SAM3 loads all frames into memory; hard limit


def _prepare_sam3_frames(
    frames_dir: str,
    output_dir: str,
    max_frames: int = SAM3_MAX_FRAMES,
) -> str:
    """Create a subsampled frames directory for SAM3 (max *max_frames*).

    If the source directory already has <= max_frames images, returns it
    directly.  Otherwise, evenly samples *max_frames* images and symlinks
    them into *output_dir*.

    Returns the path to the directory SAM3 should use.
    """
    import numpy as np

    src = Path(frames_dir)
    all_frames = sorted(
        list(src.glob("*.jpg")) + list(src.glob("*.png"))
    )

    if len(all_frames) <= max_frames:
        return frames_dir

    out = Path(output_dir)
    if out.exists() and any(out.glob("*.jpg")) or (out.exists() and any(out.glob("*.png"))):
        n = len(list(out.glob("*.jpg"))) + len(list(out.glob("*.png")))
        print(f"[sam3-frames] Reusing {n} subsampled frames in {output_dir}")
        return output_dir

    out.mkdir(parents=True, exist_ok=True)

    indices = np.linspace(0, len(all_frames) - 1, max_frames, dtype=int)
    for new_idx, orig_idx in enumerate(indices):
        orig = all_frames[orig_idx]
        dest = out / f"frame_{new_idx:05d}{orig.suffix}"
        dest.symlink_to(orig.resolve())

    print(f"[sam3-frames] Subsampled {len(all_frames)} → {max_frames} frames in {output_dir}")
    return str(out)


def run_seg_step(
    frames_dir: str,
    output_base: str,
    prompts: list[str] | None = None,
    max_frames: int = SAM3_MAX_FRAMES,
) -> tuple[dict[str, str], str]:
    """Run SAM3 segmentation for each prompt.

    Always uses a frames directory (never a raw video) and caps the frame
    count at *max_frames* to stay within SAM3's memory limits.

    Returns:
        seg_dirs: dict mapping class name -> mask directory.
        sam3_frames: path to the frames directory SAM3 actually processed
            (may be a subsampled copy of *frames_dir*).
    """
    if prompts is None:
        prompts = ["Doors", "Windows", "Floor"]

    sam3_frames = _prepare_sam3_frames(
        frames_dir,
        os.path.join(output_base, "sam3_frames"),
        max_frames=max_frames,
    )

    from video_seg import run_segmentation

    seg_dirs: dict[str, str] = {}
    for prompt in prompts:
        cls_name = prompt.strip().lower()
        mask_dir = os.path.join(output_base, "seg", cls_name)
        run_segmentation(
            prompt=prompt,
            video_path=sam3_frames,
            output_dir=mask_dir,
        )
        seg_dirs[cls_name] = mask_dir

    return seg_dirs, sam3_frames


# ---------------------------------------------------------------------------
# VLM callback construction
# ---------------------------------------------------------------------------

def build_vlm_callback(
    provider: str = "openai",
    api_key: str | None = None,
    model: str | None = None,
    strategy: str = "two_stage",
):
    """Build and return the appropriate VLM callback.

    Args:
        provider: ``"openai"`` or ``"anthropic"``.
        api_key: Explicit API key. Falls back to env vars.
        model: Model name override.
        strategy: ``"single"``, ``"two_stage"``, or ``"iterative"``.

    Returns:
        A callable ``(system_prompt, user_prompt, image_paths) -> json_str``.
    """
    from vlm_integration import (
        make_claude_callback,
        make_openai_callback,
        make_two_stage_callback,
        make_iterative_callback,
    )

    if api_key is None:
        if provider == "openai":
            api_key = os.environ.get("OPENAI_API_KEY", "")
        else:
            api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise RuntimeError(
            f"No API key found for provider '{provider}'. "
            f"Set {'OPENAI_API_KEY' if provider == 'openai' else 'ANTHROPIC_API_KEY'} "
            f"or pass --api-key."
        )

    if strategy == "two_stage":
        print(f"[vlm] Using two-stage strategy with {provider} "
              f"({model or 'default model'})")
        return make_two_stage_callback(
            api_key=api_key, provider=provider, model=model,
        )

    if strategy == "iterative":
        print(f"[vlm] Using iterative strategy with {provider}")
        return make_iterative_callback(
            api_key=api_key, provider=provider,
        )

    # single-shot
    if provider == "openai":
        cb = make_openai_callback(api_key=api_key, model=model or "gpt-4o")
    else:
        cb = make_claude_callback(
            api_key=api_key, model=model or "claude-sonnet-4-20250514",
        )
    print(f"[vlm] Using single-shot strategy with {provider}")
    return cb


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="End-to-end floor plan estimation from video",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # --- input (mutually exclusive: video or pre-existing COLMAP) ----------
    inp = p.add_argument_group("input (choose one)")
    inp.add_argument(
        "--video", type=str, default=None,
        help="Input video path (e.g. scene/openai.mp4)",
    )
    inp.add_argument(
        "--sparse", type=str, default=None,
        help="Pre-existing COLMAP sparse/ directory (skips reconstruction)",
    )
    inp.add_argument(
        "--frames", type=str, default=None,
        help="Pre-existing frames directory (skips frame extraction)",
    )

    # --- output -----------------------------------------------------------
    p.add_argument(
        "--output", type=str, default="output/apartment",
        help="Output directory (default: output/apartment)",
    )

    # --- reconstruction ---------------------------------------------------
    p.add_argument(
        "--fps", type=float, default=2.0,
        help="Frame extraction rate in fps (default: 2)",
    )
    p.add_argument(
        "--max-duration", type=float, default=None,
        help="Max seconds to extract from video (default: full video)",
    )
    p.add_argument(
        "--voxel-fraction", type=float, default=0.01,
        help="MapAnything voxel fraction (default: 0.01)",
    )
    p.add_argument(
        "--apache", action="store_true",
        help="Use Apache-licensed MapAnything model",
    )

    # --- segmentation -----------------------------------------------------
    p.add_argument(
        "--seg", action="store_true",
        help="Run SAM3 segmentation for doors & windows",
    )
    p.add_argument(
        "--seg-prompts", nargs="+", default=["Doors", "Windows"],
        help="SAM3 text prompts (default: Doors Windows)",
    )
    p.add_argument(
        "--sam3-max-frames", type=int, default=SAM3_MAX_FRAMES,
        help=f"Max frames to feed SAM3 (default: {SAM3_MAX_FRAMES}). "
             "Frames are evenly subsampled if the count exceeds this.",
    )

    # --- VLM --------------------------------------------------------------
    p.add_argument(
        "--vlm", type=str, default="openai",
        choices=["openai", "anthropic"],
        help="VLM provider (default: openai)",
    )
    p.add_argument(
        "--model", type=str, default=None,
        help="VLM model name override (e.g. gpt-4o, claude-sonnet-4-20250514)",
    )
    p.add_argument(
        "--strategy", type=str, default="two_stage",
        choices=["single", "two_stage", "iterative"],
        help="VLM prompting strategy (default: two_stage)",
    )
    p.add_argument(
        "--api-key", type=str, default=None,
        help="API key (overrides env variable)",
    )
    p.add_argument(
        "--num-vlm-frames", type=int, default=8,
        help="Number of video frames to send to VLM (default: 8)",
    )

    # --- misc -------------------------------------------------------------
    p.add_argument(
        "--no-vlm", action="store_true",
        help="Skip VLM, use example floor plan (for testing the pipeline)",
    )

    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(" Floor Plan Estimator – End-to-End Pipeline")
    print("=" * 60)

    # ── Step 1: frames ────────────────────────────────────────────────────
    if args.frames:
        frames_dir = args.frames
        print(f"\n>> Using existing frames: {frames_dir}")
    elif args.video:
        frames_dir = str(out / "frames")
        extract_frames(
            args.video, frames_dir,
            fps=args.fps,
            max_duration=args.max_duration,
        )
    elif args.sparse:
        recon_images = str(Path(args.sparse).parent / "images")
        frames_dir = recon_images if os.path.isdir(recon_images) else None
        if frames_dir:
            print(f"\n>> Using reconstruction images: {frames_dir}")
        else:
            print("\n>> No frames directory found; VLM will only see the cues image.")
    else:
        print("Error: provide --video, --sparse, or --frames.", file=sys.stderr)
        sys.exit(1)

    # ── Step 2: 3D reconstruction ─────────────────────────────────────────
    if args.sparse:
        sparse_dir = args.sparse
        print(f"\n>> Using existing COLMAP data: {sparse_dir}")
    else:
        recon_dir = str(out / "reconstruction")
        images_for_recon = frames_dir
        sparse_dir = run_reconstruction(
            images_for_recon, recon_dir,
            voxel_fraction=args.voxel_fraction,
            apache=args.apache,
        )
        recon_images = os.path.join(recon_dir, "images")
        if os.path.isdir(recon_images):
            frames_dir = recon_images

    # ── Step 3: segmentation (optional) ───────────────────────────────────
    seg_dirs: dict[str, str] | None = None
    sam3_frames_dir: str | None = None
    if args.seg:
        if frames_dir and os.path.isdir(frames_dir):
            seg_dirs, sam3_frames_dir = run_seg_step(
                frames_dir, str(out),
                prompts=args.seg_prompts,
                max_frames=args.sam3_max_frames,
            )
        else:
            print("Warning: --seg requires frames; skipping segmentation.")

    # ── Step 4: VLM callback ─────────────────────────────────────────────
    vlm_callback = None
    if not args.no_vlm:
        vlm_callback = build_vlm_callback(
            provider=args.vlm,
            api_key=args.api_key,
            model=args.model,
            strategy=args.strategy,
        )

    # ── Step 5: run pipeline ──────────────────────────────────────────────
    from pipeline import run_pipeline

    fp = run_pipeline(
        sparse_dir=sparse_dir,
        video_frames_dir=frames_dir,
        output_dir=str(out),
        vlm_callback=vlm_callback,
        binary_format=True,
        seg_dirs=seg_dirs,
        num_vlm_frames=args.num_vlm_frames,
        sam3_frames_dir=sam3_frames_dir,
    )

    print(f"\nFloor plan has {len(fp.rooms)} rooms:")
    for room in fp.rooms:
        area = abs(room.area())
        print(f"  - {room.name} ({room.room_type}): {area:.1f} m², "
              f"{len(room.doors)} doors, {len(room.windows)} windows")


if __name__ == "__main__":
    main()
