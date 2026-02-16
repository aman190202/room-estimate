"""
VLM Integration for Floor Plan Estimation
==========================================

Example callbacks for using Claude (Anthropic) or GPT-4V (OpenAI) as the 
VLM backend for floor plan reasoning.

Usage:
    from vlm_integration import make_claude_callback, make_openai_callback
    from pipeline import run_pipeline
    
    # Using Claude
    fp = run_pipeline(
        sparse_dir="colmap_sparse/",
        video_frames_dir="frames/",
        vlm_callback=make_claude_callback(api_key="sk-ant-...")
    )
    
    # Using GPT-4V
    fp = run_pipeline(
        sparse_dir="colmap_sparse/",
        video_frames_dir="frames/",
        vlm_callback=make_openai_callback(api_key="sk-...")
    )
"""

import base64
import json
from pathlib import Path
from typing import Callable


def _load_image_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _image_media_type(path: str) -> str:
    ext = Path(path).suffix.lower()
    return {".jpg": "image/jpeg", ".jpeg": "image/jpeg", 
            ".png": "image/png", ".webp": "image/webp"}.get(ext, "image/png")


# =============================================================================
# Claude (Anthropic) Integration
# =============================================================================

def make_claude_callback(
    api_key: str,
    model: str = "claude-sonnet-4-20250514",
    max_tokens: int = 8192,
) -> Callable:
    """Create a VLM callback using Anthropic's Claude API.
    
    Args:
        api_key: Anthropic API key
        model: Model name (claude-sonnet-4-20250514 recommended for cost/quality)
        max_tokens: Max output tokens
    
    Returns:
        Callback function: (system, user, image_paths) -> json_string
    """
    try:
        import anthropic
    except ImportError:
        raise ImportError("pip install anthropic")
    
    client = anthropic.Anthropic(api_key=api_key)
    
    def callback(system_prompt: str, user_prompt: str, image_paths: list[str]) -> str:
        # Build content blocks: images first, then text
        content = []
        
        for img_path in image_paths:
            b64 = _load_image_b64(img_path)
            media_type = _image_media_type(img_path)
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": b64,
                }
            })
        
        content.append({"type": "text", "text": user_prompt})
        
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": content}],
        )
        
        return response.content[0].text
    
    return callback


# =============================================================================
# OpenAI GPT-4V Integration
# =============================================================================

def make_openai_callback(
    api_key: str,
    model: str = "gpt-4o",
    max_tokens: int = 8192,
) -> Callable:
    """Create a VLM callback using OpenAI's GPT-4V API."""
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("pip install openai")
    
    client = OpenAI(api_key=api_key)
    
    def callback(system_prompt: str, user_prompt: str, image_paths: list[str]) -> str:
        content = []
        
        for img_path in image_paths:
            b64 = _load_image_b64(img_path)
            media_type = _image_media_type(img_path)
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{media_type};base64,{b64}",
                    "detail": "high",
                }
            })
        
        content.append({"type": "text", "text": user_prompt})
        
        response = client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        )
        
        return response.choices[0].message.content
    
    return callback


# =============================================================================
# Two-Stage VLM Pipeline (Recommended)
# =============================================================================

def make_two_stage_callback(
    api_key: str,
    provider: str = "anthropic",  # or "openai"
    model: str = None,
) -> Callable:
    """Two-stage VLM callback that first analyzes video frames, 
    then uses that analysis to generate the floor plan.
    
    Stage 1: Analyze video frames → room descriptions + connectivity
    Stage 2: Use room descriptions + geometric cues → structured JSON
    
    This is MORE RELIABLE than single-stage because:
    - Stage 1 focuses purely on visual understanding (what rooms exist, how they connect)
    - Stage 2 focuses on spatial reasoning (coordinates, dimensions)
    - Separating these reduces the chance of the VLM getting confused
    """
    from pipeline import VLMFloorPlanEstimator
    
    if provider == "anthropic":
        if model is None:
            model = "claude-sonnet-4-20250514"
        base_callback = make_claude_callback(api_key, model=model)
    else:
        if model is None:
            model = "gpt-4o"
        base_callback = make_openai_callback(api_key, model=model)
    
    def callback(system_prompt: str, user_prompt: str, image_paths: list[str]) -> str:
        # Stage 1: Analyze video frames
        frame_analysis_prompt = VLMFloorPlanEstimator.build_video_frame_analysis_prompt()
        
        # Only send video frames (not the occupancy map) for stage 1
        video_frames = [p for p in image_paths if "topdown" not in p and "cues" not in p]
        
        if video_frames:
            print("  [Stage 1] Analyzing video frames with VLM...")
            analysis = base_callback(
                "You are analyzing video frames from an apartment walkthrough.",
                frame_analysis_prompt,
                video_frames
            )
            print(f"  [Stage 1] Got room analysis ({len(analysis)} chars)")
        else:
            analysis = "No video frames available."
        
        # Stage 2: Generate floor plan using analysis + geometric cues
        print("  [Stage 2] Generating floor plan from analysis + geometry...")
        enhanced_prompt = user_prompt + f"\n\n## Video Frame Analysis\n{analysis}"
        
        result = base_callback(system_prompt, enhanced_prompt, image_paths)
        print(f"  [Stage 2] Got floor plan JSON ({len(result)} chars)")
        
        return result
    
    return callback


# =============================================================================
# Multi-Iteration Refinement
# =============================================================================

def make_iterative_callback(
    api_key: str,
    provider: str = "anthropic",
    max_iterations: int = 3,
) -> Callable:
    """Iterative VLM callback that refines the floor plan over multiple passes.
    
    Iteration 1: Generate initial floor plan
    Iteration 2+: Show the rendered floor plan back to the VLM and ask for corrections
    
    This handles cases where the VLM's first attempt has:
    - Overlapping rooms
    - Missing connections  
    - Incorrect proportions
    """
    from floorplan_dsl import FloorPlan, FloorPlanMeshCompiler
    import cv2
    import numpy as np
    
    if provider == "anthropic":
        base_callback = make_claude_callback(api_key)
    else:
        base_callback = make_openai_callback(api_key)
    
    def callback(system_prompt: str, user_prompt: str, image_paths: list[str]) -> str:
        # First iteration
        result = base_callback(system_prompt, user_prompt, image_paths)
        
        for iteration in range(1, max_iterations):
            try:
                # Try to parse and render
                clean = result
                if "```json" in clean:
                    clean = clean.split("```json")[1].split("```")[0]
                elif "```" in clean:
                    clean = clean.split("```")[1].split("```")[0]
                
                fp = FloorPlan.from_json(clean.strip())
                warnings = fp.validate_topology()
                
                if not warnings:
                    break  # Good enough
                
                # Render current floor plan as image
                floor_img = _render_floorplan_topdown(fp)
                floor_img_path = f"/tmp/floorplan_iter_{iteration}.png"
                cv2.imwrite(floor_img_path, floor_img)
                
                # Ask VLM to fix issues
                fix_prompt = f"""The previous floor plan had these issues:
{chr(10).join(f'- {w}' for w in warnings)}

Here is the rendered floor plan (top-down view). Please fix the issues and output the corrected JSON.
Keep the same format. Fix ONLY the issues listed above.

Output ONLY the corrected JSON."""
                
                result = base_callback(
                    system_prompt, fix_prompt,
                    [floor_img_path] + image_paths
                )
                print(f"  [Iteration {iteration + 1}] Refined floor plan")
                
            except Exception as e:
                print(f"  [Iteration {iteration + 1}] Parse error: {e}, retrying...")
                result = base_callback(
                    system_prompt,
                    user_prompt + "\n\nPREVIOUS ATTEMPT FAILED TO PARSE. "
                    "Please output ONLY valid JSON with no markdown formatting.",
                    image_paths
                )
        
        return result
    
    return callback


def _render_floorplan_topdown(fp: "FloorPlan", resolution: float = 0.02) -> "np.ndarray":
    """Render a floor plan as a simple top-down image for VLM feedback."""
    import cv2
    import numpy as np
    
    # Get bounds
    all_verts = []
    for room in fp.rooms:
        all_verts.extend(room.vertices_2d)
    
    if not all_verts:
        return np.zeros((100, 100, 3), dtype=np.uint8)
    
    verts = np.array(all_verts)
    x_min, z_min = verts.min(axis=0) - 1
    x_max, z_max = verts.max(axis=0) + 1
    
    w = int((x_max - x_min) / resolution)
    h = int((z_max - z_min) / resolution)
    img = np.ones((h, w, 3), dtype=np.uint8) * 240
    
    def to_px(x, z):
        return (int((x - x_min) / resolution), int((z - z_min) / resolution))
    
    colors = [
        (200, 220, 255), (200, 255, 200), (255, 220, 200),
        (255, 200, 255), (255, 255, 200), (200, 255, 255),
    ]
    
    for i, room in enumerate(fp.rooms):
        # Fill room polygon
        pts = np.array([to_px(v[0], v[1]) for v in room.vertices_2d], dtype=np.int32)
        color = colors[i % len(colors)]
        cv2.fillPoly(img, [pts], color)
        
        # Draw walls
        for j in range(room.n_walls):
            a = to_px(*room.vertices_2d[j])
            b = to_px(*room.vertices_2d[(j + 1) % room.n_walls])
            cv2.line(img, a, b, (0, 0, 0), 2)
        
        # Label room
        centroid = np.array(room.vertices_2d).mean(axis=0)
        cx, cy = to_px(centroid[0], centroid[1])
        cv2.putText(img, room.name, (cx - 30, cy),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
    
    # Draw doors as gaps
    for room in fp.rooms:
        for door in room.doors:
            a_2d, b_2d = room.wall_segment(door.wall_idx)
            wall_dir = b_2d - a_2d
            wall_len = np.linalg.norm(wall_dir)
            if wall_len < 1e-6:
                continue
            wall_dir /= wall_len
            
            center = a_2d + wall_dir * door.t_position * wall_len
            half = wall_dir * door.width / 2
            
            d_start = to_px(*(center - half))
            d_end = to_px(*(center + half))
            cv2.line(img, d_start, d_end, (0, 0, 200), 3)
    
    return img
