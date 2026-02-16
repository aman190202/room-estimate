"""
Pipeline: Video/COLMAP → Geometric Cues → VLM → Floor Plan DSL
===============================================================

This module handles:
1. Loading COLMAP sparse reconstruction (cameras, images, points3D)
2. Projecting the point cloud to a top-down occupancy grid
3. Extracting camera trajectory
4. Preparing prompts for VLM-based floor plan reasoning
5. Parsing VLM output into the FloorPlan DSL
6. Geometric refinement of VLM-predicted floor plans

Key insight: We DON'T try to extract the floor plan from geometry alone.
Instead, we extract *cues* (occupancy grid, trajectory, room transitions)
and let the VLM reason about the complete layout.
"""

from __future__ import annotations
import numpy as np
import json
import struct
import cv2
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from collections import defaultdict

from floorplan_dsl import FloorPlan, Room, Door, Window, DoorType


# =============================================================================
# COLMAP I/O (Binary Format)
# =============================================================================

@dataclass
class COLMAPCamera:
    id: int
    model: str
    width: int
    height: int
    params: list[float]  # fx, fy, cx, cy, ...


@dataclass 
class COLMAPImage:
    id: int
    qvec: np.ndarray      # quaternion (w, x, y, z)
    tvec: np.ndarray       # translation
    camera_id: int
    name: str
    
    @property
    def R(self) -> np.ndarray:
        """Rotation matrix from quaternion."""
        w, x, y, z = self.qvec
        return np.array([
            [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z,     2*x*z + 2*w*y],
            [2*x*y + 2*w*z,     1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
            [2*x*z - 2*w*y,     2*y*z + 2*w*x,     1 - 2*x*x - 2*y*y],
        ])
    
    @property
    def camera_center(self) -> np.ndarray:
        """Camera center in world coordinates: C = -R^T @ t"""
        return -self.R.T @ self.tvec


@dataclass
class COLMAPPoint3D:
    id: int
    xyz: np.ndarray
    rgb: np.ndarray
    error: float


def read_colmap_binary(sparse_dir: str) -> tuple[
    dict[int, COLMAPCamera], 
    dict[int, COLMAPImage], 
    dict[int, COLMAPPoint3D]
]:
    """Read COLMAP binary format (cameras.bin, images.bin, points3D.bin)."""
    sparse = Path(sparse_dir)
    
    cameras = _read_cameras_binary(sparse / "cameras.bin")
    images = _read_images_binary(sparse / "images.bin")
    points3D = _read_points3d_binary(sparse / "points3D.bin")
    
    return cameras, images, points3D


def _read_cameras_binary(path: Path) -> dict[int, COLMAPCamera]:
    cameras = {}
    with open(path, "rb") as f:
        num_cameras = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cameras):
            cam_id = struct.unpack("<i", f.read(4))[0]
            model_id = struct.unpack("<i", f.read(4))[0]
            width = struct.unpack("<Q", f.read(8))[0]
            height = struct.unpack("<Q", f.read(8))[0]
            
            model_names = {0: "SIMPLE_PINHOLE", 1: "PINHOLE", 2: "SIMPLE_RADIAL",
                          3: "RADIAL", 4: "OPENCV", 5: "OPENCV_FISHEYE"}
            num_params = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8}
            
            model_name = model_names.get(model_id, f"UNKNOWN_{model_id}")
            n_params = num_params.get(model_id, 4)
            params = list(struct.unpack(f"<{n_params}d", f.read(8 * n_params)))
            
            cameras[cam_id] = COLMAPCamera(
                id=cam_id, model=model_name,
                width=width, height=height, params=params
            )
    return cameras


def _read_images_binary(path: Path) -> dict[int, COLMAPImage]:
    images = {}
    with open(path, "rb") as f:
        num_images = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_images):
            img_id = struct.unpack("<i", f.read(4))[0]
            qvec = np.array(struct.unpack("<4d", f.read(32)))
            tvec = np.array(struct.unpack("<3d", f.read(24)))
            cam_id = struct.unpack("<i", f.read(4))[0]
            
            name = b""
            while True:
                ch = f.read(1)
                if ch == b"\x00":
                    break
                name += ch
            name = name.decode("utf-8")
            
            # Read 2D points (we skip them for now)
            num_points2d = struct.unpack("<Q", f.read(8))[0]
            for _ in range(num_points2d):
                f.read(24)  # x, y, point3D_id
            
            images[img_id] = COLMAPImage(
                id=img_id, qvec=qvec, tvec=tvec,
                camera_id=cam_id, name=name
            )
    return images


def _read_points3d_binary(path: Path) -> dict[int, COLMAPPoint3D]:
    points = {}
    with open(path, "rb") as f:
        num_points = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_points):
            pt_id = struct.unpack("<Q", f.read(8))[0]
            xyz = np.array(struct.unpack("<3d", f.read(24)))
            rgb = np.array(struct.unpack("<3B", f.read(3)))
            error = struct.unpack("<d", f.read(8))[0]
            
            track_len = struct.unpack("<Q", f.read(8))[0]
            for _ in range(track_len):
                f.read(8)  # image_id, point2D_idx
            
            points[pt_id] = COLMAPPoint3D(
                id=pt_id, xyz=xyz, rgb=rgb, error=error
            )
    return points


# Also support text format (more common for feedforward model outputs)
def read_colmap_text(sparse_dir: str) -> tuple[
    dict[int, COLMAPCamera],
    dict[int, COLMAPImage],
    dict[int, COLMAPPoint3D]
]:
    """Read COLMAP text format."""
    sparse = Path(sparse_dir)
    
    cameras = {}
    images = {}
    points3D = {}
    
    # cameras.txt
    cam_file = sparse / "cameras.txt"
    if cam_file.exists():
        with open(cam_file) as f:
            for line in f:
                line = line.strip()
                if line.startswith("#") or not line:
                    continue
                parts = line.split()
                cam_id = int(parts[0])
                model = parts[1]
                w, h = int(parts[2]), int(parts[3])
                params = [float(x) for x in parts[4:]]
                cameras[cam_id] = COLMAPCamera(
                    id=cam_id, model=model, width=w, height=h, params=params
                )
    
    # images.txt (pairs of lines)
    img_file = sparse / "images.txt"
    if img_file.exists():
        with open(img_file) as f:
            lines = [l.strip() for l in f if not l.startswith("#") and l.strip()]
        
        for i in range(0, len(lines), 2):
            parts = lines[i].split()
            img_id = int(parts[0])
            qvec = np.array([float(x) for x in parts[1:5]])
            tvec = np.array([float(x) for x in parts[5:8]])
            cam_id = int(parts[8])
            name = parts[9]
            
            images[img_id] = COLMAPImage(
                id=img_id, qvec=qvec, tvec=tvec,
                camera_id=cam_id, name=name
            )
    
    # points3D.txt
    pts_file = sparse / "points3D.txt"
    if pts_file.exists():
        with open(pts_file) as f:
            for line in f:
                line = line.strip()
                if line.startswith("#") or not line:
                    continue
                parts = line.split()
                pt_id = int(parts[0])
                xyz = np.array([float(x) for x in parts[1:4]])
                rgb = np.array([int(x) for x in parts[4:7]])
                error = float(parts[7])
                
                points3D[pt_id] = COLMAPPoint3D(
                    id=pt_id, xyz=xyz, rgb=rgb, error=error
                )
    
    return cameras, images, points3D


# =============================================================================
# Geometric Cue Extraction
# =============================================================================

@dataclass
class GeometricCues:
    """Extracted geometric cues for VLM reasoning."""
    
    # Top-down occupancy grid (bird's eye view)
    occupancy_grid: np.ndarray          # 2D binary/density grid
    grid_resolution: float              # meters per pixel
    grid_origin: np.ndarray             # (x_min, z_min) world coords
    
    # Camera trajectory in XZ plane
    trajectory_2d: np.ndarray           # Nx2, camera centers projected to XZ
    trajectory_timestamps: list[str]    # frame names/timestamps
    
    # Estimated floor / ceiling height (floor_y is the real floor, ceiling_y the real ceiling)
    floor_y: float
    ceiling_y: float

    # Gravity direction (+1 if Y-down, -1 if Y-up)
    gravity_y_sign: float  # sign of Y component of gravity
    
    # Detected room transitions (sharp trajectory direction changes / door crossings)
    transition_points: list[dict]       # [{position: (x,z), frame_idx: int, ...}]
    
    # Approximate bounding box of entire space
    bounds_min: np.ndarray              # (x, z)
    bounds_max: np.ndarray              # (x, z)
    
    # Vertical surface clusters (potential walls)
    wall_segments: list[dict]           # [{start: (x,z), end: (x,z), confidence: float}]
    
    def total_area_m2(self) -> float:
        extent = self.bounds_max - self.bounds_min
        return float(extent[0] * extent[1])


class GeometricCueExtractor:
    """Extract geometric cues from COLMAP reconstruction for VLM consumption."""
    
    def __init__(
        self,
        sparse_dir: str,
        depth_maps_dir: Optional[str] = None,
        normal_maps_dir: Optional[str] = None,
        grid_resolution: float = 0.05,  # 5cm per pixel
        binary_format: bool = True,
    ):
        self.sparse_dir = sparse_dir
        self.depth_maps_dir = depth_maps_dir
        self.normal_maps_dir = normal_maps_dir
        self.grid_resolution = grid_resolution
        
        # Load COLMAP data
        if binary_format:
            self.cameras, self.images, self.points3D = read_colmap_binary(sparse_dir)
        else:
            self.cameras, self.images, self.points3D = read_colmap_text(sparse_dir)
    
    def extract(self) -> GeometricCues:
        """Extract all geometric cues."""
        
        # 1. Get point cloud
        pts = np.array([p.xyz for p in self.points3D.values()])
        
        if len(pts) == 0:
            raise ValueError("Empty point cloud — no 3D points in COLMAP reconstruction")

        # 2. Detect gravity direction from camera rotations
        gravity_y_sign = self._detect_gravity_y()
        
        # 3. Estimate floor/ceiling from Y histogram + gravity
        y_lo, y_hi = self._estimate_floor_ceiling(pts)
        if gravity_y_sign > 0:
            # Y points down → higher Y = closer to ground = floor
            floor_y, ceiling_y = y_hi, y_lo
        else:
            # Y points up → lower Y = closer to ground = floor
            floor_y, ceiling_y = y_lo, y_hi
        
        # 4. Filter points near floor level (structural points)
        lo, hi = min(floor_y, ceiling_y), max(floor_y, ceiling_y)
        mask = (pts[:, 1] >= lo - 0.5) & (pts[:, 1] <= hi + 0.5)
        structural_pts = pts[mask]
        
        # 5. Top-down occupancy grid
        occupancy, origin = self._make_occupancy_grid(structural_pts)
        
        # 6. Camera trajectory
        sorted_images = sorted(self.images.values(), key=lambda im: im.name)
        trajectory = np.array([im.camera_center for im in sorted_images])
        trajectory_2d = trajectory[:, [0, 2]]  # XZ plane
        timestamps = [im.name for im in sorted_images]
        
        # 7. Bounds
        bounds_min = np.array([pts[:, 0].min(), pts[:, 2].min()])
        bounds_max = np.array([pts[:, 0].max(), pts[:, 2].max()])
        
        # 8. Detect trajectory transitions (potential door crossings)
        transitions = self._detect_transitions(trajectory_2d, timestamps)
        
        # 9. Detect wall segments via RANSAC on vertical surfaces
        wall_segments = self._detect_wall_segments(
            structural_pts, min(floor_y, ceiling_y), max(floor_y, ceiling_y)
        )

        # 10. Remove wall segments the camera trajectory passes through
        wall_segments = self._filter_walls_by_trajectory(
            wall_segments, trajectory_2d, transitions
        )

        # 11. Merge near-duplicate segments (same wall detected multiple times)
        wall_segments = self._deduplicate_wall_segments(wall_segments)

        return GeometricCues(
            occupancy_grid=occupancy,
            grid_resolution=self.grid_resolution,
            grid_origin=origin,
            trajectory_2d=trajectory_2d,
            trajectory_timestamps=timestamps,
            floor_y=floor_y,
            ceiling_y=ceiling_y,
            gravity_y_sign=gravity_y_sign,
            transition_points=transitions,
            bounds_min=bounds_min,
            bounds_max=bounds_max,
            wall_segments=wall_segments,
        )
    
    def _detect_gravity_y(self) -> float:
        """Detect which way gravity points along the Y axis.

        In COLMAP, the camera coordinate frame has Y pointing down in
        the image.  We average the camera-Y direction (``R^T @ [0,1,0]``)
        across all images to find the world-space "down" vector, then
        return the sign of its Y component.

        Returns:
            +1.0 if Y-down (gravity is +Y), -1.0 if Y-up (gravity is -Y).
        """
        imgs = list(self.images.values())
        if not imgs:
            return -1.0  # default: assume Y-up

        downs = np.array([im.R.T @ np.array([0.0, 1.0, 0.0]) for im in imgs])
        mean_down = downs.mean(axis=0)
        y_component = mean_down[1]

        sign = 1.0 if y_component > 0 else -1.0
        direction = "Y-down" if sign > 0 else "Y-up"
        print(f"  Gravity detection: {direction} "
              f"(camera-down Y component = {y_component:+.4f})")
        return sign

    def _estimate_floor_ceiling(self, pts: np.ndarray) -> tuple[float, float]:
        """Return the two dominant horizontal-plane Y values as (y_lo, y_hi).

        The caller uses gravity direction to decide which is floor vs ceiling.
        """
        y_vals = pts[:, 1]
        
        n_bins = 200
        hist, bin_edges = np.histogram(y_vals, bins=n_bins)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        from scipy.ndimage import gaussian_filter1d
        hist_smooth = gaussian_filter1d(hist.astype(float), sigma=3)
        
        from scipy.signal import find_peaks
        peaks, properties = find_peaks(hist_smooth, distance=20, prominence=len(pts)*0.01)
        
        if len(peaks) >= 2:
            peak_ys = bin_centers[peaks]
            sorted_peaks = np.argsort(peak_ys)
            y_lo = float(peak_ys[sorted_peaks[0]])
            y_hi = float(peak_ys[sorted_peaks[-1]])
        elif len(peaks) == 1:
            y_lo = float(bin_centers[peaks[0]])
            y_hi = y_lo + 2.7
        else:
            y_lo = float(np.percentile(y_vals, 5))
            y_hi = float(np.percentile(y_vals, 95))
        
        return y_lo, y_hi
    
    def _make_occupancy_grid(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project points to top-down (XZ) occupancy grid."""
        x = pts[:, 0]
        z = pts[:, 2]
        
        x_min, x_max = x.min() - 0.5, x.max() + 0.5
        z_min, z_max = z.min() - 0.5, z.max() + 0.5
        
        res = self.grid_resolution
        nx = int(np.ceil((x_max - x_min) / res))
        nz = int(np.ceil((z_max - z_min) / res))
        
        grid = np.zeros((nz, nx), dtype=np.float32)
        
        xi = ((x - x_min) / res).astype(np.int32)
        zi = ((z - z_min) / res).astype(np.int32)
        
        xi = np.clip(xi, 0, nx - 1)
        zi = np.clip(zi, 0, nz - 1)
        
        np.add.at(grid, (zi, xi), 1)
        
        # Normalize to [0, 1]
        if grid.max() > 0:
            grid = grid / grid.max()
        
        origin = np.array([x_min, z_min])
        return grid, origin
    
    def _detect_transitions(
        self, trajectory_2d: np.ndarray, timestamps: list[str]
    ) -> list[dict]:
        """Detect potential room transitions from camera trajectory.
        
        Heuristic: Sharp changes in trajectory direction or speed often
        correspond to walking through doorways (narrow passages cause
        the person to slow down and turn).
        """
        if len(trajectory_2d) < 5:
            return []
        
        transitions = []
        
        # Compute velocity and direction changes
        velocities = np.diff(trajectory_2d, axis=0)
        speeds = np.linalg.norm(velocities, axis=1)
        
        # Direction changes (angle between consecutive velocity vectors)
        for i in range(1, len(velocities)):
            v1 = velocities[i-1]
            v2 = velocities[i]
            s1, s2 = np.linalg.norm(v1), np.linalg.norm(v2)
            
            if s1 < 1e-6 or s2 < 1e-6:
                continue
            
            cos_angle = np.clip(np.dot(v1, v2) / (s1 * s2), -1, 1)
            angle = np.arccos(cos_angle)
            
            # Large direction change (> 45 degrees) = potential transition
            if angle > np.pi / 4:
                transitions.append({
                    'position': trajectory_2d[i].tolist(),
                    'frame_idx': i,
                    'frame_name': timestamps[i] if i < len(timestamps) else "",
                    'angle_change_deg': float(np.degrees(angle)),
                    'speed_before': float(s1),
                    'speed_after': float(s2),
                })
        
        return transitions
    
    def _detect_wall_segments(
        self, pts: np.ndarray, floor_y: float, ceiling_y: float
    ) -> list[dict]:
        """Detect wall-like planar segments from point cloud.
        
        Strategy:
        1. Filter points that are at wall height (between floor+0.5m and ceiling-0.3m)
        2. Project to XZ plane
        3. Use RANSAC to find dominant line segments
        """
        # Filter to wall-height points
        wall_mask = (pts[:, 1] > floor_y + 0.3) & (pts[:, 1] < ceiling_y - 0.2)
        wall_pts = pts[wall_mask][:, [0, 2]]  # XZ only
        
        if len(wall_pts) < 50:
            return []
        
        segments = []
        remaining = wall_pts.copy()
        
        for _ in range(20):  # max 20 wall segments
            if len(remaining) < 30:
                break
            
            segment = self._ransac_line_2d(remaining, threshold=0.05, min_inliers=20)
            if segment is None:
                break
            
            segments.append(segment)
            
            # Remove inliers
            inlier_mask = segment.pop('_inlier_mask')
            remaining = remaining[~inlier_mask]
        
        return segments

    # ------------------------------------------------------------------
    # Trajectory-based wall filtering
    # ------------------------------------------------------------------

    @staticmethod
    def _segments_intersect(
        a1: np.ndarray, a2: np.ndarray,
        b1: np.ndarray, b2: np.ndarray,
    ) -> tuple[bool, np.ndarray | None]:
        """Test whether 2-D line segments (a1→a2) and (b1→b2) cross.

        Returns (True, intersection_point) or (False, None).
        Uses the cross-product straddle test.
        """
        d = a2 - a1
        e = b2 - b1
        denom = d[0] * e[1] - d[1] * e[0]

        if abs(denom) < 1e-12:
            return False, None          # parallel / collinear

        w = a1 - b1
        t = (e[0] * w[1] - e[1] * w[0]) / denom
        u = (d[0] * w[1] - d[1] * w[0]) / denom

        if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
            pt = a1 + t * d
            return True, pt

        return False, None

    def _filter_walls_by_trajectory(
        self,
        wall_segments: list[dict],
        trajectory_2d: np.ndarray,
        transitions: list[dict],
        door_tolerance: float = 0.5,
    ) -> list[dict]:
        """Remove wall segments that the camera trajectory crosses.

        A physical wall cannot exist where the camera has walked through.
        The one exception is a doorway: if the crossing point is close
        to a detected trajectory transition (direction change suggesting
        a door crossing), the wall is kept because it likely has a door
        opening the camera passed through.

        Args:
            wall_segments: candidate RANSAC wall segments.
            trajectory_2d: Nx2 camera positions in XZ.
            transitions: detected trajectory transition points.
            door_tolerance: max distance (m) from a transition point for
                a crossing to be considered a doorway.
        """
        if len(trajectory_2d) < 2:
            return wall_segments

        transition_pts = np.array(
            [t["position"] for t in transitions], dtype=np.float64
        ).reshape(-1, 2) if transitions else np.empty((0, 2))

        kept = []
        for seg in wall_segments:
            s = np.array(seg["start"])
            e = np.array(seg["end"])

            crossed = False
            crossing_near_door = False

            for i in range(len(trajectory_2d) - 1):
                hit, pt = self._segments_intersect(
                    trajectory_2d[i], trajectory_2d[i + 1], s, e
                )
                if not hit:
                    continue

                crossed = True

                # Check if this crossing is near a transition (door)
                if len(transition_pts) > 0:
                    dists = np.linalg.norm(transition_pts - pt, axis=1)
                    if dists.min() < door_tolerance:
                        crossing_near_door = True

            if not crossed or crossing_near_door:
                kept.append(seg)

        n_removed = len(wall_segments) - len(kept)
        if n_removed > 0:
            print(f"  Trajectory filter: removed {n_removed}/{len(wall_segments)} "
                  f"wall segments that the camera passed through")
        return kept

    def _deduplicate_wall_segments(
        self,
        segments: list[dict],
        angle_tol_deg: float = 8.0,
        dist_tol: float = 0.4,
    ) -> list[dict]:
        """Merge nearly-parallel, closely-spaced wall segments.

        RANSAC often detects the same physical wall multiple times with
        slightly different inlier sets.  This merges segments whose
        directions are within *angle_tol_deg* and whose midpoints are
        within *dist_tol* (perpendicular distance to the other line).
        When merging, the segment with more inliers is kept.
        """
        if len(segments) <= 1:
            return segments

        # Pre-compute direction angles and midpoints
        angles = []
        midpoints = []
        for seg in segments:
            s, e = np.array(seg["start"]), np.array(seg["end"])
            d = e - s
            angles.append(np.arctan2(d[1], d[0]) % np.pi)
            midpoints.append((s + e) / 2.0)

        angles = np.array(angles)
        midpoints = np.array(midpoints)

        merged = [False] * len(segments)
        keep = []

        for i in range(len(segments)):
            if merged[i]:
                continue

            # This segment survives; absorb any duplicates
            best = segments[i]

            si = np.array(best["start"])
            ei = np.array(best["end"])
            di = ei - si
            di_len = np.linalg.norm(di)
            if di_len < 1e-6:
                merged[i] = True
                continue
            ni = np.array([-di[1], di[0]]) / di_len  # perpendicular

            for j in range(i + 1, len(segments)):
                if merged[j]:
                    continue

                # Angle difference (handling 180° wrap)
                da = abs(angles[i] - angles[j])
                da = min(da, np.pi - da)
                if da > np.radians(angle_tol_deg):
                    continue

                # Perpendicular distance from j's midpoint to i's line
                perp_dist = abs(np.dot(midpoints[j] - si, ni))
                if perp_dist > dist_tol:
                    continue

                # They're duplicates — keep the one with more inliers
                merged[j] = True
                if segments[j]["n_inliers"] > best["n_inliers"]:
                    best = segments[j]

            keep.append(best)
            merged[i] = True

        n_dedup = len(segments) - len(keep)
        if n_dedup > 0:
            print(f"  Deduplication: merged {n_dedup} redundant segments "
                  f"({len(segments)} → {len(keep)})")
        return keep

    def _ransac_line_2d(
        self, 
        pts: np.ndarray, 
        threshold: float = 0.05,
        min_inliers: int = 20,
        n_iterations: int = 500
    ) -> Optional[dict]:
        """RANSAC line fitting in 2D. Returns best line segment."""
        n = len(pts)
        best_inliers = None
        best_count = 0
        
        for _ in range(n_iterations):
            # Sample 2 points
            idx = np.random.choice(n, 2, replace=False)
            p1, p2 = pts[idx]
            
            d = p2 - p1
            d_len = np.linalg.norm(d)
            if d_len < 1e-6:
                continue
            
            # Normal to line
            normal = np.array([-d[1], d[0]]) / d_len
            
            # Distances from all points to line
            dists = np.abs((pts - p1) @ normal)
            inliers = dists < threshold
            count = inliers.sum()
            
            if count > best_count:
                best_count = count
                best_inliers = inliers
        
        if best_count < min_inliers:
            return None
        
        # Fit line to inliers
        inlier_pts = pts[best_inliers]
        
        # Project inlier points onto the line to get segment endpoints
        mean = inlier_pts.mean(axis=0)
        centered = inlier_pts - mean
        
        # PCA to get line direction
        cov = centered.T @ centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        direction = eigvecs[:, -1]  # principal direction
        
        # Project onto direction to get endpoints
        projections = centered @ direction
        t_min, t_max = projections.min(), projections.max()
        
        start = mean + direction * t_min
        end = mean + direction * t_max
        
        length = float(np.linalg.norm(end - start))
        
        return {
            'start': start.tolist(),
            'end': end.tolist(),
            'length': length,
            'n_inliers': int(best_count),
            'confidence': float(best_count / len(pts)),
            '_inlier_mask': best_inliers,
        }
    
    def render_cues_image(self, cues: GeometricCues, output_path: str) -> str:
        """Render geometric cues as an annotated top-down image for VLM input.
        
        This is THE critical image that gets fed to the VLM along with video frames.
        It shows:
        - Occupancy grid (where structure was observed)
        - Camera trajectory (where the person walked)
        - Detected wall segments (potential walls)
        - Transition points (potential doors)
        - Scale bar
        """
        grid = cues.occupancy_grid
        h, w = grid.shape
        
        # Scale up for visibility
        scale = max(1, 800 // max(h, w))
        
        # Base image: occupancy grid
        img = np.zeros((h * scale, w * scale, 3), dtype=np.uint8)
        
        # Draw occupancy (white = high density)
        for y in range(h):
            for x in range(w):
                val = int(cues.occupancy_grid[y, x] * 255)
                img[y*scale:(y+1)*scale, x*scale:(x+1)*scale] = [val, val, val]
        
        # Helper: world coords to pixel coords
        def world_to_px(wx, wz):
            px = int((wx - cues.grid_origin[0]) / cues.grid_resolution * scale)
            py = int((wz - cues.grid_origin[1]) / cues.grid_resolution * scale)
            return (px, py)
        
        # Draw wall segments (red lines)
        for seg in cues.wall_segments:
            p1 = world_to_px(seg['start'][0], seg['start'][1])
            p2 = world_to_px(seg['end'][0], seg['end'][1])
            cv2.line(img, p1, p2, (0, 0, 255), max(1, scale // 2))
        
        # Draw camera trajectory (green line)
        for i in range(len(cues.trajectory_2d) - 1):
            p1 = world_to_px(cues.trajectory_2d[i, 0], cues.trajectory_2d[i, 1])
            p2 = world_to_px(cues.trajectory_2d[i+1, 0], cues.trajectory_2d[i+1, 1])
            cv2.line(img, p1, p2, (0, 255, 0), max(1, scale // 3))
        
        # Draw transition points (yellow circles)
        for trans in cues.transition_points:
            pos = world_to_px(trans['position'][0], trans['position'][1])
            cv2.circle(img, pos, scale * 2, (0, 255, 255), -1)
            cv2.putText(img, "D?", (pos[0]+scale, pos[1]-scale), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4 * scale / 4, (0, 255, 255), 1)
        
        # Draw start/end of trajectory
        if len(cues.trajectory_2d) > 0:
            start = world_to_px(cues.trajectory_2d[0, 0], cues.trajectory_2d[0, 1])
            end = world_to_px(cues.trajectory_2d[-1, 0], cues.trajectory_2d[-1, 1])
            cv2.circle(img, start, scale * 3, (255, 0, 0), -1)  # Blue = start
            cv2.circle(img, end, scale * 3, (255, 0, 255), -1)   # Magenta = end
        
        # Scale bar (1 meter)
        bar_len_px = int(1.0 / cues.grid_resolution * scale)
        bar_y = img.shape[0] - 20
        cv2.line(img, (10, bar_y), (10 + bar_len_px, bar_y), (255, 255, 255), 2)
        cv2.putText(img, "1m", (10, bar_y - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Legend
        legend_y = 20
        for label, color in [("Occupancy", (200,200,200)), ("Walls", (0,0,255)), 
                             ("Trajectory", (0,255,0)), ("Transitions", (0,255,255))]:
            cv2.circle(img, (15, legend_y), 5, color, -1)
            cv2.putText(img, label, (25, legend_y + 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            legend_y += 20
        
        cv2.imwrite(output_path, img)
        return output_path


# =============================================================================
# VLM Prompting for Floor Plan Estimation
# =============================================================================

class VLMFloorPlanEstimator:
    """Uses a VLM (Claude, GPT-4V, etc.) to reason about floor plan layout.
    
    Strategy:
    1. Show the VLM: top-down occupancy image + key video frames + wall segments
    2. Ask it to output a structured floor plan JSON
    3. Parse the JSON into our DSL
    
    The VLM acts as the "human reasoning" component that can:
    - Infer room boundaries from partial observations
    - Distinguish doors from unobserved walls
    - Apply common-sense priors about apartment layouts
    - Handle the combinatorial topology problem
    """
    
    @staticmethod
    def build_system_prompt() -> str:
        return """You are an expert architectural floor plan estimator. Given:
1. A top-down occupancy map from a 3D reconstruction of an apartment
2. Key video frames from a walkthrough
3. Detected wall segments and camera trajectory
4. Geometric measurements

Your task is to estimate the complete floor plan as a structured JSON.

CRITICAL RULES:
- Rooms MUST be closed polygons (all vertices connected)
- Vertices MUST be in counter-clockwise order
- All measurements in METERS
- Wall indices: wall_i connects vertex_i to vertex_(i+1) % N
- t_position for doors: 0.0 = start of wall, 1.0 = end, 0.5 = center
- Every door must specify connects_to (the adjacent room name)
- Room types: living_room, bedroom, kitchen, bathroom, hallway, closet, dining_room, study
- Typical apartment dimensions:
  * Living room: 3.5-6m x 3-5m
  * Bedroom: 2.5-4.5m x 3-4.5m
  * Bathroom: 1.5-3m x 2-3m
  * Kitchen: 2-4m x 2.5-4m
  * Hallway: 1-1.5m x 2-6m
  * Closet: 0.6-1.5m x 1-2m

IMPORTANT: Even if some walls are not visible in the data, you should
COMPLETE the floor plan using architectural common sense. Every room
must be a closed polygon.

Output ONLY valid JSON matching this schema (no markdown, no explanation):
{
  "name": "apartment_floorplan",
  "default_ceiling_height": 2.7,
  "rooms": [
    {
      "name": "room_name",
      "room_type": "living_room",
      "vertices": [[x1, z1], [x2, z2], ...],
      "height": 2.7,
      "wall_thickness": 0.12,
      "doors": [
        {
          "wall_idx": 0,
          "t_position": 0.5,
          "width": 0.9,
          "height": 2.1,
          "connects_to": "other_room",
          "door_type": "standard"
        }
      ],
      "windows": [
        {
          "wall_idx": 2,
          "t_position": 0.5,
          "width": 1.2,
          "height": 1.2,
          "sill_height": 0.9
        }
      ]
    }
  ]
}"""
    
    @staticmethod
    def build_user_prompt(cues: GeometricCues, extra_context: str = "") -> str:
        """Build the user prompt with geometric cues as text."""
        
        prompt = f"""Estimate the floor plan of this apartment based on the following geometric data.

## Space Dimensions
- Approximate total footprint: {cues.total_area_m2():.1f} m²
- Bounds: X=[{cues.bounds_min[0]:.2f}, {cues.bounds_max[0]:.2f}]m, Z=[{cues.bounds_min[1]:.2f}, {cues.bounds_max[1]:.2f}]m
- Estimated floor height: {cues.floor_y:.2f}m
- Estimated ceiling height: {cues.ceiling_y:.2f}m
- Room height: {cues.ceiling_y - cues.floor_y:.2f}m

## Camera Trajectory
The camera walked through {len(cues.trajectory_2d)} positions.
- Start: ({cues.trajectory_2d[0, 0]:.2f}, {cues.trajectory_2d[0, 1]:.2f})
- End: ({cues.trajectory_2d[-1, 0]:.2f}, {cues.trajectory_2d[-1, 1]:.2f})

## Potential Room Transitions (door crossings)
"""
        for i, trans in enumerate(cues.transition_points):
            prompt += (
                f"  {i+1}. At ({trans['position'][0]:.2f}, {trans['position'][1]:.2f}), "
                f"direction change: {trans['angle_change_deg']:.0f}°\n"
            )
        
        prompt += f"\n## Detected Wall Segments ({len(cues.wall_segments)} found)\n"
        for i, seg in enumerate(cues.wall_segments):
            prompt += (
                f"  {i+1}. ({seg['start'][0]:.2f}, {seg['start'][1]:.2f}) → "
                f"({seg['end'][0]:.2f}, {seg['end'][1]:.2f}), "
                f"length={seg['length']:.2f}m, confidence={seg['confidence']:.2f}\n"
            )
        
        if extra_context:
            prompt += f"\n## Additional Context from Video\n{extra_context}\n"
        
        prompt += """
## Instructions
Based on the above data and the accompanying occupancy map image:
1. Identify all rooms and their approximate boundaries
2. Complete any partially observed walls
3. Mark door locations where room transitions were detected
4. Output the complete floor plan as JSON

Remember: output ONLY the JSON, no other text."""
        
        return prompt
    
    @staticmethod
    def build_video_frame_analysis_prompt() -> str:
        """Prompt for analyzing individual video frames before floor plan estimation.
        
        Run this FIRST on sampled video frames to extract room-level information
        that the occupancy grid alone can't provide.
        """
        return """Analyze these video frames from an apartment walkthrough and describe:

1. ROOMS: List every distinct room/space visible. For each:
   - Room type (living room, kitchen, bedroom, bathroom, hallway, etc.)
   - Approximate size (small/medium/large)
   - Notable features (windows, counters, fixtures)
   
2. TRANSITIONS: Describe how rooms connect:
   - Which rooms are adjacent?
   - What type of opening connects them? (door, archway, open plan)
   - Approximate door positions on walls

3. LAYOUT: Describe the overall apartment layout:
   - Is it a corridor/hallway-based layout or open plan?
   - How many bedrooms, bathrooms?
   - Where is the entrance?

4. WALLS & GEOMETRY:
   - Are walls mostly at right angles (Manhattan world)?
   - Any curved or angled walls?
   - Approximate ceiling height

Be specific and quantitative where possible. This information will be used
to generate a floor plan."""


# =============================================================================
# Geometric Refinement
# =============================================================================

class FloorPlanRefiner:
    """Refine VLM-predicted floor plan using geometric observations.
    
    The VLM gives us topology and approximate dimensions. 
    This refiner adjusts vertex positions to better match the observed point cloud.
    
    Methods:
    1. Manhattan regularization: snap walls to dominant orthogonal directions
    2. Wall alignment: shift walls to align with detected wall segments
    3. Scale correction: adjust overall scale to match point cloud extent
    """
    
    def __init__(self, floorplan: FloorPlan, cues: GeometricCues):
        self.fp = floorplan
        self.cues = cues
    
    def refine(self) -> FloorPlan:
        """Apply all refinements."""
        self._rotate_to_manhattan_basis()
        self._manhattan_regularize()
        self._align_to_wall_segments()
        self._scale_correction()
        self._translate_to_point_cloud()
        self._align_floor_height()
        self._enforce_shared_walls()
        return self.fp
    
    def _rotate_to_manhattan_basis(self):
        """Globally rotate the floor plan to match the point cloud orientation.

        The VLM typically produces axis-aligned layouts (walls at 0°/90°)
        because it has no way to know the COLMAP reconstruction's
        orientation.  This step detects the dominant wall direction in
        the point cloud, the dominant direction in the VLM floor plan,
        and rotates all room vertices to close the gap.
        """
        pc_basis = self._detect_manhattan_basis()

        # Detect the VLM floor plan's dominant direction
        fp_angles = []
        fp_lengths = []
        for room in self.fp.rooms:
            v = np.array(room.vertices_2d)
            for i in range(len(v)):
                j = (i + 1) % len(v)
                edge = v[j] - v[i]
                length = np.linalg.norm(edge)
                if length < 0.1:
                    continue
                a = np.arctan2(edge[1], edge[0]) % np.pi
                fp_angles.append(a)
                fp_lengths.append(length)

        if not fp_angles:
            return

        fp_angles = np.array(fp_angles)
        fp_lengths = np.array(fp_lengths)

        # Same circular-mean trick to find the VLM floor plan's basis
        quad = fp_angles * 4.0
        sx = np.sum(fp_lengths * np.cos(quad))
        sy = np.sum(fp_lengths * np.sin(quad))
        fp_basis = (np.arctan2(sy, sx) / 4.0) % (np.pi / 2)

        # Rotation needed to align VLM basis → point cloud basis
        delta = pc_basis - fp_basis

        # Normalize to [-π/4, π/4] (smallest rotation within 90° symmetry)
        while delta > np.pi / 4:
            delta -= np.pi / 2
        while delta < -np.pi / 4:
            delta += np.pi / 2

        if abs(delta) < np.radians(2.0):
            return

        # Rotate all room vertices around the floor plan centroid
        all_verts = []
        for room in self.fp.rooms:
            all_verts.extend(room.vertices_2d)
        centroid = np.array(all_verts).mean(axis=0)

        cos_d, sin_d = np.cos(delta), np.sin(delta)
        rot = np.array([[cos_d, -sin_d], [sin_d, cos_d]])

        for room in self.fp.rooms:
            verts = np.array(room.vertices_2d, dtype=np.float64)
            centered = verts - centroid
            rotated = (rot @ centered.T).T + centroid
            room.vertices_2d = [tuple(v) for v in rotated]

    def _manhattan_regularize(self, angle_threshold_deg: float = 10.0):
        """Snap wall directions to the dominant orthogonal orientation.

        Instead of assuming walls align with the world X/Z axes, we first
        detect the dominant wall direction from the RANSAC wall segments,
        then snap VLM-predicted walls to multiples of 90° relative to
        that direction.  This handles reconstructions where the apartment
        is rotated arbitrarily in the COLMAP coordinate frame.
        """
        basis = self._detect_manhattan_basis()

        for room in self.fp.rooms:
            verts = np.array(room.vertices_2d, dtype=np.float64)
            n = len(verts)

            for i in range(n):
                j = (i + 1) % n
                edge = verts[j] - verts[i]
                angle = np.arctan2(edge[1], edge[0])

                # Express angle relative to the detected basis
                rel = angle - basis
                snapped_rel = round(rel / (np.pi / 2)) * (np.pi / 2)

                if abs(rel - snapped_rel) < np.radians(angle_threshold_deg):
                    snapped = basis + snapped_rel
                    length = np.linalg.norm(edge)
                    new_edge = np.array([np.cos(snapped), np.sin(snapped)]) * length
                    verts[j] = verts[i] + new_edge

            room.vertices_2d = [tuple(v) for v in verts]

    def _detect_manhattan_basis(self) -> float:
        """Find the dominant wall orientation from RANSAC wall segments.

        Returns the basis angle (radians) such that most walls are near
        ``basis + k * pi/2`` for integer *k*.  Uses length-weighted
        circular statistics on doubled angles to handle the 180°
        periodicity of undirected lines.
        """
        segments = self.cues.wall_segments
        if not segments:
            return 0.0

        angles = []
        weights = []
        for seg in segments:
            d = np.array(seg["end"]) - np.array(seg["start"])
            a = np.arctan2(d[1], d[0]) % np.pi          # 0 .. π
            angles.append(a)
            weights.append(seg["length"])

        angles = np.array(angles)
        weights = np.array(weights)

        # Double angles so 0° and 180° become 0° and 360° (full circle),
        # then quadruple to collapse the 4-fold 90° symmetry into one peak.
        quad = angles * 4.0
        sx = np.sum(weights * np.cos(quad))
        sy = np.sum(weights * np.sin(quad))
        mean_quad = np.arctan2(sy, sx)

        basis = (mean_quad / 4.0) % (np.pi / 2)
        return float(basis)
    
    def _align_to_wall_segments(self, max_shift: float = 0.3):
        """Shift room walls to align with detected wall segments from point cloud.
        
        For each detected wall segment, find the closest room wall edge
        and shift it to match (up to max_shift meters).
        """
        for seg in self.cues.wall_segments:
            seg_start = np.array(seg['start'])
            seg_end = np.array(seg['end'])
            seg_mid = (seg_start + seg_end) / 2
            seg_dir = seg_end - seg_start
            seg_len = np.linalg.norm(seg_dir)
            if seg_len < 0.3:
                continue
            seg_dir /= seg_len
            seg_normal = np.array([-seg_dir[1], seg_dir[0]])
            
            # Find closest room wall
            best_dist = float('inf')
            best_room = None
            best_wall_idx = None
            
            for room in self.fp.rooms:
                verts = np.array(room.vertices_2d)
                for wi in range(room.n_walls):
                    wa = verts[wi]
                    wb = verts[(wi + 1) % len(verts)]
                    
                    wall_mid = (wa + wb) / 2
                    dist = abs(np.dot(wall_mid - seg_mid, seg_normal))
                    
                    if dist < best_dist and dist < max_shift:
                        # Also check direction alignment
                        wall_dir = wb - wa
                        wall_len = np.linalg.norm(wall_dir)
                        if wall_len > 0.1:
                            wall_dir /= wall_len
                            alignment = abs(np.dot(wall_dir, seg_dir))
                            if alignment > 0.8:  # roughly parallel
                                best_dist = dist
                                best_room = room
                                best_wall_idx = wi
            
            if best_room is not None and best_wall_idx is not None:
                # Shift the wall toward the detected segment
                verts = np.array(best_room.vertices_2d, dtype=np.float64)
                wi = best_wall_idx
                wj = (wi + 1) % len(verts)
                
                wall_mid = (verts[wi] + verts[wj]) / 2
                shift = np.dot(seg_mid - wall_mid, seg_normal) * seg_normal
                shift = np.clip(shift, -max_shift, max_shift)
                
                verts[wi] += shift
                verts[wj] += shift
                best_room.vertices_2d = [tuple(v) for v in verts]
    
    def _scale_correction(self):
        """Correct overall scale by comparing floor plan extent to point cloud extent."""
        # Get floor plan bounds
        all_verts = []
        for room in self.fp.rooms:
            all_verts.extend(room.vertices_2d)
        
        if not all_verts:
            return
        
        fp_verts = np.array(all_verts)
        fp_extent = fp_verts.max(axis=0) - fp_verts.min(axis=0)
        pc_extent = self.cues.bounds_max - self.cues.bounds_min
        
        # Scale factor per axis
        scale = pc_extent / (fp_extent + 1e-6)
        
        # Use average scale if both axes are reasonable
        if 0.5 < scale[0] / scale[1] < 2.0:
            avg_scale = scale.mean()
        else:
            # Large anisotropy — something is wrong, don't scale
            return
        
        # Only apply if scale correction is modest (0.7 to 1.4)
        if 0.7 < avg_scale < 1.4:
            for room in self.fp.rooms:
                verts = np.array(room.vertices_2d, dtype=np.float64)
                center = verts.mean(axis=0)
                verts = center + (verts - center) * avg_scale
                room.vertices_2d = [tuple(v) for v in verts]
    
    def _translate_to_point_cloud(self):
        """Translate the floor plan so its XZ centroid matches the point cloud centroid.

        The VLM may output coordinates starting at (0, 0) rather than in the
        same frame as the COLMAP reconstruction.  After scale correction, a
        single global translation aligns the two.
        """
        all_verts = []
        for room in self.fp.rooms:
            all_verts.extend(room.vertices_2d)
        if not all_verts:
            return

        fp_verts = np.array(all_verts)
        fp_center = (fp_verts.min(axis=0) + fp_verts.max(axis=0)) / 2
        pc_center = (self.cues.bounds_min + self.cues.bounds_max) / 2

        shift = pc_center - fp_center

        if np.linalg.norm(shift) < 0.01:
            return

        for room in self.fp.rooms:
            verts = np.array(room.vertices_2d, dtype=np.float64)
            verts += shift
            room.vertices_2d = [tuple(v) for v in verts]

    def _align_floor_height(self):
        """Set each room's floor_elevation and height from the point cloud.

        The VLM typically leaves floor_elevation at 0 and guesses height.
        We override both with the detected floor_y / ceiling_y so the mesh
        sits at the same Y level as the COLMAP reconstruction.

        Convention: ``floor_elevation`` is always the lower Y value and
        ``height`` is always positive, regardless of whether Y points up
        or down in the reconstruction.
        """
        y_lo = min(self.cues.floor_y, self.cues.ceiling_y)
        y_hi = max(self.cues.floor_y, self.cues.ceiling_y)
        height = y_hi - y_lo

        if height < 1.0:
            return

        for room in self.fp.rooms:
            room.floor_elevation = y_lo
            room.height = height

    def _enforce_shared_walls(self, merge_threshold: float = 0.3):
        """Ensure adjacent rooms share exact wall positions.
        
        When two rooms have doors connecting them, their shared wall
        should have identical vertex positions. This resolves the
        "two slightly different walls" problem.
        """
        for room in self.fp.rooms:
            for door in room.doors:
                if not door.connects_to:
                    continue
                
                target = self.fp.get_room(door.connects_to)
                if target is None:
                    continue
                
                # Find the wall in room that has this door
                a, b = room.wall_segment(door.wall_idx)
                
                # Find the matching wall in target room
                best_match = None
                best_dist = float('inf')
                
                for wi in range(target.n_walls):
                    ta, tb = target.wall_segment(wi)
                    
                    # Check both orientations (walls might be reversed)
                    d1 = np.linalg.norm(a - ta) + np.linalg.norm(b - tb)
                    d2 = np.linalg.norm(a - tb) + np.linalg.norm(b - ta)
                    d = min(d1, d2)
                    
                    if d < best_dist and d < merge_threshold * 2:
                        best_dist = d
                        best_match = wi
                
                if best_match is not None:
                    # Average the wall positions
                    ta, tb = target.wall_segment(best_match)
                    
                    d1 = np.linalg.norm(a - ta) + np.linalg.norm(b - tb)
                    d2 = np.linalg.norm(a - tb) + np.linalg.norm(b - ta)
                    
                    verts_r = list(room.vertices_2d)
                    verts_t = list(target.vertices_2d)
                    
                    ri, rj = door.wall_idx, (door.wall_idx + 1) % room.n_walls
                    ti, tj = best_match, (best_match + 1) % target.n_walls
                    
                    if d1 <= d2:
                        # Same orientation
                        avg_a = tuple(((np.array(verts_r[ri]) + np.array(verts_t[ti])) / 2))
                        avg_b = tuple(((np.array(verts_r[rj]) + np.array(verts_t[tj])) / 2))
                        verts_r[ri] = avg_a
                        verts_r[rj] = avg_b
                        verts_t[ti] = avg_a
                        verts_t[tj] = avg_b
                    else:
                        # Reversed orientation
                        avg_a = tuple(((np.array(verts_r[ri]) + np.array(verts_t[tj])) / 2))
                        avg_b = tuple(((np.array(verts_r[rj]) + np.array(verts_t[ti])) / 2))
                        verts_r[ri] = avg_a
                        verts_r[rj] = avg_b
                        verts_t[tj] = avg_a
                        verts_t[ti] = avg_b
                    
                    room.vertices_2d = verts_r
                    target.vertices_2d = verts_t


# =============================================================================
# Full Pipeline Entry Point
# =============================================================================

def _sample_frames(frame_dir: Path, n: int = 8) -> list[str]:
    """Sample up to *n* evenly-spaced frames from a directory."""
    frames = sorted(frame_dir.glob("*.jpg")) + sorted(frame_dir.glob("*.png"))
    if not frames:
        return []
    if len(frames) > n:
        indices = np.linspace(0, len(frames) - 1, n, dtype=int)
        frames = [frames[i] for i in indices]
    return [str(f) for f in frames]


def _create_seg_overlays(
    frames_dir: str,
    seg_dirs: dict[str, str],
    output_dir: str,
    n: int = 8,
    sam3_frames_dir: str | None = None,
) -> list[str]:
    """Create overlay images: original frame + coloured segmentation masks.

    SAM3 outputs masks numbered 0-indexed (``000000.png``, ``000001.png``,
    ...) based on the **sorted** order of the frames it received.  The
    original video frames may have 1-based or arbitrary names.  This
    function builds a positional mapping so the correct mask is paired
    with the correct frame.

    Args:
        frames_dir: directory with original video frames.
        seg_dirs: ``{class_name: mask_directory}``.
        output_dir: where to write overlay JPEGs.
        n: max number of overlay images to create.
        sam3_frames_dir: directory SAM3 actually processed (may be a
            subsampled subset).  If *None*, assumes SAM3 ran on
            *frames_dir* directly.

    Returns a list of saved overlay image paths (up to *n*).
    """
    frame_dir = Path(frames_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    all_frame_paths = sorted(
        list(frame_dir.glob("*.jpg")) + list(frame_dir.glob("*.png"))
    )
    if not all_frame_paths:
        return []

    # --- Build frame → SAM3 mask-index mapping ---------------------------
    # SAM3 sorts its input directory and numbers outputs 0, 1, 2, ...
    sam3_dir = Path(sam3_frames_dir) if sam3_frames_dir else frame_dir
    sam3_sorted = sorted(
        list(sam3_dir.glob("*.jpg")) + list(sam3_dir.glob("*.png"))
    )

    if sam3_dir == frame_dir:
        # No subsampling: i-th sorted frame → mask i
        frame_name_to_mask_idx = {
            f.name: i for i, f in enumerate(sam3_sorted)
        }
    else:
        # Subsampling happened: sam3 frames are symlinks to originals.
        # Resolve symlinks to map original frame name → SAM3 index.
        frame_name_to_mask_idx = {}
        for i, sf in enumerate(sam3_sorted):
            real = sf.resolve()
            frame_name_to_mask_idx[real.name] = i

    # --- Select frames for overlay (evenly spaced) -----------------------
    frame_paths = all_frame_paths
    if len(frame_paths) > n:
        indices = np.linspace(0, len(frame_paths) - 1, n, dtype=int)
        frame_paths = [frame_paths[i] for i in indices]

    colours = {
        "doors": (0, 0, 255),
        "windows": (255, 200, 0),
        "walls": (0, 255, 0),
        "floor": (200, 200, 200),
        "ceiling": (180, 180, 255),
        "furniture": (255, 128, 0),
    }

    overlay_paths: list[str] = []
    for fp in frame_paths:
        img = cv2.imread(str(fp))
        if img is None:
            continue
        h, w = img.shape[:2]
        overlay = img.copy()

        # Determine the SAM3 mask index for this frame
        mask_idx = frame_name_to_mask_idx.get(fp.name)
        if mask_idx is None:
            # Try resolving in case fp itself is a symlink
            mask_idx = frame_name_to_mask_idx.get(fp.resolve().name)

        for cls_name, mask_dir in seg_dirs.items():
            mask = None

            # Primary: use the positional SAM3 index
            if mask_idx is not None:
                cand = Path(mask_dir) / f"{mask_idx:06d}.png"
                if cand.exists():
                    from PIL import Image as _PILImage
                    mask = np.array(_PILImage.open(str(cand)).convert("L"))

            # Fallback: try matching by stem name (for non-SAM3 masks)
            if mask is None:
                stem = fp.stem
                for cand in [
                    Path(mask_dir) / f"{stem}.png",
                    Path(mask_dir) / f"{stem}_{cls_name}.png",
                ]:
                    if cand.exists():
                        from PIL import Image as _PILImage
                        mask = np.array(_PILImage.open(str(cand)).convert("L"))
                        break

            if mask is None:
                continue
            mask = cv2.resize(mask, (w, h))
            colour = colours.get(cls_name.lower(), (255, 0, 255))
            colour_layer = np.full_like(img, colour, dtype=np.uint8)
            alpha = (mask > 127).astype(np.float32) * 0.4
            for c in range(3):
                overlay[:, :, c] = (
                    overlay[:, :, c] * (1 - alpha) + colour_layer[:, :, c] * alpha
                ).astype(np.uint8)

        out_path = str(out / f"seg_overlay_{fp.stem}.jpg")
        cv2.imwrite(out_path, overlay)
        overlay_paths.append(out_path)

    return overlay_paths


def run_pipeline(
    sparse_dir: str,
    video_frames_dir: Optional[str] = None,
    output_dir: str = "output",
    vlm_callback=None,
    binary_format: bool = True,
    seg_dirs: Optional[dict[str, str]] = None,
    num_vlm_frames: int = 8,
    sam3_frames_dir: Optional[str] = None,
) -> FloorPlan:
    """Run the complete floor plan estimation pipeline.

    Args:
        sparse_dir: Path to COLMAP sparse reconstruction.
        video_frames_dir: Path to sampled video frames (for VLM).
        output_dir: Where to save outputs.
        vlm_callback: ``(system: str, user: str, image_paths: list[str]) -> str``.
        binary_format: Whether COLMAP files are binary (True) or text (False).
        seg_dirs: Optional dict mapping class name (e.g. ``"doors"``) to a
            directory of per-frame binary mask PNGs from SAM3.
        num_vlm_frames: How many sampled video frames to send to the VLM.
        sam3_frames_dir: Directory SAM3 actually processed (may differ from
            *video_frames_dir* if frames were subsampled).  Used to
            correctly map frame filenames to 0-indexed SAM3 mask PNGs.

    Returns:
        Refined FloorPlan object.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    n_steps = 5 + (1 if seg_dirs else 0)
    step = 0

    print("=" * 60)
    print("Floor Plan Estimation Pipeline")
    print("=" * 60)

    # --- geometric cues ---------------------------------------------------
    step += 1
    print(f"\n[{step}/{n_steps}] Extracting geometric cues from COLMAP reconstruction...")
    extractor = GeometricCueExtractor(sparse_dir, binary_format=binary_format)
    cues = extractor.extract()
    print(f"  - Point cloud bounds: {cues.bounds_min} to {cues.bounds_max}")
    print(f"  - Floor/ceiling Y: {cues.floor_y:.2f} / {cues.ceiling_y:.2f}")
    print(f"  - Room height: {cues.ceiling_y - cues.floor_y:.2f}m")
    print(f"  - Trajectory: {len(cues.trajectory_2d)} positions")
    print(f"  - Detected wall segments: {len(cues.wall_segments)}")
    print(f"  - Potential transitions: {len(cues.transition_points)}")

    # --- render cues image ------------------------------------------------
    step += 1
    print(f"\n[{step}/{n_steps}] Rendering top-down cues image...")
    cues_img_path = str(out / "topdown_cues.png")
    extractor.render_cues_image(cues, cues_img_path)
    print(f"  - Saved to {cues_img_path}")

    # --- segmentation overlays (optional) ---------------------------------
    seg_overlay_paths: list[str] = []
    seg_context = ""
    if seg_dirs:
        step += 1
        print(f"\n[{step}/{n_steps}] Creating segmentation overlay images...")
        if video_frames_dir:
            overlay_dir = str(out / "seg_overlays")
            seg_overlay_paths = _create_seg_overlays(
                video_frames_dir, seg_dirs, overlay_dir, n=num_vlm_frames,
                sam3_frames_dir=sam3_frames_dir,
            )
            print(f"  - Created {len(seg_overlay_paths)} overlay images")
        seg_classes = ", ".join(seg_dirs.keys())
        seg_context = (
            f"\nSegmentation masks are available for: {seg_classes}. "
            "The overlay images show detected regions highlighted on the video frames. "
            "Use these to identify door/window locations precisely.\n"
        )

    # --- VLM reasoning ----------------------------------------------------
    step += 1
    print(f"\n[{step}/{n_steps}] Running VLM floor plan estimation...")
    if vlm_callback is not None:
        system = VLMFloorPlanEstimator.build_system_prompt()
        user = VLMFloorPlanEstimator.build_user_prompt(cues, extra_context=seg_context)

        images: list[str] = [cues_img_path]
        if video_frames_dir:
            images.extend(_sample_frames(Path(video_frames_dir), n=num_vlm_frames))
        images.extend(seg_overlay_paths)

        json_str = vlm_callback(system, user, images)
    else:
        print("  - No VLM callback provided, using example floor plan")
        fp = example_apartment_floorplan()
        json_str = fp.to_json()

    # --- parse VLM output -------------------------------------------------
    step += 1
    print(f"\n[{step}/{n_steps}] Parsing VLM output...")
    if "```json" in json_str:
        json_str = json_str.split("```json")[1].split("```")[0]
    elif "```" in json_str:
        json_str = json_str.split("```")[1].split("```")[0]

    fp = FloorPlan.from_json(json_str.strip())
    warnings = fp.validate_topology()
    print(f"  - Parsed {len(fp.rooms)} rooms")
    if warnings:
        print(f"  - Topology warnings: {len(warnings)}")
        for w in warnings:
            print(f"    * {w}")

    # --- geometric refinement ---------------------------------------------
    step += 1
    print(f"\n[{step}/{n_steps}] Refining floor plan with geometric observations...")
    refiner = FloorPlanRefiner(fp, cues)
    fp = refiner.refine()

    # --- export results ---------------------------------------------------
    from floorplan_dsl import FloorPlanMeshCompiler

    json_path = str(out / "floorplan.json")
    with open(json_path, "w") as f:
        f.write(fp.to_json())

    gravity_y = cues.gravity_y_sign

    compiler = FloorPlanMeshCompiler(fp, gravity_y_sign=gravity_y)
    combined = compiler.compile_all()

    obj_path = str(out / "floorplan.obj")
    ply_path = str(out / "floorplan.ply")
    compiler.export(obj_path)
    compiler.export(ply_path, file_format="ply")
    compiler.export_per_room(str(out / "rooms/"))

    # Open-top variant (no ceiling) for top-down inspection
    compiler_open = FloorPlanMeshCompiler(fp, gravity_y_sign=gravity_y)
    open_mesh = compiler_open.compile_all(skip_ceiling=True)
    open_ply_path = str(out / "floorplan_open.ply")
    compiler_open.export(open_ply_path, file_format="ply")

    print(f"\n{'=' * 60}")
    print("Done! Output:")
    print(f"  - Floor plan JSON: {json_path}")
    print(f"  - Combined mesh:   {obj_path} ({len(combined.vertices)} verts, {len(combined.faces)} faces)")
    print(f"  - Combined PLY:    {ply_path} (use this alongside points.ply in Blender)")
    print(f"  - Open-top PLY:    {open_ply_path} (no ceiling, for top-down view)")
    print(f"  - Per-room meshes: {out / 'rooms/'}")
    print(f"  - Top-down cues:   {cues_img_path}")
    print(f"{'=' * 60}")

    return fp


# Import for pipeline
from floorplan_dsl import example_apartment_floorplan


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python pipeline.py <colmap_sparse_dir> [video_frames_dir] [output_dir]")
        print("       python pipeline.py --help  (for run.py end-to-end mode)")
        print("\nRunning with example data...")

        fp = example_apartment_floorplan()
        from floorplan_dsl import FloorPlanMeshCompiler

        compiler = FloorPlanMeshCompiler(fp)
        mesh = compiler.compile_all()

        Path("output").mkdir(exist_ok=True)
        compiler.export("output/example_apartment.obj")
        compiler.export_per_room("output/rooms/")

        with open("output/example_apartment.json", "w") as f:
            f.write(fp.to_json())

        print(f"Example apartment: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
        print("Exported to output/")
    else:
        sparse_dir = sys.argv[1]
        frames_dir = sys.argv[2] if len(sys.argv) > 2 else None
        output_dir = sys.argv[3] if len(sys.argv) > 3 else "output"

        fp = run_pipeline(
            sparse_dir=sparse_dir,
            video_frames_dir=frames_dir,
            output_dir=output_dir,
            binary_format=True,
        )
