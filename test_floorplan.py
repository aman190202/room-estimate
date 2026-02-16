"""
Test script for the floor plan DSL and mesh generation.
Uses pure numpy (no trimesh dependency) for mesh construction + OBJ export.
"""

import numpy as np
import json
import cv2
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


# ── Inline minimal mesh class (no trimesh needed) ──────────────────────────

class SimpleMesh:
    """Minimal mesh representation: vertices (Nx3) + faces (Mx3)."""
    def __init__(self, vertices: np.ndarray = None, faces: np.ndarray = None):
        self.vertices = vertices if vertices is not None else np.zeros((0, 3))
        self.faces = faces if faces is not None else np.zeros((0, 3), dtype=np.int64)
    
    @staticmethod
    def concatenate(meshes: list["SimpleMesh"]) -> "SimpleMesh":
        if not meshes:
            return SimpleMesh()
        all_v, all_f = [], []
        offset = 0
        for m in meshes:
            if len(m.vertices) == 0:
                continue
            all_v.append(m.vertices)
            all_f.append(m.faces + offset)
            offset += len(m.vertices)
        if not all_v:
            return SimpleMesh()
        return SimpleMesh(np.vstack(all_v), np.vstack(all_f))
    
    def export_obj(self, path: str):
        with open(path, 'w') as f:
            for v in self.vertices:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for face in self.faces:
                f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")
        print(f"Exported {len(self.vertices)} verts, {len(self.faces)} faces → {path}")


# ── DSL core (simplified from floorplan_dsl.py) ────────────────────────────

class DoorType(Enum):
    STANDARD = "standard"
    ARCHWAY = "archway"
    OPENING = "opening"


@dataclass
class Door:
    wall_idx: int
    t_position: float
    width: float
    height: float = 2.1
    connects_to: str = ""
    door_type: DoorType = DoorType.STANDARD
    sill_height: float = 0.0


@dataclass
class Window:
    wall_idx: int
    t_position: float
    width: float
    height: float = 1.2
    sill_height: float = 0.9


@dataclass
class Room:
    name: str
    vertices_2d: list[tuple[float, float]]
    height: float = 2.7
    floor_elevation: float = 0.0
    doors: list[Door] = field(default_factory=list)
    windows: list[Window] = field(default_factory=list)
    wall_thickness: float = 0.15
    room_type: str = "unknown"
    
    @property
    def n_walls(self): return len(self.vertices_2d)
    
    @property
    def vertices_np(self): return np.array(self.vertices_2d, dtype=np.float64)
    
    def wall_segment(self, idx):
        v = self.vertices_np
        return v[idx], v[(idx + 1) % len(v)]
    
    def wall_length(self, idx):
        a, b = self.wall_segment(idx)
        return float(np.linalg.norm(b - a))
    
    def area(self):
        v = self.vertices_np
        n = len(v)
        a = 0.0
        for i in range(n):
            j = (i + 1) % n
            a += v[i, 0] * v[j, 1] - v[j, 0] * v[i, 1]
        return a / 2.0


@dataclass
class FloorPlan:
    rooms: list[Room] = field(default_factory=list)
    name: str = "unnamed"
    default_ceiling_height: float = 2.7
    
    def add_room(self, room: Room): self.rooms.append(room)
    
    def get_room(self, name: str):
        for r in self.rooms:
            if r.name == name: return r
        return None
    
    def validate_topology(self) -> list[str]:
        warnings = []
        for room in self.rooms:
            for door in room.doors:
                if door.connects_to:
                    target = self.get_room(door.connects_to)
                    if target is None:
                        warnings.append(f"Room '{room.name}' → '{door.connects_to}' (missing)")
                    elif not any(d.connects_to == room.name for d in target.doors):
                        warnings.append(f"Room '{room.name}' → '{door.connects_to}' (no reciprocal)")
        return warnings
    
    def to_json(self) -> str:
        data = {
            "name": self.name,
            "default_ceiling_height": self.default_ceiling_height,
            "rooms": [{
                "name": r.name, "room_type": r.room_type,
                "vertices": r.vertices_2d, "height": r.height,
                "wall_thickness": r.wall_thickness,
                "doors": [{"wall_idx": d.wall_idx, "t_position": d.t_position,
                          "width": d.width, "height": d.height,
                          "connects_to": d.connects_to,
                          "door_type": d.door_type.value} for d in r.doors],
                "windows": [{"wall_idx": w.wall_idx, "t_position": w.t_position,
                            "width": w.width, "height": w.height,
                            "sill_height": w.sill_height} for w in r.windows],
            } for r in self.rooms]
        }
        return json.dumps(data, indent=2)
    
    @classmethod
    def from_json(cls, json_str: str) -> "FloorPlan":
        data = json.loads(json_str)
        fp = cls(name=data.get("name", "unnamed"))
        fp.default_ceiling_height = data.get("default_ceiling_height", 2.7)
        for rd in data["rooms"]:
            doors = [Door(wall_idx=d["wall_idx"], t_position=d["t_position"],
                         width=d["width"], height=d.get("height", 2.1),
                         connects_to=d.get("connects_to", ""),
                         door_type=DoorType(d.get("door_type", "standard")))
                    for d in rd.get("doors", [])]
            windows = [Window(wall_idx=w["wall_idx"], t_position=w["t_position"],
                             width=w["width"], height=w.get("height", 1.2),
                             sill_height=w.get("sill_height", 0.9))
                      for w in rd.get("windows", [])]
            fp.add_room(Room(
                name=rd["name"], room_type=rd.get("room_type", "unknown"),
                vertices_2d=[tuple(v) for v in rd["vertices"]],
                height=rd.get("height", fp.default_ceiling_height),
                wall_thickness=rd.get("wall_thickness", 0.12),
                doors=doors, windows=windows,
            ))
        return fp


# ── Mesh Compiler ───────────────────────────────────────────────────────────

def fan_triangulate(n: int) -> np.ndarray:
    """Fan triangulation for convex polygon with n vertices."""
    if n < 3: return np.zeros((0, 3), dtype=np.int64)
    return np.array([[0, i, i+1] for i in range(1, n-1)], dtype=np.int64)


def compile_room(room: Room) -> SimpleMesh:
    """Compile a single room to mesh: floor + ceiling + walls with openings."""
    parts = []
    v2d = room.vertices_np
    n = len(v2d)
    y_base = room.floor_elevation
    y_top = y_base + room.height
    
    # Floor
    floor_v = np.zeros((n, 3))
    floor_v[:, 0] = v2d[:, 0]
    floor_v[:, 1] = y_base
    floor_v[:, 2] = v2d[:, 1]
    parts.append(SimpleMesh(floor_v, fan_triangulate(n)))
    
    # Ceiling (flipped winding)
    ceil_v = floor_v.copy()
    ceil_v[:, 1] = y_top
    ceil_f = fan_triangulate(n)[:, ::-1]
    parts.append(SimpleMesh(ceil_v, ceil_f))
    
    # Walls
    for wi in range(n):
        wall_mesh = compile_wall(room, wi)
        parts.append(wall_mesh)
    
    return SimpleMesh.concatenate(parts)


def compile_wall(room: Room, wall_idx: int) -> SimpleMesh:
    """Build a wall face with door/window cutouts using grid subdivision."""
    a_2d, b_2d = room.wall_segment(wall_idx)
    wall_len = room.wall_length(wall_idx)
    if wall_len < 1e-6:
        return SimpleMesh()
    
    wall_h = room.height
    y_base = room.floor_elevation
    
    # Collect openings on this wall
    openings = []
    for d in room.doors:
        if d.wall_idx == wall_idx:
            c = d.t_position * wall_len
            hw = d.width / 2
            openings.append((max(0, c-hw), min(wall_len, c+hw), d.sill_height, min(wall_h, d.sill_height+d.height)))
    for w in room.windows:
        if w.wall_idx == wall_idx:
            c = w.t_position * wall_len
            hw = w.width / 2
            openings.append((max(0, c-hw), min(wall_len, c+hw), w.sill_height, min(wall_h, w.sill_height+w.height)))
    
    # Grid subdivision
    x_breaks = sorted(set([0.0, wall_len] + [o[0] for o in openings] + [o[1] for o in openings]))
    y_breaks = sorted(set([0.0, wall_h] + [o[2] for o in openings] + [o[3] for o in openings]))
    
    # Build vertex grid
    verts_local = []
    vidx = {}
    for iy, y in enumerate(y_breaks):
        for ix, x in enumerate(x_breaks):
            vidx[(ix, iy)] = len(verts_local)
            verts_local.append((x, y))
    
    # Build faces (skip open cells)
    faces = []
    for iy in range(len(y_breaks) - 1):
        for ix in range(len(x_breaks) - 1):
            cx = (x_breaks[ix] + x_breaks[ix+1]) / 2
            cy = (y_breaks[iy] + y_breaks[iy+1]) / 2
            
            is_open = any(o[0] <= cx <= o[1] and o[2] <= cy <= o[3] for o in openings)
            if not is_open:
                bl, br = vidx[(ix, iy)], vidx[(ix+1, iy)]
                tr, tl = vidx[(ix+1, iy+1)], vidx[(ix, iy+1)]
                faces.append([bl, br, tr])
                faces.append([bl, tr, tl])
    
    if not faces:
        return SimpleMesh()
    
    # Transform to world coords
    edge_dir = (b_2d - a_2d) / wall_len
    verts_3d = np.zeros((len(verts_local), 3))
    for i, (u, v) in enumerate(verts_local):
        p = a_2d + edge_dir * u
        verts_3d[i] = [p[0], y_base + v, p[1]]
    
    return SimpleMesh(verts_3d, np.array(faces, dtype=np.int64))


def compile_floorplan(fp: FloorPlan) -> SimpleMesh:
    return SimpleMesh.concatenate([compile_room(r) for r in fp.rooms])


# ── Top-down rendering ──────────────────────────────────────────────────────

def render_floorplan_topdown(fp: FloorPlan, output_path: str, px_per_meter: float = 80):
    """Render a floor plan as an annotated top-down PNG."""
    all_v = []
    for r in fp.rooms:
        all_v.extend(r.vertices_2d)
    verts = np.array(all_v)
    
    margin = 1.0
    x_min, z_min = verts.min(axis=0) - margin
    x_max, z_max = verts.max(axis=0) + margin
    
    w = int((x_max - x_min) * px_per_meter)
    h = int((z_max - z_min) * px_per_meter)
    img = np.ones((h, w, 3), dtype=np.uint8) * 245
    
    def to_px(x, z):
        return (int((x - x_min) * px_per_meter), int((z - z_min) * px_per_meter))
    
    room_colors = [
        (210, 225, 245), (210, 245, 210), (245, 225, 210),
        (240, 210, 245), (245, 245, 210), (210, 245, 245),
        (230, 230, 230), (245, 210, 220),
    ]
    
    # Fill rooms
    for i, room in enumerate(fp.rooms):
        pts = np.array([to_px(v[0], v[1]) for v in room.vertices_2d], dtype=np.int32)
        cv2.fillPoly(img, [pts], room_colors[i % len(room_colors)])
    
    # Draw walls (thick black lines)
    for room in fp.rooms:
        for j in range(room.n_walls):
            a = to_px(*room.vertices_2d[j])
            b = to_px(*room.vertices_2d[(j+1) % room.n_walls])
            cv2.line(img, a, b, (40, 40, 40), 3)
    
    # Draw doors (red gaps)
    for room in fp.rooms:
        for door in room.doors:
            a2, b2 = room.wall_segment(door.wall_idx)
            wdir = b2 - a2
            wlen = np.linalg.norm(wdir)
            if wlen < 1e-6: continue
            wdir /= wlen
            center = a2 + wdir * door.t_position * wlen
            half = wdir * door.width / 2
            
            # Draw white gap over wall
            d1 = to_px(*(center - half))
            d2 = to_px(*(center + half))
            cv2.line(img, d1, d2, (245, 245, 245), 5)
            # Door arc indicator
            cv2.line(img, d1, d2, (50, 50, 200), 2)
    
    # Draw windows (blue marks)
    for room in fp.rooms:
        for win in room.windows:
            a2, b2 = room.wall_segment(win.wall_idx)
            wdir = b2 - a2
            wlen = np.linalg.norm(wdir)
            if wlen < 1e-6: continue
            wdir /= wlen
            center = a2 + wdir * win.t_position * wlen
            half = wdir * win.width / 2
            w1 = to_px(*(center - half))
            w2 = to_px(*(center + half))
            cv2.line(img, w1, w2, (200, 150, 50), 3)
    
    # Room labels
    for room in fp.rooms:
        centroid = np.array(room.vertices_2d).mean(axis=0)
        cx, cy = to_px(centroid[0], centroid[1])
        label = room.name.replace("_", " ").title()
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.putText(img, label, (cx - tw//2, cy + th//2),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (60, 60, 60), 1, cv2.LINE_AA)
        
        # Room dimensions
        v = np.array(room.vertices_2d)
        dx = v[:, 0].max() - v[:, 0].min()
        dz = v[:, 1].max() - v[:, 1].min()
        dim_str = f"{dx:.1f}x{dz:.1f}m"
        (tw2, th2), _ = cv2.getTextSize(dim_str, cv2.FONT_HERSHEY_SIMPLEX, 0.3, 1)
        cv2.putText(img, dim_str, (cx - tw2//2, cy + th//2 + 18),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (120, 120, 120), 1, cv2.LINE_AA)
    
    # Scale bar
    bar_px = int(1.0 * px_per_meter)
    cv2.line(img, (20, h-25), (20 + bar_px, h-25), (0, 0, 0), 2)
    cv2.putText(img, "1m", (20, h-30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    
    # Legend
    cv2.putText(img, "Walls", (w-100, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (40, 40, 40), 1)
    cv2.line(img, (w-110, 17), (w-103, 17), (40, 40, 40), 3)
    cv2.putText(img, "Doors", (w-100, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (50, 50, 200), 1)
    cv2.line(img, (w-110, 37), (w-103, 37), (50, 50, 200), 2)
    cv2.putText(img, "Windows", (w-100, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 150, 50), 1)
    cv2.line(img, (w-110, 57), (w-103, 57), (200, 150, 50), 3)
    
    cv2.imwrite(output_path, img)
    print(f"Rendered floor plan → {output_path}")
    return img


# ── Build example & test ────────────────────────────────────────────────────

def build_example_apartment() -> FloorPlan:
    """
    2-bedroom apartment (~55m²):
    
      ┌──────────────┬──────────┐
      │              │          │
      │  Living Room │ Bedroom1 │
      │   5×4m       │  3×4m    │
      │         [D]  │  [D]     │
      ├──[D]──┬──────┴──────────┤
      │       │   Hallway 5×1.2 │
      │Kitchen├──[D]──┬──[D]────┤
      │ 2×3m  │      │         │
      │       │ Bath │ Bedroom2│
      │       │1.5×2 │ 3.5×2   │
      └───────┴──────┴─────────┘
    """
    fp = FloorPlan(name="example_2bed_55sqm")
    
    # Living room
    fp.add_room(Room(
        name="living_room", room_type="living_room",
        vertices_2d=[(0, 0), (5, 0), (5, 4), (0, 4)],
        height=2.7,
        doors=[
            Door(wall_idx=1, t_position=0.88, width=0.9, connects_to="hallway"),  # east wall, near top
        ],
        windows=[
            Window(wall_idx=2, t_position=0.5, width=2.0),  # north wall
        ],
    ))
    
    # Bedroom 1
    fp.add_room(Room(
        name="bedroom_1", room_type="bedroom",
        vertices_2d=[(5, 0), (8, 0), (8, 4), (5, 4)],
        height=2.7,
        doors=[
            Door(wall_idx=2, t_position=0.88, width=0.9, connects_to="hallway"),  # north wall
        ],
        windows=[
            Window(wall_idx=1, t_position=0.5, width=1.5),  # east wall
        ],
    ))
    
    # Hallway (runs east-west above living/bedroom1)
    fp.add_room(Room(
        name="hallway", room_type="hallway",
        vertices_2d=[(0, 4), (8, 4), (8, 5.2), (0, 5.2)],
        height=2.7,
        doors=[
            Door(wall_idx=0, t_position=0.31, width=0.9, connects_to="living_room"),   # south
            Door(wall_idx=0, t_position=0.81, width=0.9, connects_to="bedroom_1"),      # south
            Door(wall_idx=2, t_position=0.15, width=0.8, connects_to="kitchen"),         # north
            Door(wall_idx=2, t_position=0.45, width=0.7, connects_to="bathroom"),        # north
            Door(wall_idx=2, t_position=0.75, width=0.9, connects_to="bedroom_2"),       # north
        ],
    ))
    
    # Kitchen
    fp.add_room(Room(
        name="kitchen", room_type="kitchen",
        vertices_2d=[(0, 5.2), (2, 5.2), (2, 8.2), (0, 8.2)],
        height=2.7,
        doors=[
            Door(wall_idx=0, t_position=0.5, width=0.8, connects_to="hallway"),
        ],
        windows=[
            Window(wall_idx=3, t_position=0.5, width=1.0),
        ],
    ))
    
    # Bathroom
    fp.add_room(Room(
        name="bathroom", room_type="bathroom",
        vertices_2d=[(2, 5.2), (3.8, 5.2), (3.8, 7.2), (2, 7.2)],
        height=2.7,
        doors=[
            Door(wall_idx=0, t_position=0.5, width=0.7, connects_to="hallway"),
        ],
    ))
    
    # Bedroom 2
    fp.add_room(Room(
        name="bedroom_2", room_type="bedroom",
        vertices_2d=[(3.8, 5.2), (8, 5.2), (8, 7.2), (3.8, 7.2)],
        height=2.7,
        doors=[
            Door(wall_idx=0, t_position=0.2, width=0.9, connects_to="hallway"),
        ],
        windows=[
            Window(wall_idx=1, t_position=0.5, width=1.2),
        ],
    ))
    
    return fp


# ── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    out = Path("output")
    out.mkdir(exist_ok=True)
    
    print("=" * 60)
    print("Floor Plan DSL — Test")
    print("=" * 60)
    
    # Build example
    fp = build_example_apartment()
    
    # Validate
    warnings = fp.validate_topology()
    print(f"\nRooms: {len(fp.rooms)}")
    for r in fp.rooms:
        v = np.array(r.vertices_2d)
        dx = v[:, 0].max() - v[:, 0].min()
        dz = v[:, 1].max() - v[:, 1].min()
        print(f"  {r.name:15s}  {r.room_type:12s}  {dx:.1f}×{dz:.1f}m  "
              f"area={abs(r.area()):.1f}m²  doors={len(r.doors)}  windows={len(r.windows)}")
    
    if warnings:
        print(f"\n⚠ Topology warnings ({len(warnings)}):")
        for w in warnings:
            print(f"  - {w}")
    else:
        print("\n✓ Topology valid (all doors have reciprocal connections)")
    
    # Compile to mesh
    print("\nCompiling to mesh...")
    mesh = compile_floorplan(fp)
    mesh.export_obj(str(out / "apartment.obj"))
    
    # Export per-room
    (out / "rooms").mkdir(exist_ok=True)
    for room in fp.rooms:
        rmesh = compile_room(room)
        rmesh.export_obj(str(out / "rooms" / f"{room.name}.obj"))
    
    # Export JSON (this is what the VLM outputs)
    json_path = str(out / "floorplan.json")
    with open(json_path, 'w') as f:
        f.write(fp.to_json())
    print(f"\nFloor plan JSON → {json_path}")
    
    # Round-trip test
    with open(json_path) as f:
        fp2 = FloorPlan.from_json(f.read())
    mesh2 = compile_floorplan(fp2)
    assert len(mesh2.vertices) == len(mesh.vertices), "Round-trip mismatch!"
    print("✓ JSON round-trip verified")
    
    # Render top-down
    img_path = str(out / "floorplan_topdown.png")
    render_floorplan_topdown(fp, img_path)
    
    print(f"\n{'=' * 60}")
    print(f"All outputs in: {out}/")
    print(f"{'=' * 60}")
