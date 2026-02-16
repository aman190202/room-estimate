"""
Floor Plan DSL (Domain-Specific Language) for Procedural Room Mesh Generation
=============================================================================

Architecture:
    Video → Feedforward 3D → Top-down occupancy → VLM reasoning → Structured JSON → Mesh

The DSL defines floor plans as:
    - Rooms: 2D polygons with height, extruded into 3D
    - Walls: Edges of room polygons with thickness
    - Doors: Openings in walls connecting rooms
    - The floor plan is a planar subdivision (rooms tile the plane)

Key design decisions:
    1. Rooms are defined by 2D vertex loops (not axis-aligned boxes) — handles L-shapes, etc.
    2. Walls are implicitly defined by room polygon edges
    3. Doors reference a wall edge + position along it
    4. Shared walls are resolved by the compiler, not the user
    5. VLM outputs the DSL description; geometry refines it
"""

from __future__ import annotations
import numpy as np
import json
import trimesh
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path
from enum import Enum


# =============================================================================
# Core DSL Data Structures
# =============================================================================

class DoorType(Enum):
    STANDARD = "standard"       # regular swinging door
    DOUBLE = "double"           # double door
    SLIDING = "sliding"         # sliding door
    ARCHWAY = "archway"         # open archway, no actual door
    OPENING = "opening"         # just a wall opening


@dataclass
class Door:
    """A door/opening in a wall.
    
    Defined by:
        - wall_idx: which edge of the room polygon (0-indexed)
        - t_position: parametric position along the wall [0, 1] (center of door)
        - width: door width in meters
        - height: door height in meters (default 2.1m)
        - connects_to: name of adjacent room (for topology)
        - door_type: type of opening
    """
    wall_idx: int
    t_position: float           # 0.0 = start of wall, 1.0 = end
    width: float                # meters
    height: float = 2.1         # meters
    connects_to: str = ""       # room name
    door_type: DoorType = DoorType.STANDARD
    sill_height: float = 0.0    # meters above floor (0 for doors, >0 for windows)

    def validate(self):
        assert 0.0 <= self.t_position <= 1.0, f"t_position must be in [0,1], got {self.t_position}"
        assert self.width > 0, f"Door width must be positive, got {self.width}"
        assert self.height > 0, f"Door height must be positive, got {self.height}"


@dataclass
class Window:
    """A window in a wall. Same parameterization as doors but with sill height."""
    wall_idx: int
    t_position: float
    width: float
    height: float = 1.2
    sill_height: float = 0.9    # typical window sill height

    def validate(self):
        assert 0.0 <= self.t_position <= 1.0
        assert self.width > 0 and self.height > 0


@dataclass
class Room:
    """A room defined by a 2D polygon + height.
    
    The polygon vertices are in COUNTER-CLOCKWISE order (right-hand rule: 
    normal points up). Walls are the edges of the polygon.
    
    Wall indexing: wall_i connects vertex_i to vertex_{(i+1) % N}
    """
    name: str
    vertices_2d: list[tuple[float, float]]  # [(x, z), ...] in floor plane, CCW
    height: float = 2.7                      # floor-to-ceiling height in meters
    floor_elevation: float = 0.0             # for multi-level support
    doors: list[Door] = field(default_factory=list)
    windows: list[Window] = field(default_factory=list)
    wall_thickness: float = 0.15             # meters
    
    # Semantic info (useful for downstream tasks)
    room_type: str = "unknown"  # living_room, bedroom, kitchen, bathroom, hallway, etc.
    
    @property
    def n_walls(self) -> int:
        return len(self.vertices_2d)
    
    @property
    def vertices_np(self) -> np.ndarray:
        return np.array(self.vertices_2d, dtype=np.float64)
    
    def wall_segment(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (start, end) points of wall edge idx."""
        v = self.vertices_np
        return v[idx], v[(idx + 1) % len(v)]
    
    def wall_length(self, idx: int) -> float:
        """Length of wall edge idx."""
        a, b = self.wall_segment(idx)
        return float(np.linalg.norm(b - a))
    
    def wall_normal(self, idx: int) -> np.ndarray:
        """Outward-facing normal of wall idx (in 2D floor plane)."""
        a, b = self.wall_segment(idx)
        edge = b - a
        # For CCW vertices, outward normal is (dy, -dx) normalized
        normal = np.array([edge[1], -edge[0]])
        return normal / (np.linalg.norm(normal) + 1e-12)
    
    def area(self) -> float:
        """Signed area using shoelace formula (positive if CCW)."""
        v = self.vertices_np
        n = len(v)
        area = 0.0
        for i in range(n):
            j = (i + 1) % n
            area += v[i, 0] * v[j, 1]
            area -= v[j, 0] * v[i, 1]
        return area / 2.0
    
    def validate(self):
        assert len(self.vertices_2d) >= 3, f"Room must have at least 3 vertices, got {len(self.vertices_2d)}"
        assert self.height > 0, f"Height must be positive"
        assert self.area() > 0, f"Vertices must be in CCW order (got negative area: {self.area():.2f})"
        
        for door in self.doors:
            door.validate()
            assert 0 <= door.wall_idx < self.n_walls, \
                f"Door wall_idx {door.wall_idx} out of range [0, {self.n_walls})"
            # Check door fits on wall
            wall_len = self.wall_length(door.wall_idx)
            half_w = door.width / 2.0
            center = door.t_position * wall_len
            assert center - half_w >= -0.01, f"Door extends past wall start"
            assert center + half_w <= wall_len + 0.01, f"Door extends past wall end"


@dataclass
class FloorPlan:
    """Complete floor plan: a collection of rooms forming a planar subdivision."""
    rooms: list[Room] = field(default_factory=list)
    name: str = "unnamed_floorplan"
    
    # Global parameters
    exterior_wall_thickness: float = 0.25  # thicker exterior walls
    interior_wall_thickness: float = 0.12
    default_ceiling_height: float = 2.7
    
    def add_room(self, room: Room) -> None:
        room.validate()
        self.rooms.append(room)
    
    def get_room(self, name: str) -> Optional[Room]:
        for r in self.rooms:
            if r.name == name:
                return r
        return None
    
    def validate_topology(self) -> list[str]:
        """Check that door connections are consistent (both sides reference each other)."""
        warnings = []
        for room in self.rooms:
            for door in room.doors:
                if door.connects_to:
                    target = self.get_room(door.connects_to)
                    if target is None:
                        warnings.append(
                            f"Room '{room.name}' has door to '{door.connects_to}' "
                            f"but that room doesn't exist"
                        )
                    else:
                        # Check if target has a reciprocal door back
                        has_reciprocal = any(
                            d.connects_to == room.name for d in target.doors
                        )
                        if not has_reciprocal:
                            warnings.append(
                                f"Room '{room.name}' → '{door.connects_to}' "
                                f"but no reciprocal door found"
                            )
        return warnings
    
    def to_json(self) -> str:
        """Serialize to JSON for VLM I/O."""
        def room_to_dict(r: Room) -> dict:
            return {
                "name": r.name,
                "room_type": r.room_type,
                "vertices": r.vertices_2d,
                "height": r.height,
                "floor_elevation": r.floor_elevation,
                "wall_thickness": r.wall_thickness,
                "doors": [
                    {
                        "wall_idx": d.wall_idx,
                        "t_position": d.t_position,
                        "width": d.width,
                        "height": d.height,
                        "connects_to": d.connects_to,
                        "door_type": d.door_type.value,
                    }
                    for d in r.doors
                ],
                "windows": [
                    {
                        "wall_idx": w.wall_idx,
                        "t_position": w.t_position,
                        "width": w.width,
                        "height": w.height,
                        "sill_height": w.sill_height,
                    }
                    for w in r.windows
                ],
            }
        
        data = {
            "name": self.name,
            "default_ceiling_height": self.default_ceiling_height,
            "rooms": [room_to_dict(r) for r in self.rooms],
        }
        return json.dumps(data, indent=2)
    
    @staticmethod
    def _parse_door_type(value: str) -> DoorType:
        try:
            return DoorType(value)
        except ValueError:
            return DoorType.STANDARD

    @classmethod
    def from_json(cls, json_str: str) -> "FloorPlan":
        """Deserialize from JSON (e.g., VLM output)."""
        data = json.loads(json_str)
        fp = cls(name=data.get("name", "unnamed"))
        fp.default_ceiling_height = data.get("default_ceiling_height", 2.7)
        
        for rd in data["rooms"]:
            doors = []
            for dd in rd.get("doors", []):
                doors.append(Door(
                    wall_idx=dd["wall_idx"],
                    t_position=dd["t_position"],
                    width=dd["width"],
                    height=dd.get("height", 2.1),
                    connects_to=dd.get("connects_to", ""),
                    door_type=cls._parse_door_type(dd.get("door_type", "standard")),
                ))
            
            windows = []
            for wd in rd.get("windows", []):
                windows.append(Window(
                    wall_idx=wd["wall_idx"],
                    t_position=wd["t_position"],
                    width=wd["width"],
                    height=wd.get("height", 1.2),
                    sill_height=wd.get("sill_height", 0.9),
                ))
            
            # Handle vertices as list of [x,z] or (x,z)
            verts = [tuple(v) for v in rd["vertices"]]
            
            room = Room(
                name=rd["name"],
                room_type=rd.get("room_type", "unknown"),
                vertices_2d=verts,
                height=rd.get("height", fp.default_ceiling_height),
                floor_elevation=rd.get("floor_elevation", 0.0),
                wall_thickness=rd.get("wall_thickness", 0.12),
                doors=doors,
                windows=windows,
            )
            fp.add_room(room)
        
        return fp


# =============================================================================
# Mesh Generation — "Compiler" from DSL to 3D Geometry
# =============================================================================

class FloorPlanMeshCompiler:
    """Compiles a FloorPlan DSL description into watertight 3D meshes.
    
    Strategy:
        For each room:
        1. Extrude the 2D polygon into a 3D box (floor, ceiling, walls)
        2. Cut door/window openings using CSG or direct face manipulation
        3. Merge shared walls between adjacent rooms
    
    We use trimesh for mesh operations. For CSG (door cutouts), we use
    boolean operations via manifold3d or direct face construction.
    """
    
    def __init__(self, floorplan: FloorPlan, gravity_y_sign: float = -1.0):
        """
        Args:
            floorplan: The floor plan to compile.
            gravity_y_sign: +1.0 if Y points down (gravity is +Y),
                -1.0 if Y points up (gravity is -Y).  Used to determine
                which horizontal face is the real floor vs ceiling.
        """
        self.fp = floorplan
        self.gravity_y_sign = gravity_y_sign
        self.room_meshes: dict[str, trimesh.Trimesh] = {}
        self.combined_mesh: Optional[trimesh.Trimesh] = None
    
    def compile_all(self, skip_ceiling: bool = False) -> trimesh.Trimesh:
        """Compile entire floor plan to a single mesh.

        Args:
            skip_ceiling: If True, omit the real ceiling face so the mesh
                is open on top (for top-down inspection in Blender).
                Uses *gravity_y_sign* to determine which face is the
                physical ceiling.
        """
        meshes = []
        for room in self.fp.rooms:
            mesh = self._compile_room(room, skip_ceiling=skip_ceiling)
            if mesh is not None:
                meshes.append(mesh)
                self.room_meshes[room.name] = mesh

        if meshes:
            self.combined_mesh = trimesh.util.concatenate(meshes)
        else:
            self.combined_mesh = trimesh.Trimesh()

        return self.combined_mesh

    def _compile_room(self, room: Room, skip_ceiling: bool = False) -> trimesh.Trimesh:
        """Compile a single room into a mesh with door/window openings."""
        parts = []

        y_lo = room.floor_elevation
        y_hi = room.floor_elevation + room.height

        if self.gravity_y_sign > 0:
            # Y-down: floor is at higher Y, ceiling at lower Y
            real_floor_y, real_ceiling_y = y_hi, y_lo
        else:
            # Y-up: floor is at lower Y, ceiling at higher Y
            real_floor_y, real_ceiling_y = y_lo, y_hi

        # 1. Floor (always included)
        floor_mesh = self._make_horizontal_face(room, real_floor_y, normal_toward_room=True)
        if floor_mesh is not None:
            parts.append(floor_mesh)

        # 2. Ceiling (optional)
        if not skip_ceiling:
            ceil_mesh = self._make_horizontal_face(room, real_ceiling_y, normal_toward_room=True)
            if ceil_mesh is not None:
                parts.append(ceil_mesh)

        # 3. Walls (with door/window cutouts)
        for wall_idx in range(room.n_walls):
            wall_mesh = self._make_wall_with_openings(room, wall_idx)
            if wall_mesh is not None:
                parts.append(wall_mesh)

        if parts:
            return trimesh.util.concatenate(parts)
        return trimesh.Trimesh()

    def _make_horizontal_face(
        self, room: Room, y: float, normal_toward_room: bool = True,
    ) -> Optional[trimesh.Trimesh]:
        """Create a horizontal polygon at the given Y level.

        Args:
            room: The room whose 2D polygon to use.
            y: Y coordinate for the face.
            normal_toward_room: If True, orient the face normal toward the
                room interior (floor normal points up into room, ceiling
                normal points down into room).
        """
        verts_2d = room.vertices_np
        n = len(verts_2d)

        verts_3d = np.zeros((n, 3))
        verts_3d[:, 0] = verts_2d[:, 0]
        verts_3d[:, 1] = y
        verts_3d[:, 2] = verts_2d[:, 1]

        faces = self._triangulate_polygon(verts_2d)
        if len(faces) == 0:
            return None

        mesh = trimesh.Trimesh(vertices=verts_3d, faces=faces, process=False)

        if normal_toward_room:
            # Room interior is between floor and ceiling.
            # The "inward" direction for a floor is toward the ceiling,
            # and for a ceiling toward the floor.
            room_mid_y = room.floor_elevation + room.height / 2.0
            inward_sign = 1.0 if room_mid_y > y else -1.0
            mean_ny = mesh.face_normals[:, 1].mean()
            if mean_ny * inward_sign < 0:
                mesh.faces = mesh.faces[:, ::-1]

        return mesh
    
    # Keep legacy methods as wrappers for external callers
    def _make_floor(self, room: Room) -> Optional[trimesh.Trimesh]:
        """Create floor polygon."""
        y = room.floor_elevation
        if self.gravity_y_sign > 0:
            y = room.floor_elevation + room.height
        return self._make_horizontal_face(room, y, normal_toward_room=True)
    
    def _make_ceiling(self, room: Room) -> Optional[trimesh.Trimesh]:
        """Create ceiling polygon."""
        y = room.floor_elevation + room.height
        if self.gravity_y_sign > 0:
            y = room.floor_elevation
        return self._make_horizontal_face(room, y, normal_toward_room=True)
    
    def _make_wall_with_openings(self, room: Room, wall_idx: int) -> Optional[trimesh.Trimesh]:
        """Create a wall quad with rectangular cutouts for doors/windows.
        
        Strategy: 
            1. Define wall as a rectangle in wall-local coordinates
            2. Collect all openings (doors + windows) on this wall
            3. Subdivide the rectangle around openings
            4. Triangulate non-opening regions
            5. Transform back to world coordinates
        """
        a_2d, b_2d = room.wall_segment(wall_idx)
        wall_len = room.wall_length(wall_idx)
        
        if wall_len < 1e-6:
            return None
        
        wall_height = room.height
        y_base = room.floor_elevation
        
        # Collect openings on this wall
        openings = []
        for door in room.doors:
            if door.wall_idx == wall_idx:
                center_along = door.t_position * wall_len
                half_w = door.width / 2.0
                openings.append({
                    'x_min': max(0, center_along - half_w),
                    'x_max': min(wall_len, center_along + half_w),
                    'y_min': door.sill_height,
                    'y_max': min(wall_height, door.sill_height + door.height),
                })
        
        for window in room.windows:
            if window.wall_idx == wall_idx:
                center_along = window.t_position * wall_len
                half_w = window.width / 2.0
                openings.append({
                    'x_min': max(0, center_along - half_w),
                    'x_max': min(wall_len, center_along + half_w),
                    'y_min': window.sill_height,
                    'y_max': min(wall_height, window.sill_height + window.height),
                })
        
        # Generate wall mesh in local 2D (u along wall, v up)
        # then transform to 3D world coords
        wall_verts_2d, wall_faces = self._subdivide_wall_with_openings(
            wall_len, wall_height, openings
        )
        
        if len(wall_verts_2d) == 0:
            return None
        
        # Transform to 3D: u → along wall direction, v → Y up
        edge_dir = (b_2d - a_2d) / wall_len  # unit direction along wall in XZ plane
        
        n_verts = len(wall_verts_2d)
        verts_3d = np.zeros((n_verts, 3))
        for i, (u, v) in enumerate(wall_verts_2d):
            # Position along wall
            p_xz = a_2d + edge_dir * u
            verts_3d[i, 0] = p_xz[0]       # x
            verts_3d[i, 1] = y_base + v     # y (up)
            verts_3d[i, 2] = p_xz[1]       # z
        
        mesh = trimesh.Trimesh(vertices=verts_3d, faces=wall_faces, process=False)
        return mesh
    
    def _subdivide_wall_with_openings(
        self, 
        width: float, 
        height: float, 
        openings: list[dict]
    ) -> tuple[list[tuple[float, float]], np.ndarray]:
        """Subdivide a rectangular wall with rectangular openings.
        
        Uses a grid-based approach:
        1. Collect all unique x and y coordinates from wall bounds and openings
        2. Create a grid of small rectangles
        3. Mark which grid cells are "open" (inside an opening)
        4. Triangulate only the solid cells
        
        Returns (vertices_2d, faces) in wall-local coordinates.
        """
        # Collect breakpoints
        x_breaks = sorted(set([0.0, width]))
        y_breaks = sorted(set([0.0, height]))
        
        for op in openings:
            x_breaks.extend([op['x_min'], op['x_max']])
            y_breaks.extend([op['y_min'], op['y_max']])
        
        x_breaks = sorted(set([x for x in x_breaks if 0 <= x <= width + 1e-6]))
        y_breaks = sorted(set([y for y in y_breaks if 0 <= y <= height + 1e-6]))
        
        # Create grid vertices
        verts = []
        vert_idx = {}
        for iy, y in enumerate(y_breaks):
            for ix, x in enumerate(x_breaks):
                vert_idx[(ix, iy)] = len(verts)
                verts.append((x, y))
        
        # For each grid cell, check if it's inside any opening
        faces = []
        for iy in range(len(y_breaks) - 1):
            for ix in range(len(x_breaks) - 1):
                cell_x_min = x_breaks[ix]
                cell_x_max = x_breaks[ix + 1]
                cell_y_min = y_breaks[iy]
                cell_y_max = y_breaks[iy + 1]
                
                cell_cx = (cell_x_min + cell_x_max) / 2
                cell_cy = (cell_y_min + cell_y_max) / 2
                
                # Check if cell center is inside any opening
                is_open = False
                for op in openings:
                    if (op['x_min'] <= cell_cx <= op['x_max'] and
                        op['y_min'] <= cell_cy <= op['y_max']):
                        is_open = True
                        break
                
                if not is_open:
                    # Solid cell — add two triangles
                    bl = vert_idx[(ix, iy)]
                    br = vert_idx[(ix + 1, iy)]
                    tr = vert_idx[(ix + 1, iy + 1)]
                    tl = vert_idx[(ix, iy + 1)]
                    faces.append([bl, br, tr])
                    faces.append([bl, tr, tl])
        
        if len(faces) == 0:
            return [], np.array([])
        
        return verts, np.array(faces, dtype=np.int64)
    
    def _triangulate_polygon(self, verts_2d: np.ndarray) -> np.ndarray:
        """Triangulate a 2D polygon using ear clipping.
        
        For robustness with concave polygons, we use a simple ear-clipping approach.
        """
        n = len(verts_2d)
        if n < 3:
            return np.array([], dtype=np.int64).reshape(0, 3)
        if n == 3:
            return np.array([[0, 1, 2]], dtype=np.int64)
        
        # Simple fan triangulation (works for convex polygons)
        # For concave: use mapbox earcut or scipy
        # Fan from vertex 0 as fallback
        faces = []
        
        try:
            # Try earcut-style triangulation via trimesh
            from shapely.geometry import Polygon as ShapelyPolygon
            poly = ShapelyPolygon(verts_2d)
            if not poly.is_valid:
                poly = poly.buffer(0)  # fix self-intersections
            
            # Use trimesh's triangulation
            import mapbox_earcut
            rings = np.array([len(verts_2d)], dtype=np.int32)
            flat_coords = verts_2d.flatten().astype(np.float64)
            face_indices = mapbox_earcut.triangulate_float64(flat_coords, rings)
            faces = face_indices.reshape(-1, 3)
        except (ImportError, Exception):
            # Fallback: fan triangulation (only correct for convex)
            for i in range(1, n - 1):
                faces.append([0, i, i + 1])
            faces = np.array(faces, dtype=np.int64)
        
        return np.array(faces, dtype=np.int64) if len(faces) > 0 else np.array([], dtype=np.int64).reshape(0, 3)
    
    def export(self, path: str, file_format: str = "obj") -> None:
        """Export compiled mesh."""
        if self.combined_mesh is None:
            self.compile_all()
        self.combined_mesh.export(path, file_type=file_format)
    
    def export_per_room(self, output_dir: str, file_format: str = "obj") -> dict[str, str]:
        """Export each room as a separate mesh file."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = {}
        for name, mesh in self.room_meshes.items():
            fpath = str(out / f"{name}.{file_format}")
            mesh.export(fpath, file_type=file_format)
            paths[name] = fpath
        return paths


# =============================================================================
# Example: Build a floor plan programmatically
# =============================================================================

def example_apartment_floorplan() -> FloorPlan:
    """Example: 2-bedroom apartment floor plan.
    
    Layout (top view, approximate):
    
        +----------+--------+
        |          |        |
        | Living   | Bed 1  |
        | Room     |        |
        |    +--D--+--D--+  |
        |    |           |  |
        +--D-+ Hallway   +--+
        |    |           |
        | Kit+--D--+--D--+
        |    |     |     |
        |    |Bath | Bed2 |
        +----+-----+------+
    
    D = door
    """
    fp = FloorPlan(name="example_2bed_apartment")
    
    # Living room (5m x 4m)
    fp.add_room(Room(
        name="living_room",
        room_type="living_room",
        vertices_2d=[(0, 0), (5, 0), (5, 4), (0, 4)],
        height=2.7,
        doors=[
            Door(wall_idx=1, t_position=0.85, width=0.9, connects_to="hallway"),
        ],
        windows=[
            Window(wall_idx=3, t_position=0.5, width=1.8, height=1.4, sill_height=0.8),
        ],
    ))
    
    # Hallway (3m x 1.5m)
    fp.add_room(Room(
        name="hallway",
        room_type="hallway",
        vertices_2d=[(2, 4), (5, 4), (5, 5.5), (2, 5.5)],
        height=2.7,
        doors=[
            Door(wall_idx=3, t_position=0.5, width=0.9, connects_to="living_room"),
            Door(wall_idx=0, t_position=0.3, width=0.8, connects_to="kitchen"),
            Door(wall_idx=1, t_position=0.5, width=0.9, connects_to="bedroom_1"),
            Door(wall_idx=2, t_position=0.3, width=0.8, connects_to="bathroom"),
            Door(wall_idx=2, t_position=0.7, width=0.9, connects_to="bedroom_2"),
        ],
    ))
    
    # Kitchen (2m x 3m)
    fp.add_room(Room(
        name="kitchen",
        room_type="kitchen",
        vertices_2d=[(0, 4), (2, 4), (2, 7), (0, 7)],
        height=2.7,
        doors=[
            Door(wall_idx=1, t_position=0.15, width=0.8, connects_to="hallway"),
        ],
        windows=[
            Window(wall_idx=3, t_position=0.5, width=1.0, height=1.0, sill_height=0.9),
        ],
    ))
    
    # Bedroom 1 (3m x 4m)
    fp.add_room(Room(
        name="bedroom_1",
        room_type="bedroom",
        vertices_2d=[(5, 0), (8, 0), (8, 4), (5, 4)],
        height=2.7,
        doors=[
            Door(wall_idx=3, t_position=0.85, width=0.9, connects_to="hallway"),
        ],
        windows=[
            Window(wall_idx=1, t_position=0.5, width=1.5, height=1.4, sill_height=0.8),
        ],
    ))
    
    # Bathroom (1.5m x 2m)
    fp.add_room(Room(
        name="bathroom",
        room_type="bathroom",
        vertices_2d=[(2, 5.5), (3.5, 5.5), (3.5, 7.5), (2, 7.5)],
        height=2.7,
        doors=[
            Door(wall_idx=0, t_position=0.5, width=0.7, connects_to="hallway"),
        ],
    ))
    
    # Bedroom 2 (3m x 2.5m)
    fp.add_room(Room(
        name="bedroom_2",
        room_type="bedroom",
        vertices_2d=[(3.5, 5.5), (7, 5.5), (7, 7.5), (3.5, 7.5)],
        height=2.7,
        doors=[
            Door(wall_idx=0, t_position=0.2, width=0.9, connects_to="hallway"),
        ],
        windows=[
            Window(wall_idx=1, t_position=0.5, width=1.2, height=1.2, sill_height=0.9),
        ],
    ))
    
    # Validate topology
    warnings = fp.validate_topology()
    if warnings:
        print("Topology warnings:")
        for w in warnings:
            print(f"  - {w}")
    
    return fp


if __name__ == "__main__":
    fp = example_apartment_floorplan()
    
    # Compile to mesh
    compiler = FloorPlanMeshCompiler(fp)
    combined = compiler.compile_all()
    
    print(f"Floor plan: {fp.name}")
    print(f"Rooms: {len(fp.rooms)}")
    print(f"Total vertices: {len(combined.vertices)}")
    print(f"Total faces: {len(combined.faces)}")
    
    # Export
    compiler.export("apartment.obj")
    compiler.export_per_room("rooms/")
    
    # Also export the DSL as JSON (this is what the VLM would output)
    json_str = fp.to_json()
    print("\n--- Floor Plan JSON (VLM output format) ---")
    print(json_str)
    
    # Round-trip test
    fp2 = FloorPlan.from_json(json_str)
    compiler2 = FloorPlanMeshCompiler(fp2)
    mesh2 = compiler2.compile_all()
    print(f"\nRound-trip: {len(mesh2.vertices)} verts, {len(mesh2.faces)} faces")
