from pathlib import Path
import argparse

import numpy as np
import open3d as o3d


PROJECT_ROOT = Path(__file__).resolve().parents[2]

AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a connected footprint wall shell from fitted wall plane point clouds."
    )

    parser.add_argument(
        "--work-dir",
        "--work_dir",
        dest="work_dir",
        type=Path,
        required=True,
        help="Workspace folder, e.g. workspace/ethans_house_diffmag",
    )

    parser.add_argument(
        "--plane-subdir",
        "--plane_subdir",
        dest="plane_subdir",
        type=str,
        default="plane_outputs",
        help="Plane folder inside work-dir. Default: plane_outputs",
    )

    parser.add_argument(
        "--output-subdir",
        "--output_subdir",
        dest="output_subdir",
        type=str,
        default="footprint_connected_shell_outputs",
        help="Output folder inside work-dir. Default: footprint_connected_shell_outputs",
    )

    parser.add_argument(
        "--pattern",
        type=str,
        default="wall_plane_*_points.ply",
        help="Pattern for fitted wall plane PLY files.",
    )

    parser.add_argument(
        "--vertical-axis",
        "--vertical_axis",
        dest="vertical_axis",
        choices=["x", "y", "z"],
        default="y",
        help="Vertical axis. Usually y for your current COLMAP/Open3D outputs.",
    )

    parser.add_argument(
        "--parallel-dot",
        "--parallel_dot",
        dest="parallel_dot",
        type=float,
        default=0.96,
        help="Abs dot product above this means two footprint lines are treated as parallel.",
    )

    parser.add_argument(
        "--extent-margin",
        "--extent_margin",
        dest="extent_margin",
        type=float,
        default=0.60,
        help="Allows line intersections outside observed sparse extents. Higher connects more aggressively.",
    )

    parser.add_argument(
        "--height-low",
        "--height_low",
        dest="height_low",
        type=float,
        default=2.0,
        help="Low percentile for height trimming.",
    )

    parser.add_argument(
        "--height-high",
        "--height_high",
        dest="height_high",
        type=float,
        default=98.0,
        help="High percentile for height trimming.",
    )

    parser.add_argument(
        "--local-height",
        "--local_height",
        dest="local_height",
        action="store_true",
        help="Use per-plane height extents instead of one global wall height.",
    )

    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    """
    Resolve relative paths against the project root so commands work from either:
      - repo root
      - src/reconstruction
    """
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_points(path: Path) -> np.ndarray:
    pcd = o3d.io.read_point_cloud(str(path))
    pts = np.asarray(pcd.points)

    if len(pts) == 0:
        raise RuntimeError(f"No points in {path}")

    return pts


def horizontal_indices(vertical_axis: str):
    v_idx = AXIS_INDEX[vertical_axis]
    return [i for i in range(3) if i != v_idx], v_idx


def fit_2d_line(horizontal_pts: np.ndarray):
    """
    Fit a 2D line to horizontal coordinates.

    Line equation:
        normal dot x + d = 0

    Also returns:
        p0 = point on line
        direction = unit direction along line
    """
    centroid = horizontal_pts.mean(axis=0)
    centered = horizontal_pts - centroid

    _, _, vh = np.linalg.svd(centered)

    direction = vh[0]
    direction = direction / np.linalg.norm(direction)

    normal = np.array([-direction[1], direction[0]])
    normal = normal / np.linalg.norm(normal)

    d = -np.dot(normal, centroid)

    p0 = -d * normal
    t_vals = (horizontal_pts - p0) @ direction

    return {
        "centroid": centroid,
        "direction": direction,
        "normal": normal,
        "d": d,
        "p0": p0,
        "t_min": np.percentile(t_vals, 2),
        "t_max": np.percentile(t_vals, 98),
        "t_raw_min": t_vals.min(),
        "t_raw_max": t_vals.max(),
    }


def intersect_2d_lines(line_a, line_b):
    """
    Intersect:
        n1 dot x + d1 = 0
        n2 dot x + d2 = 0
    """
    A = np.vstack([line_a["normal"], line_b["normal"]])
    b = -np.array([line_a["d"], line_b["d"]])

    det = np.linalg.det(A)

    if abs(det) < 1e-8:
        return None

    return np.linalg.solve(A, b)


def point_to_t(line, point_2d):
    return float((point_2d - line["p0"]) @ line["direction"])


def make_3d_point(horizontal_2d, height_value, h_indices, v_idx):
    p = np.zeros(3)
    p[h_indices[0]] = horizontal_2d[0]
    p[h_indices[1]] = horizontal_2d[1]
    p[v_idx] = height_value
    return p


def build_quad_from_line(line, t0, t1, h0, h1, h_indices, v_idx):
    """
    Build a vertical wall quad from horizontal line coordinates and vertical bounds.
    """
    horizontal_0 = line["p0"] + t0 * line["direction"]
    horizontal_1 = line["p0"] + t1 * line["direction"]

    p00 = make_3d_point(horizontal_0, h0, h_indices, v_idx)
    p10 = make_3d_point(horizontal_1, h0, h_indices, v_idx)
    p11 = make_3d_point(horizontal_1, h1, h_indices, v_idx)
    p01 = make_3d_point(horizontal_0, h1, h_indices, v_idx)

    return np.array([p00, p10, p11, p01])


def weld_vertices(vertices, triangles, precision=1e-6):
    """
    Merge duplicate/near-duplicate vertices by rounding.
    This gives shared edges real shared vertex indices.
    """
    key_to_new = {}
    new_vertices = []
    old_to_new = {}

    for i, v in enumerate(vertices):
        key = tuple(np.round(v / precision).astype(int))

        if key not in key_to_new:
            key_to_new[key] = len(new_vertices)
            new_vertices.append(v)

        old_to_new[i] = key_to_new[key]

    new_triangles = []

    for tri in triangles:
        new_triangles.append([old_to_new[int(i)] for i in tri])

    return np.array(new_vertices), np.array(new_triangles)


def build_mesh(quads, weld=True):
    vertices = []
    triangles = []

    for q in quads:
        start = len(vertices)
        vertices.extend(q.tolist())

        triangles.append([start + 0, start + 1, start + 2])
        triangles.append([start + 0, start + 2, start + 3])

    vertices = np.array(vertices)
    triangles = np.array(triangles)

    if weld:
        vertices, triangles = weld_vertices(vertices, triangles)

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(triangles)
    mesh.compute_vertex_normals()

    return mesh


def build_edges_from_quads(quads):
    points = []
    lines = []

    for q in quads:
        start = len(points)
        points.extend(q.tolist())

        lines.extend([
            [start + 0, start + 1],
            [start + 1, start + 2],
            [start + 2, start + 3],
            [start + 3, start + 0],
        ])

    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.array(points))
    ls.lines = o3d.utility.Vector2iVector(np.array(lines))

    return ls


def main() -> None:
    args = parse_args()

    work_dir = resolve_path(args.work_dir)
    plane_dir = work_dir / args.plane_subdir
    output_dir = work_dir / args.output_subdir

    if not work_dir.exists():
        raise FileNotFoundError(f"Work directory does not exist: {work_dir}")

    if not plane_dir.exists():
        raise FileNotFoundError(f"Plane directory does not exist: {plane_dir}")

    h_indices, v_idx = horizontal_indices(args.vertical_axis)

    plane_files = sorted(plane_dir.glob(args.pattern))

    if not plane_files:
        raise RuntimeError(
            f"No plane files found in {plane_dir} with pattern: {args.pattern}"
        )

    print(f"Work dir:       {work_dir}")
    print(f"Plane dir:      {plane_dir}")
    print(f"Output dir:     {output_dir}")
    print(f"Pattern:        {args.pattern}")
    print(f"Vertical axis:  {args.vertical_axis}")
    print(f"Parallel dot:   {args.parallel_dot}")
    print(f"Extent margin:  {args.extent_margin}")
    print(f"Local height:   {args.local_height}")
    print(f"\nFound {len(plane_files)} wall plane files.")

    planes = []
    all_heights = []

    for idx, path in enumerate(plane_files):
        pts = load_points(path)
        hpts = pts[:, h_indices]
        heights = pts[:, v_idx]

        line = fit_2d_line(hpts)

        plane = {
            "idx": idx,
            "name": path.stem,
            "path": path,
            "points": pts,
            "hpts": hpts,
            "heights": heights,
            "line": line,
            "height_min": np.percentile(heights, args.height_low),
            "height_max": np.percentile(heights, args.height_high),
            "intersection_ts": [],
        }

        planes.append(plane)
        all_heights.extend(heights.tolist())

        print(f"\nPlane {idx}: {path.name}")
        print(f"  points: {len(pts)}")
        print(f"  line normal: {line['normal']}")
        print(f"  line direction: {line['direction']}")
        print(f"  t extent: {line['t_min']:.4f} to {line['t_max']:.4f}")
        print(f"  raw t extent: {line['t_raw_min']:.4f} to {line['t_raw_max']:.4f}")
        print(f"  height: {plane['height_min']:.4f} to {plane['height_max']:.4f}")

    global_h_min = np.percentile(np.array(all_heights), args.height_low)
    global_h_max = np.percentile(np.array(all_heights), args.height_high)

    print("\nGlobal height:")
    print(f"  {global_h_min:.4f} to {global_h_max:.4f}")

    print("\nFinding footprint line intersections...")

    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            li = planes[i]["line"]
            lj = planes[j]["line"]

            dot = abs(np.dot(li["direction"], lj["direction"]))

            if dot > args.parallel_dot:
                continue

            inter = intersect_2d_lines(li, lj)

            if inter is None:
                continue

            ti = point_to_t(li, inter)
            tj = point_to_t(lj, inter)

            ri = li["t_max"] - li["t_min"]
            rj = lj["t_max"] - lj["t_min"]

            i_ok = (li["t_min"] - args.extent_margin * ri) <= ti <= (
                li["t_max"] + args.extent_margin * ri
            )

            j_ok = (lj["t_min"] - args.extent_margin * rj) <= tj <= (
                lj["t_max"] + args.extent_margin * rj
            )

            if i_ok and j_ok:
                planes[i]["intersection_ts"].append(ti)
                planes[j]["intersection_ts"].append(tj)

                print(f"  Adjacent/intersecting: {i} ↔ {j}")
                print(f"    point 2D: {inter}")
                print(f"    t_i={ti:.4f}, t_j={tj:.4f}")
                print(f"    dot={dot:.4f}")

    quads = []

    print("\nBuilding connected wall quads...")

    for p in planes:
        line = p["line"]
        ts = p["intersection_ts"]

        if len(ts) >= 2:
            t0 = min(ts)
            t1 = max(ts)
            source = "intersection corners"

        elif len(ts) == 1:
            t_single = ts[0]
            candidates = [line["t_min"], line["t_max"]]
            other = max(candidates, key=lambda x: abs(x - t_single))
            t0, t1 = sorted([t_single, other])
            source = "one intersection + point extent"

        else:
            t0 = line["t_min"]
            t1 = line["t_max"]
            source = "point extents fallback"

        if args.local_height:
            h0 = p["height_min"]
            h1 = p["height_max"]
        else:
            h0 = global_h_min
            h1 = global_h_max

        q = build_quad_from_line(
            line=line,
            t0=t0,
            t1=t1,
            h0=h0,
            h1=h1,
            h_indices=h_indices,
            v_idx=v_idx,
        )

        quads.append(q)

        print(f"\nPlane {p['idx']}: {p['name']}")
        print(f"  boundary source: {source}")
        print(f"  intersections: {len(ts)}")
        print(f"  t bounds: {t0:.4f}, {t1:.4f}")
        print(f"  height: {h0:.4f}, {h1:.4f}")

    output_dir.mkdir(parents=True, exist_ok=True)

    mesh = build_mesh(quads, weld=True)
    edges = build_edges_from_quads(quads)

    mesh_path = output_dir / "footprint_connected_wall_shell.ply"
    obj_path = output_dir / "footprint_connected_wall_shell.obj"
    edge_path = output_dir / "footprint_connected_wall_shell_edges.ply"

    o3d.io.write_triangle_mesh(str(mesh_path), mesh)
    o3d.io.write_triangle_mesh(str(obj_path), mesh)
    o3d.io.write_line_set(str(edge_path), edges)

    print("\nSaved:")
    print(f"  {mesh_path}")
    print(f"  {obj_path}")
    print(f"  {edge_path}")


if __name__ == "__main__":
    main()