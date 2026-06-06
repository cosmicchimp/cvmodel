from pathlib import Path
import argparse
import numpy as np
import open3d as o3d
from scipy.spatial import ConvexHull


def load_points(path: Path) -> np.ndarray:
    pcd = o3d.io.read_point_cloud(str(path))
    points = np.asarray(pcd.points)

    if len(points) == 0:
        raise RuntimeError(f"No points found in {path}")

    return points


def fit_plane_svd(points: np.ndarray):
    """
    Fits a local plane using SVD.

    Returns:
        centroid: point on the plane
        normal: plane normal
        u_axis: first in-plane axis
        v_axis: second in-plane axis
    """
    centroid = points.mean(axis=0)
    centered = points - centroid

    _, _, vh = np.linalg.svd(centered)

    normal = vh[-1]
    normal = normal / np.linalg.norm(normal)

    u_axis = vh[0]
    u_axis = u_axis / np.linalg.norm(u_axis)

    v_axis = np.cross(normal, u_axis)
    v_axis = v_axis / np.linalg.norm(v_axis)

    return centroid, normal, u_axis, v_axis


def project_points_to_2d(points, centroid, u_axis, v_axis):
    """
    Projects 3D points onto the local 2D coordinate system of the fitted plane.
    """
    rel = points - centroid
    u = rel @ u_axis
    v = rel @ v_axis
    return np.column_stack([u, v])


def points_2d_to_3d(poly_2d, centroid, u_axis, v_axis):
    """
    Converts local 2D polygon vertices back into 3D.
    """
    points_3d = []
    for u, v in poly_2d:
        p = centroid + u * u_axis + v * v_axis
        points_3d.append(p)

    return np.array(points_3d)


def percentile_trim_2d(points_2d, low_percentile=2.0, high_percentile=98.0):
    """
    Removes extreme projected outliers before computing the polygon boundary.
    This prevents one bad sparse point from stretching the polygon.
    """
    low = np.percentile(points_2d, low_percentile, axis=0)
    high = np.percentile(points_2d, high_percentile, axis=0)

    keep = np.all((points_2d >= low) & (points_2d <= high), axis=1)
    trimmed = points_2d[keep]

    if len(trimmed) < 3:
        return points_2d

    return trimmed


def convex_hull_polygon(points_2d):
    """
    Creates a convex hull around the 2D projected points.
    """
    if len(points_2d) < 3:
        raise RuntimeError("Need at least 3 points to create a polygon.")

    hull = ConvexHull(points_2d)
    poly_2d = points_2d[hull.vertices]

    return poly_2d


def simplify_polygon_by_angle(poly_2d, min_angle_degrees=8.0):
    """
    Removes nearly-collinear vertices to simplify the polygon.
    This keeps stronger corners while removing tiny noisy bends.
    """
    if len(poly_2d) <= 3:
        return poly_2d

    min_angle = np.deg2rad(min_angle_degrees)

    keep_vertices = []

    n = len(poly_2d)

    for i in range(n):
        prev_pt = poly_2d[(i - 1) % n]
        curr_pt = poly_2d[i]
        next_pt = poly_2d[(i + 1) % n]

        v1 = prev_pt - curr_pt
        v2 = next_pt - curr_pt

        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)

        if norm1 == 0 or norm2 == 0:
            continue

        v1 = v1 / norm1
        v2 = v2 / norm2

        cos_angle = np.clip(np.dot(v1, v2), -1.0, 1.0)
        angle = np.arccos(cos_angle)

        # If angle is almost 180 degrees, point is nearly collinear.
        deviation_from_straight = abs(np.pi - angle)

        if deviation_from_straight > min_angle:
            keep_vertices.append(curr_pt)

    if len(keep_vertices) < 3:
        return poly_2d

    return np.array(keep_vertices)


def triangulate_polygon_fan(vertices_3d):
    """
    Triangulates a polygon using a simple fan from vertex 0.
    Works for convex polygons.
    """
    triangles = []

    for i in range(1, len(vertices_3d) - 1):
        triangles.append([0, i, i + 1])

    return triangles


def build_mesh_from_polygons(polygons_3d):
    all_vertices = []
    all_triangles = []

    for poly in polygons_3d:
        start_idx = len(all_vertices)
        all_vertices.extend(poly.tolist())

        local_tris = triangulate_polygon_fan(poly)

        for tri in local_tris:
            all_triangles.append([
                start_idx + tri[0],
                start_idx + tri[1],
                start_idx + tri[2],
            ])

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(np.array(all_vertices))
    mesh.triangles = o3d.utility.Vector3iVector(np.array(all_triangles))
    mesh.compute_vertex_normals()

    return mesh


def build_edges_from_polygons(polygons_3d):
    all_points = []
    all_lines = []

    for poly in polygons_3d:
        start = len(all_points)
        all_points.extend(poly.tolist())

        n = len(poly)
        for i in range(n):
            all_lines.append([start + i, start + ((i + 1) % n)])

    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(np.array(all_points))
    line_set.lines = o3d.utility.Vector2iVector(np.array(all_lines))

    return line_set


def save_single_polygon(poly_3d, output_path: Path):
    mesh = build_mesh_from_polygons([poly_3d])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(output_path), mesh)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--plane_dir",
        type=Path,
        default=Path("./workspace/test_house_001/plane_outputs"),
        help="Folder containing segmented plane point .ply files",
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("./workspace/test_house_001/shell_polygon_outputs"),
        help="Output folder for polygon shell",
    )

    parser.add_argument(
        "--pattern",
        type=str,
        default="*_plane_*_points.ply",
        help="Glob pattern for plane point files. Example: wall_plane_*_points.ply or roof_plane_*_points.ply",
    )

    parser.add_argument(
        "--trim_low",
        type=float,
        default=2.0,
        help="Low percentile trim for projected 2D points",
    )

    parser.add_argument(
        "--trim_high",
        type=float,
        default=98.0,
        help="High percentile trim for projected 2D points",
    )

    parser.add_argument(
        "--simplify_angle",
        type=float,
        default=8.0,
        help="Minimum angle deviation from straight line to keep polygon vertex",
    )

    args = parser.parse_args()

    plane_dir = args.plane_dir
    output_dir = args.output_dir

    if not plane_dir.exists():
        raise FileNotFoundError(f"Plane directory does not exist: {plane_dir}")

    plane_files = sorted(plane_dir.glob(args.pattern))

    if not plane_files:
        raise RuntimeError(
            f"No plane files found in {plane_dir} using pattern: {args.pattern}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    polygons_3d = []

    print(f"Found {len(plane_files)} plane files.")

    for plane_file in plane_files:
        print(f"\nProcessing: {plane_file.name}")

        points = load_points(plane_file)

        centroid, normal, u_axis, v_axis = fit_plane_svd(points)
        points_2d = project_points_to_2d(points, centroid, u_axis, v_axis)

        trimmed_2d = percentile_trim_2d(
            points_2d,
            low_percentile=args.trim_low,
            high_percentile=args.trim_high,
        )

        poly_2d = convex_hull_polygon(trimmed_2d)

        simplified_2d = simplify_polygon_by_angle(
            poly_2d,
            min_angle_degrees=args.simplify_angle,
        )

        poly_3d = points_2d_to_3d(
            simplified_2d,
            centroid,
            u_axis,
            v_axis,
        )

        polygons_3d.append(poly_3d)

        single_mesh_path = output_dir / f"{plane_file.stem}_polygon.ply"
        save_single_polygon(poly_3d, single_mesh_path)

        print(f"  Input points:       {len(points)}")
        print(f"  Trimmed 2D points:  {len(trimmed_2d)}")
        print(f"  Hull vertices:      {len(poly_2d)}")
        print(f"  Simplified vertices:{len(simplified_2d)}")
        print(f"  Normal:             {normal}")
        print(f"  Saved:              {single_mesh_path}")

    shell_mesh = build_mesh_from_polygons(polygons_3d)
    shell_edges = build_edges_from_polygons(polygons_3d)

    mesh_path = output_dir / "polygon_shell.ply"
    obj_path = output_dir / "polygon_shell.obj"
    edge_path = output_dir / "polygon_shell_edges.ply"

    o3d.io.write_triangle_mesh(str(mesh_path), shell_mesh)
    o3d.io.write_triangle_mesh(str(obj_path), shell_mesh)
    o3d.io.write_line_set(str(edge_path), shell_edges)

    print("\nSaved combined outputs:")
    print(f"  Mesh PLY: {mesh_path}")
    print(f"  Mesh OBJ: {obj_path}")
    print(f"  Edges:    {edge_path}")


if __name__ == "__main__":
    main()
