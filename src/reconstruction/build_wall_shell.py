from pathlib import Path
import argparse
import numpy as np
import open3d as o3d


def load_points(path: Path) -> np.ndarray:
    pcd = o3d.io.read_point_cloud(str(path))
    points = np.asarray(pcd.points)

    if len(points) == 0:
        raise RuntimeError(f"No points found in {path}")

    return points


def fit_plane_svd(points: np.ndarray):
    """
    Fits a plane using SVD.

    Returns:
        centroid: point on plane
        normal: unit normal vector
        u_axis: first in-plane axis
        v_axis: second in-plane axis
    """
    centroid = points.mean(axis=0)
    centered = points - centroid

    _, _, vh = np.linalg.svd(centered)

    # Normal is direction of least variance.
    normal = vh[-1]
    normal = normal / np.linalg.norm(normal)

    # In-plane axes.
    u_axis = vh[0]
    u_axis = u_axis / np.linalg.norm(u_axis)

    v_axis = np.cross(normal, u_axis)
    v_axis = v_axis / np.linalg.norm(v_axis)

    return centroid, normal, u_axis, v_axis


def project_to_plane_2d(points, centroid, u_axis, v_axis):
    """
    Converts 3D points into local 2D plane coordinates.
    """
    rel = points - centroid
    u = rel @ u_axis
    v = rel @ v_axis

    return np.column_stack([u, v])


def rectangle_from_2d(points_2d: np.ndarray, padding: float = 0.0):
    """
    Simple axis-aligned rectangle in the plane's local 2D coordinate system.
    This is good enough for a first shell.
    """
    min_u, min_v = points_2d.min(axis=0)
    max_u, max_v = points_2d.max(axis=0)

    min_u -= padding
    min_v -= padding
    max_u += padding
    max_v += padding

    rect_2d = np.array([
        [min_u, min_v],
        [max_u, min_v],
        [max_u, max_v],
        [min_u, max_v],
    ])

    return rect_2d


def plane_2d_to_3d(rect_2d, centroid, u_axis, v_axis):
    """
    Converts local 2D plane coordinates back to 3D points.
    """
    points_3d = []

    for u, v in rect_2d:
        p = centroid + u * u_axis + v * v_axis
        points_3d.append(p)

    return np.array(points_3d)


def build_mesh_from_rectangles(rectangles_3d):
    """
    Builds an Open3D triangle mesh from rectangle vertices.
    Each rectangle becomes two triangles.
    """
    vertices = []
    triangles = []

    for rect in rectangles_3d:
        start_idx = len(vertices)

        vertices.extend(rect.tolist())

        # Rectangle vertex order:
        # 0 bottom-left
        # 1 bottom-right
        # 2 top-right
        # 3 top-left
        triangles.append([start_idx + 0, start_idx + 1, start_idx + 2])
        triangles.append([start_idx + 0, start_idx + 2, start_idx + 3])

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(np.array(vertices))
    mesh.triangles = o3d.utility.Vector3iVector(np.array(triangles))
    mesh.compute_vertex_normals()

    return mesh


def save_rectangle_edges(rectangles_3d, output_path: Path):
    """
    Saves rectangle outlines as a line set for easier inspection.
    """
    all_points = []
    all_lines = []

    for rect in rectangles_3d:
        start = len(all_points)
        all_points.extend(rect.tolist())

        all_lines.extend([
            [start + 0, start + 1],
            [start + 1, start + 2],
            [start + 2, start + 3],
            [start + 3, start + 0],
        ])

    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(np.array(all_points))
    line_set.lines = o3d.utility.Vector2iVector(np.array(all_lines))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_line_set(str(output_path), line_set)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--plane_dir",
        type=Path,
        default=Path("./workspace/test_house_001/plane_outputs_d001"),
        help="Folder containing wall_plane_XX_points.ply files",
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("./workspace/test_house_001/shell_outputs"),
        help="Output folder for shell mesh",
    )

    parser.add_argument(
        "--padding",
        type=float,
        default=0.0,
        help="Padding added to each rectangle in reconstruction units",
    )

    args = parser.parse_args()

    plane_dir = args.plane_dir
    output_dir = args.output_dir

    if not plane_dir.exists():
        raise FileNotFoundError(f"Plane directory does not exist: {plane_dir}")

    plane_files = sorted(plane_dir.glob("wall_plane_*_points.ply"))

    if not plane_files:
        raise RuntimeError(f"No wall_plane_*_points.ply files found in {plane_dir}")

    rectangles = []

    print(f"Found {len(plane_files)} plane files.")

    for plane_file in plane_files:
        points = load_points(plane_file)

        centroid, normal, u_axis, v_axis = fit_plane_svd(points)
        points_2d = project_to_plane_2d(points, centroid, u_axis, v_axis)

        rect_2d = rectangle_from_2d(points_2d, padding=args.padding)
        rect_3d = plane_2d_to_3d(rect_2d, centroid, u_axis, v_axis)

        rectangles.append(rect_3d)

        print(f"\n{plane_file.name}")
        print(f"  points:   {len(points)}")
        print(f"  centroid: {centroid}")
        print(f"  normal:   {normal}")
        print(f"  rect 3D:")
        for p in rect_3d:
            print(f"    {p}")

    output_dir.mkdir(parents=True, exist_ok=True)

    mesh = build_mesh_from_rectangles(rectangles)

    mesh_path = output_dir / "wall_shell_rectangles.ply"
    obj_path = output_dir / "wall_shell_rectangles.obj"
    edge_path = output_dir / "wall_shell_edges.ply"

    o3d.io.write_triangle_mesh(str(mesh_path), mesh)
    o3d.io.write_triangle_mesh(str(obj_path), mesh)
    save_rectangle_edges(rectangles, edge_path)

    print("\nSaved:")
    print(f"  Mesh PLY: {mesh_path}")
    print(f"  Mesh OBJ: {obj_path}")
    print(f"  Edges:    {edge_path}")


if __name__ == "__main__":
    main()
