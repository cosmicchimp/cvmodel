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
    Fit plane using SVD.

    Plane:
        n dot x + d = 0
    """
    centroid = points.mean(axis=0)
    centered = points - centroid

    _, _, vh = np.linalg.svd(centered)

    normal = vh[-1]
    normal = normal / np.linalg.norm(normal)

    d = -np.dot(normal, centroid)

    # Plane local basis
    u_axis = vh[0]
    u_axis = u_axis / np.linalg.norm(u_axis)

    v_axis = np.cross(normal, u_axis)
    v_axis = v_axis / np.linalg.norm(v_axis)

    return {
        "centroid": centroid,
        "normal": normal,
        "d": d,
        "u_axis": u_axis,
        "v_axis": v_axis,
        "points": points,
    }


def plane_intersection_line(n1, d1, n2, d2):
    """
    Returns point and direction for intersection line of two planes:
        n1 dot x + d1 = 0
        n2 dot x + d2 = 0

    Returns None if planes are nearly parallel.
    """
    direction = np.cross(n1, n2)
    denom = np.linalg.norm(direction) ** 2

    if denom < 1e-8:
        return None

    # Formula for point on intersection line
    point = np.cross((d2 * n1 - d1 * n2), direction) / denom

    direction = direction / np.linalg.norm(direction)

    return point, direction


def point_line_distance(points, line_point, line_dir):
    """
    Distance from points to a 3D line.
    """
    rel = points - line_point
    cross = np.cross(rel, line_dir)
    return np.linalg.norm(cross, axis=1)


def project_to_plane_2d(points, centroid, u_axis, v_axis):
    rel = points - centroid
    u = rel @ u_axis
    v = rel @ v_axis
    return np.column_stack([u, v])


def line_to_plane_u_coordinate(line_point, line_dir, plane):
    """
    Approximate where an intersection line falls in a plane's local 2D system.

    For mostly vertical wall corner lines, the line should correspond to a
    roughly constant u coordinate in the wall plane.
    """
    centroid = plane["centroid"]
    u_axis = plane["u_axis"]

    u = np.dot(line_point - centroid, u_axis)

    return u


def build_wall_polygon_from_bounds(plane, left_u, right_u, bottom_v, top_v):
    """
    Builds a 4-corner wall polygon in the local 2D plane coordinates.
    """
    centroid = plane["centroid"]
    u_axis = plane["u_axis"]
    v_axis = plane["v_axis"]

    # Ensure order
    u_min = min(left_u, right_u)
    u_max = max(left_u, right_u)

    v_min = bottom_v
    v_max = top_v

    poly_2d = np.array([
        [u_min, v_min],
        [u_max, v_min],
        [u_max, v_max],
        [u_min, v_max],
    ])

    poly_3d = []
    for u, v in poly_2d:
        p = centroid + u * u_axis + v * v_axis
        poly_3d.append(p)

    return np.array(poly_3d)


def build_mesh_from_polygons(polygons):
    vertices = []
    triangles = []

    for poly in polygons:
        start = len(vertices)
        vertices.extend(poly.tolist())

        # quad -> two triangles
        triangles.append([start + 0, start + 1, start + 2])
        triangles.append([start + 0, start + 2, start + 3])

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(np.array(vertices))
    mesh.triangles = o3d.utility.Vector3iVector(np.array(triangles))
    mesh.compute_vertex_normals()

    return mesh


def build_edges_from_polygons(polygons):
    points = []
    lines = []

    for poly in polygons:
        start = len(points)
        points.extend(poly.tolist())

        lines.extend([
            [start + 0, start + 1],
            [start + 1, start + 2],
            [start + 2, start + 3],
            [start + 3, start + 0],
        ])

    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(np.array(points))
    line_set.lines = o3d.utility.Vector2iVector(np.array(lines))

    return line_set


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--plane_dir",
        type=Path,
        default=Path("./workspace/test_house_001/plane_outputs"),
        help="Folder containing wall_plane_XX_points.ply files",
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("./workspace/test_house_001/connected_shell_outputs"),
        help="Output folder",
    )

    parser.add_argument(
        "--pattern",
        type=str,
        default="wall_plane_*_points.ply",
        help="Plane point file pattern",
    )

    parser.add_argument(
        "--adjacency_distance",
        type=float,
        default=0.25,
        help="Max median distance from plane points to intersection line for adjacency",
    )

    parser.add_argument(
        "--parallel_threshold",
        type=float,
        default=0.95,
        help="Abs dot product above this means planes are treated as parallel",
    )

    parser.add_argument(
        "--height_percentile_low",
        type=float,
        default=2.0,
        help="Low percentile for wall vertical extent",
    )

    parser.add_argument(
        "--height_percentile_high",
        type=float,
        default=98.0,
        help="High percentile for wall vertical extent",
    )

    args = parser.parse_args()

    plane_files = sorted(args.plane_dir.glob(args.pattern))

    if not plane_files:
        raise RuntimeError(f"No plane files found in {args.plane_dir} with pattern {args.pattern}")

    print(f"Found {len(plane_files)} wall plane files.")

    planes = []

    for i, path in enumerate(plane_files):
        points = load_points(path)
        plane = fit_plane_svd(points)
        plane["name"] = path.stem
        plane["index"] = i
        planes.append(plane)

        print(f"\nPlane {i}: {path.name}")
        print(f"  points: {len(points)}")
        print(f"  normal: {plane['normal']}")
        print(f"  d:      {plane['d']}")

    # Find candidate shared intersection lines between non-parallel planes.
    intersections = []

    print("\nFinding plane intersections...")

    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            p1 = planes[i]
            p2 = planes[j]

            n1 = p1["normal"]
            n2 = p2["normal"]

            normal_dot = abs(np.dot(n1, n2))

            if normal_dot > args.parallel_threshold:
                continue

            result = plane_intersection_line(n1, p1["d"], n2, p2["d"])

            if result is None:
                continue

            line_point, line_dir = result

            # Check whether intersection line is close to both point clusters.
            dist1 = point_line_distance(p1["points"], line_point, line_dir)
            dist2 = point_line_distance(p2["points"], line_point, line_dir)

            med1 = np.median(dist1)
            med2 = np.median(dist2)

            if med1 <= args.adjacency_distance and med2 <= args.adjacency_distance:
                intersections.append({
                    "i": i,
                    "j": j,
                    "line_point": line_point,
                    "line_dir": line_dir,
                    "median_dist_i": med1,
                    "median_dist_j": med2,
                })

                print(f"  Adjacent: plane {i} ↔ plane {j}")
                print(f"    median distances: {med1:.4f}, {med2:.4f}")
                print(f"    line point: {line_point}")
                print(f"    line dir:   {line_dir}")

    if not intersections:
        print("\nNo adjacent plane intersections found.")
        print("Try increasing --adjacency_distance.")
        return

    # For each plane, collect u-coordinates of neighboring intersection lines.
    plane_boundaries = {i: [] for i in range(len(planes))}

    for inter in intersections:
        i = inter["i"]
        j = inter["j"]
        line_point = inter["line_point"]
        line_dir = inter["line_dir"]

        u_i = line_to_plane_u_coordinate(line_point, line_dir, planes[i])
        u_j = line_to_plane_u_coordinate(line_point, line_dir, planes[j])

        plane_boundaries[i].append(u_i)
        plane_boundaries[j].append(u_j)

    polygons = []

    print("\nBuilding connected wall polygons...")

    for i, plane in enumerate(planes):
        points = plane["points"]
        pts_2d = project_to_plane_2d(
            points,
            plane["centroid"],
            plane["u_axis"],
            plane["v_axis"],
        )

        # Vertical-ish extent in local v coordinate.
        bottom_v = np.percentile(pts_2d[:, 1], args.height_percentile_low)
        top_v = np.percentile(pts_2d[:, 1], args.height_percentile_high)

        neighbor_us = plane_boundaries[i]

        if len(neighbor_us) >= 2:
            left_u = min(neighbor_us)
            right_u = max(neighbor_us)
            source = "intersection boundaries"
        else:
            # Fallback to point extents if not enough neighboring intersections.
            left_u = np.percentile(pts_2d[:, 0], 2)
            right_u = np.percentile(pts_2d[:, 0], 98)
            source = "point extents fallback"

        poly = build_wall_polygon_from_bounds(
            plane,
            left_u,
            right_u,
            bottom_v,
            top_v,
        )

        polygons.append(poly)

        print(f"\nPlane {i}: {plane['name']}")
        print(f"  boundary source: {source}")
        print(f"  u bounds: {left_u:.4f}, {right_u:.4f}")
        print(f"  v bounds: {bottom_v:.4f}, {top_v:.4f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    mesh = build_mesh_from_polygons(polygons)
    edges = build_edges_from_polygons(polygons)

    mesh_path = args.output_dir / "connected_wall_shell.ply"
    obj_path = args.output_dir / "connected_wall_shell.obj"
    edge_path = args.output_dir / "connected_wall_shell_edges.ply"

    o3d.io.write_triangle_mesh(str(mesh_path), mesh)
    o3d.io.write_triangle_mesh(str(obj_path), mesh)
    o3d.io.write_line_set(str(edge_path), edges)

    print("\nSaved:")
    print(f"  Mesh PLY: {mesh_path}")
    print(f"  Mesh OBJ: {obj_path}")
    print(f"  Edges:    {edge_path}")


if __name__ == "__main__":
    main()
