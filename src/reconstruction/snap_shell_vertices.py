from pathlib import Path
import argparse
import numpy as np
import open3d as o3d


def load_mesh(path: Path):
    mesh = o3d.io.read_triangle_mesh(str(path))
    if len(mesh.vertices) == 0:
        raise RuntimeError(f"No vertices found in mesh: {path}")
    return mesh


def snap_vertices(vertices: np.ndarray, snap_distance: float):
    """
    Groups vertices that are within snap_distance of each other
    and replaces each group with its centroid.
    """
    n = len(vertices)
    used = np.zeros(n, dtype=bool)
    snapped = vertices.copy()

    groups = []

    for i in range(n):
        if used[i]:
            continue

        dists = np.linalg.norm(vertices - vertices[i], axis=1)
        group_idx = np.where((dists <= snap_distance) & (~used))[0]

        if len(group_idx) == 0:
            continue

        group_center = vertices[group_idx].mean(axis=0)
        snapped[group_idx] = group_center
        used[group_idx] = True

        if len(group_idx) > 1:
            groups.append(group_idx.tolist())

    return snapped, groups


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("./workspace/test_house_001/shell_polygon_outputs/walls/polygon_shell.ply"),
        help="Input polygon shell mesh",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./workspace/test_house_001/shell_polygon_outputs/walls/polygon_shell_snapped.ply"),
        help="Output snapped mesh",
    )

    parser.add_argument(
        "--snap_distance",
        type=float,
        default=0.05,
        help="Distance threshold for merging nearby vertices, in reconstruction units",
    )

    args = parser.parse_args()

    mesh = load_mesh(args.input)

    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    print(f"Input vertices: {len(vertices)}")
    print(f"Input triangles: {len(triangles)}")
    print(f"Snap distance: {args.snap_distance}")

    snapped_vertices, groups = snap_vertices(vertices, args.snap_distance)

    print(f"Snapped groups: {len(groups)}")
    for i, group in enumerate(groups[:20], start=1):
        print(f"  Group {i}: {group}")

    snapped_mesh = o3d.geometry.TriangleMesh()
    snapped_mesh.vertices = o3d.utility.Vector3dVector(snapped_vertices)
    snapped_mesh.triangles = o3d.utility.Vector3iVector(triangles)
    snapped_mesh.compute_vertex_normals()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(args.output), snapped_mesh)

    print(f"Saved snapped mesh: {args.output}")


if __name__ == "__main__":
    main()
