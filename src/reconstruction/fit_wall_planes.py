from pathlib import Path
import argparse

import numpy as np
import open3d as o3d


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit planes to wall-only sparse semantic point cloud."
    )

    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="Workspace folder, e.g. workspace/ethans_house_diffmag",
    )

    parser.add_argument(
        "--input-subpath",
        type=str,
        default="semantic_outputs/wall_points.ply",
        help="Input wall-only PLY path inside work-dir.",
    )

    parser.add_argument(
        "--output-subdir",
        type=str,
        default="plane_outputs",
        help="Output folder inside work-dir.",
    )

    parser.add_argument("--max-planes", type=int, default=6)
    parser.add_argument("--distance", type=float, default=0.08)
    parser.add_argument("--min-inliers", type=int, default=100)

    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def save_cloud(points, path: Path, color=None):
    path.parent.mkdir(parents=True, exist_ok=True)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    if color is not None:
        colors = np.tile(np.array(color, dtype=float), (len(points), 1))
        pcd.colors = o3d.utility.Vector3dVector(colors)

    o3d.io.write_point_cloud(str(path), pcd)


def fit_planes(points, max_planes=5, distance_threshold=0.06, min_inliers=100):
    remaining = points.copy()
    planes = []

    for i in range(max_planes):
        if len(remaining) < min_inliers:
            break

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(remaining)

        plane_model, inliers = pcd.segment_plane(
            distance_threshold=distance_threshold,
            ransac_n=3,
            num_iterations=3000,
        )

        inliers = np.array(inliers, dtype=int)

        if len(inliers) < min_inliers:
            break

        inlier_points = remaining[inliers]

        outlier_mask = np.ones(len(remaining), dtype=bool)
        outlier_mask[inliers] = False
        remaining = remaining[outlier_mask]

        a, b, c, d = plane_model
        normal = np.array([a, b, c], dtype=float)
        normal = normal / np.linalg.norm(normal)

        planes.append({
            "index": i + 1,
            "model": plane_model,
            "normal": normal,
            "inlier_points": inlier_points,
            "inlier_count": len(inlier_points),
        })

        print(f"\nPlane {i + 1}")
        print(f"  equation: {a:.6f}x + {b:.6f}y + {c:.6f}z + {d:.6f} = 0")
        print(f"  normal:   {normal}")
        print(f"  inliers:  {len(inlier_points)}")
        print(f"  remaining points: {len(remaining)}")

    return planes, remaining


def main() -> None:
    args = parse_args()

    work_dir = resolve_path(args.work_dir)
    input_path = work_dir / args.input_subpath
    output_dir = work_dir / args.output_subdir

    if not work_dir.exists():
        raise FileNotFoundError(f"Work directory does not exist: {work_dir}")

    if not input_path.exists():
        raise FileNotFoundError(f"Input point cloud does not exist: {input_path}")

    print(f"Work dir:      {work_dir}")
    print(f"Input cloud:   {input_path}")
    print(f"Output folder: {output_dir}")

    pcd = o3d.io.read_point_cloud(str(input_path))
    points = np.asarray(pcd.points)

    if len(points) == 0:
        raise RuntimeError("Input point cloud has no points.")

    print(f"\nLoaded {len(points)} wall points from {input_path}")

    planes, remaining = fit_planes(
        points,
        max_planes=args.max_planes,
        distance_threshold=args.distance,
        min_inliers=args.min_inliers,
    )

    colors = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
    ]

    all_plane_points = []
    all_plane_colors = []

    for plane in planes:
        idx = plane["index"]
        pts = plane["inlier_points"]
        color = colors[(idx - 1) % len(colors)]

        save_cloud(
            pts,
            output_dir / f"wall_plane_{idx:02d}_points.ply",
            color=color,
        )

        all_plane_points.append(pts)
        all_plane_colors.append(np.tile(color, (len(pts), 1)))

    if all_plane_points:
        merged_points = np.vstack(all_plane_points)
        merged_colors = np.vstack(all_plane_colors)

        merged = o3d.geometry.PointCloud()
        merged.points = o3d.utility.Vector3dVector(merged_points)
        merged.colors = o3d.utility.Vector3dVector(merged_colors)

        output_dir.mkdir(parents=True, exist_ok=True)
        o3d.io.write_point_cloud(
            str(output_dir / "wall_planes_colored.ply"),
            merged,
        )

    if len(remaining) > 0:
        save_cloud(
            remaining,
            output_dir / "wall_remaining_points.ply",
            color=[0.5, 0.5, 0.5],
        )

    print(f"\nSaved plane outputs to: {output_dir}")


if __name__ == "__main__":
    main()