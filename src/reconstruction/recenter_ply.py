from pathlib import Path
import argparse
import numpy as np
import open3d as o3d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--percentile", type=float, default=2.0)
    parser.add_argument("--normalize", action="store_true")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    pcd = o3d.io.read_point_cloud(str(input_path))
    points = np.asarray(pcd.points)

    if len(points) == 0:
        raise RuntimeError("Point cloud has no points.")

    # Remove extreme outliers by percentile bounds.
    low = np.percentile(points, args.percentile, axis=0)
    high = np.percentile(points, 100 - args.percentile, axis=0)

    keep = np.all((points >= low) & (points <= high), axis=1)

    filtered_points = points[keep]

    if len(filtered_points) == 0:
        raise RuntimeError("Filtering removed all points.")

    # Center based on robust bounding box midpoint.
    min_bound = filtered_points.min(axis=0)
    max_bound = filtered_points.max(axis=0)
    center = (min_bound + max_bound) / 2.0

    print("Original point count:", len(points))
    print("Filtered point count:", len(filtered_points))
    print("Robust min bound:", min_bound)
    print("Robust max bound:", max_bound)
    print("Robust center:", center)

    centered = points - center

    if args.normalize:
        filtered_centered = filtered_points - center
        scale = np.max(np.linalg.norm(filtered_centered, axis=1))
        if scale > 0:
            centered = centered / scale
            print("Normalized by scale:", scale)

    pcd.points = o3d.utility.Vector3dVector(centered)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(output_path), pcd)

    print("Saved:", output_path)


if __name__ == "__main__":
    main()
