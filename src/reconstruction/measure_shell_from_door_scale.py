from pathlib import Path
import argparse
import json
import csv
import numpy as np
import open3d as o3d


def triangle_area(a, b, c):
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a))


def quad_area_from_two_triangles(vertices, tri1, tri2):
    a1, b1, c1 = vertices[tri1]
    a2, b2, c2 = vertices[tri2]
    return triangle_area(a1, b1, c1) + triangle_area(a2, b2, c2)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--shell_mesh",
        type=Path,
        default=Path("./workspace/test_house_001/footprint_connected_shell_outputs/footprint_connected_wall_shell.ply"),
        help="Connected wall shell PLY",
    )

    parser.add_argument(
        "--scale_json",
        type=Path,
        required=True,
        help="JSON produced by project_door_to_wall.py",
    )

    parser.add_argument(
        "--output_csv",
        type=Path,
        default=Path("./workspace/test_house_001/measurements/wall_square_footage.csv"),
    )

    args = parser.parse_args()

    if not args.shell_mesh.exists():
        raise FileNotFoundError(args.shell_mesh)

    if not args.scale_json.exists():
        raise FileNotFoundError(args.scale_json)

    with open(args.scale_json, "r") as f:
        scale_data = json.load(f)

    scale_ft_per_unit = float(scale_data["scale_ft_per_model_unit"])
    area_scale = scale_ft_per_unit ** 2

    mesh = o3d.io.read_triangle_mesh(str(args.shell_mesh))
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    if len(triangles) % 2 != 0:
        raise RuntimeError("Expected two triangles per wall panel.")

    wall_count = len(triangles) // 2

    rows = []
    total_units2 = 0.0
    total_sqft = 0.0

    print(f"Scale: {scale_ft_per_unit:.6f} ft/model unit")
    print(f"Area scale: {area_scale:.6f} sqft/model unit²")
    print(f"Walls detected: {wall_count}")

    for wall_idx in range(wall_count):
        tri1 = triangles[wall_idx * 2]
        tri2 = triangles[wall_idx * 2 + 1]

        area_units2 = quad_area_from_two_triangles(vertices, tri1, tri2)
        area_sqft = area_units2 * area_scale

        total_units2 += area_units2
        total_sqft += area_sqft

        wall_id = wall_idx + 1

        rows.append({
            "wall_id": wall_id,
            "area_model_units_sq": area_units2,
            "area_sqft": area_sqft,
        })

        print(f"\nWall {wall_id}")
        print(f"  Area model units²: {area_units2:.6f}")
        print(f"  Area sqft:         {area_sqft:.2f}")

    rows.append({
        "wall_id": "TOTAL",
        "area_model_units_sq": total_units2,
        "area_sqft": total_sqft,
    })

    print("\nTOTAL")
    print(f"  Area model units²: {total_units2:.6f}")
    print(f"  Area sqft:         {total_sqft:.2f}")

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(args.output_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["wall_id", "area_model_units_sq", "area_sqft"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved CSV: {args.output_csv}")


if __name__ == "__main__":
    main()
