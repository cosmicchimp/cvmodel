from pathlib import Path
import argparse
import json

import cv2
import numpy as np
import open3d as o3d
import pycolmap
import matplotlib.pyplot as plt


def load_image_points(image_path: Path):
    """
    Click order:
    1. door bottom-left
    2. door bottom-right
    3. door top-right
    4. door top-left
    """
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(12, 8))
    plt.imshow(img_rgb)
    plt.title("Click: bottom-left, bottom-right, top-right, top-left")
    pts = plt.ginput(4, timeout=0)
    plt.close()

    if len(pts) != 4:
        raise RuntimeError("Expected exactly 4 clicked points.")

    return np.array(pts, dtype=float)


def parse_points_arg(points_str: str):
    """
    Format:
    x1,y1;x2,y2;x3,y3;x4,y4
    """
    pts = []
    for part in points_str.split(";"):
        x, y = part.split(",")
        pts.append([float(x), float(y)])

    if len(pts) != 4:
        raise ValueError("Expected exactly 4 points.")

    return np.array(pts, dtype=float)


def get_image_by_name(reconstruction, image_name: str):
    for image_id, image in reconstruction.images.items():
        if image.name == image_name:
            return image_id, image

    available = [img.name for img in reconstruction.images.values()]
    raise ValueError(
        f"Image '{image_name}' not found in reconstruction.\n"
        f"Available examples: {available[:10]}"
    )


def get_camera_pose(image):
    """
    Get world-to-camera rotation R and translation t.
    COLMAP convention:
        x_cam = R @ x_world + t

    Camera center:
        C = -R.T @ t
    """
    T = image.cam_from_world

    # Some pycolmap versions expose this as method-like.
    if callable(T):
        T = T()

    if hasattr(T, "matrix"):
        M = np.asarray(T.matrix())
        if M.shape == (3, 4):
            R = M[:, :3]
            t = M[:, 3]
            return R, t
        if M.shape == (4, 4):
            R = M[:3, :3]
            t = M[:3, 3]
            return R, t

    if hasattr(T, "rotation") and hasattr(T, "translation"):
        rot = T.rotation
        if hasattr(rot, "matrix"):
            R = np.asarray(rot.matrix())
        elif hasattr(rot, "to_matrix"):
            R = np.asarray(rot.to_matrix())
        else:
            R = np.asarray(rot)

        t = np.asarray(T.translation)
        return R, t

    raise RuntimeError("Could not parse camera pose from pycolmap image.")


def pixel_to_camera_ray(camera, xy):
    """
    Convert image pixel to normalized camera ray.

    Prefer pycolmap's camera.cam_from_img because it handles intrinsics properly.
    Fallback handles common COLMAP camera models approximately.
    """
    xy = np.asarray(xy, dtype=float)

    if hasattr(camera, "cam_from_img"):
        cam_xy = np.asarray(camera.cam_from_img(xy), dtype=float)
        ray = np.array([cam_xy[0], cam_xy[1], 1.0], dtype=float)
        return ray / np.linalg.norm(ray)

    model_name = str(camera.model).upper()
    params = np.asarray(camera.params, dtype=float)

    if "SIMPLE_PINHOLE" in model_name:
        f, cx, cy = params[:3]
        x = (xy[0] - cx) / f
        y = (xy[1] - cy) / f

    elif "PINHOLE" in model_name:
        fx, fy, cx, cy = params[:4]
        x = (xy[0] - cx) / fx
        y = (xy[1] - cy) / fy

    elif "SIMPLE_RADIAL" in model_name:
        f, cx, cy = params[:3]
        x = (xy[0] - cx) / f
        y = (xy[1] - cy) / f

    elif "RADIAL" in model_name:
        f, cx, cy = params[:3]
        x = (xy[0] - cx) / f
        y = (xy[1] - cy) / f

    else:
        raise RuntimeError(f"Unsupported camera model fallback: {model_name}")

    ray = np.array([x, y, 1.0], dtype=float)
    return ray / np.linalg.norm(ray)


def get_wall_quad_from_mesh(mesh_path: Path, wall_id: int):
    """
    Assumes your connected wall shell has two triangles per wall quad.

    wall_id is 1-based:
        wall_id=1 -> triangles 0 and 1
        wall_id=2 -> triangles 2 and 3
    """
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))

    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    if len(triangles) % 2 != 0:
        raise RuntimeError("Expected two triangles per wall quad.")

    wall_count = len(triangles) // 2

    if wall_id < 1 or wall_id > wall_count:
        raise ValueError(f"wall_id must be between 1 and {wall_count}")

    tri1 = triangles[(wall_id - 1) * 2]
    tri2 = triangles[(wall_id - 1) * 2 + 1]

    unique_ids = []
    for idx in list(tri1) + list(tri2):
        if int(idx) not in unique_ids:
            unique_ids.append(int(idx))

    if len(unique_ids) != 4:
        raise RuntimeError(f"Expected 4 unique vertices for wall {wall_id}, got {len(unique_ids)}")

    quad = vertices[unique_ids]

    return quad, tri1, tri2


def fit_plane_from_quad(quad):
    p0, p1, p2 = quad[0], quad[1], quad[2]
    normal = np.cross(p1 - p0, p2 - p0)
    normal = normal / np.linalg.norm(normal)
    d = -np.dot(normal, p0)
    return normal, d


def intersect_ray_with_plane(ray_origin, ray_dir, plane_normal, plane_d):
    denom = np.dot(plane_normal, ray_dir)

    if abs(denom) < 1e-9:
        raise RuntimeError("Ray is nearly parallel to wall plane.")

    t = -(np.dot(plane_normal, ray_origin) + plane_d) / denom

    if t < 0:
        raise RuntimeError("Intersection is behind the camera.")

    return ray_origin + t * ray_dir


def triangle_area(a, b, c):
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a))


def quad_area(quad):
    return triangle_area(quad[0], quad[1], quad[2]) + triangle_area(quad[0], quad[2], quad[3])


def save_door_polygon_ply(points_3d, output_path: Path):
    vertices = np.asarray(points_3d)

    # door quad: BL, BR, TR, TL
    triangles = np.array([
        [0, 1, 2],
        [0, 2, 3],
    ])

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(triangles)
    mesh.compute_vertex_normals()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(output_path), mesh)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_path",
        type=Path,
        default=Path("./workspace/test_house_001/hloc_outputs/sfm_superpoint_lightglue"),
        help="COLMAP/hloc sparse model folder",
    )

    parser.add_argument(
        "--shell_mesh",
        type=Path,
        default=Path("./workspace/test_house_001/footprint_connected_shell_outputs/footprint_connected_wall_shell.ply"),
        help="Connected wall shell PLY",
    )

    parser.add_argument(
        "--image_dir",
        type=Path,
        default=Path("./workspace/test_house_001/images"),
    )

    parser.add_argument(
        "--image_name",
        required=True,
        help="Image name as stored in COLMAP, for example img_012.jpg",
    )

    parser.add_argument(
        "--wall_id",
        type=int,
        required=True,
        help="Which wall panel the door is on. 1-based wall ID.",
    )

    parser.add_argument(
        "--real_door_height_ft",
        type=float,
        default=6.6667,
        help="Real door height in feet. 6 ft 8 in = 6.6667",
    )

    parser.add_argument(
        "--points",
        type=str,
        default=None,
        help="Optional manual pixel points: x1,y1;x2,y2;x3,y3;x4,y4",
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("./workspace/test_house_001/measurements"),
    )

    args = parser.parse_args()

    reconstruction = pycolmap.Reconstruction(args.model_path)
    image_id, image = get_image_by_name(reconstruction, args.image_name)
    camera = reconstruction.cameras[image.camera_id]

    R, t = get_camera_pose(image)

    camera_center_world = -R.T @ t

    image_path = args.image_dir / args.image_name

    if args.points:
        clicked_pixels = parse_points_arg(args.points)
    else:
        clicked_pixels = load_image_points(image_path)

    quad, tri1, tri2 = get_wall_quad_from_mesh(args.shell_mesh, args.wall_id)
    plane_normal, plane_d = fit_plane_from_quad(quad)

    projected_points = []

    for xy in clicked_pixels:
        ray_cam = pixel_to_camera_ray(camera, xy)
        ray_world = R.T @ ray_cam
        ray_world = ray_world / np.linalg.norm(ray_world)

        point_3d = intersect_ray_with_plane(
            camera_center_world,
            ray_world,
            plane_normal,
            plane_d,
        )

        projected_points.append(point_3d)

    projected_points = np.asarray(projected_points)

    # Click order:
    # 0 bottom-left, 1 bottom-right, 2 top-right, 3 top-left
    bottom_mid = (projected_points[0] + projected_points[1]) / 2.0
    top_mid = (projected_points[2] + projected_points[3]) / 2.0

    model_door_height = np.linalg.norm(top_mid - bottom_mid)
    scale_ft_per_unit = args.real_door_height_ft / model_door_height
    area_scale = scale_ft_per_unit ** 2

    wall_area_model = quad_area(quad)
    wall_area_sqft = wall_area_model * area_scale

    args.output_dir.mkdir(parents=True, exist_ok=True)

    door_ply = args.output_dir / f"door_projection_wall_{args.wall_id}_{Path(args.image_name).stem}.ply"
    save_door_polygon_ply(projected_points, door_ply)

    result = {
        "image_name": args.image_name,
        "wall_id": args.wall_id,
        "clicked_pixels": clicked_pixels.tolist(),
        "projected_door_points_3d": projected_points.tolist(),
        "model_door_height_units": float(model_door_height),
        "real_door_height_ft": float(args.real_door_height_ft),
        "scale_ft_per_model_unit": float(scale_ft_per_unit),
        "area_scale_sqft_per_model_unit_sq": float(area_scale),
        "wall_area_model_units_sq": float(wall_area_model),
        "wall_area_sqft": float(wall_area_sqft),
        "door_projection_ply": str(door_ply),
    }

    json_path = args.output_dir / f"door_scale_wall_{args.wall_id}_{Path(args.image_name).stem}.json"

    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)

    print("\nProjection complete.")
    print(f"Image: {args.image_name}")
    print(f"Wall ID: {args.wall_id}")
    print(f"Model door height: {model_door_height:.6f} units")
    print(f"Real door height:  {args.real_door_height_ft:.6f} ft")
    print(f"Scale:             {scale_ft_per_unit:.6f} ft/unit")
    print(f"Wall area:         {wall_area_model:.6f} units²")
    print(f"Wall area:         {wall_area_sqft:.2f} sqft")
    print(f"Saved door PLY:    {door_ply}")
    print(f"Saved JSON:        {json_path}")


if __name__ == "__main__":
    main()
