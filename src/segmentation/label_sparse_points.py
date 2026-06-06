from pathlib import Path
from collections import Counter, defaultdict
import argparse
import csv

import cv2
import numpy as np
import pycolmap


PROJECT_ROOT = Path(__file__).resolve().parents[2]


CLASS_NAMES = {
    0: "background",
    1: "wall",
    2: "roof",
    3: "opening",
}

# RGB colors for PLY output.
CLASS_COLORS = {
    0: (120, 120, 120),  # background gray
    1: (60, 200, 80),   # wall green
    2: (70, 90, 220),   # roof blue-ish
    3: (230, 180, 50),  # opening yellow
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Label COLMAP sparse 3D points using SAM semantic masks."
    )

    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="Workspace folder, e.g. workspace/ethans_house_diffmag",
    )

    parser.add_argument(
        "--model-subdir",
        type=str,
        default="hloc_outputs/sfm_superpoint_lightglue",
        help="Sparse COLMAP model folder inside work-dir.",
    )

    parser.add_argument(
        "--mask-subdir",
        type=str,
        default="masks",
        help="Mask folder inside work-dir.",
    )

    parser.add_argument(
        "--output-subdir",
        type=str,
        default="semantic_outputs",
        help="Semantic output folder inside work-dir.",
    )

    parser.add_argument(
        "--ignore-background",
        action="store_true",
        help="If set, background votes are ignored during majority voting.",
    )

    parser.add_argument(
        "--min-votes",
        type=int,
        default=1,
        help="Minimum number of mask votes needed to label a 3D point.",
    )

    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_masks(mask_dir: Path) -> dict[str, np.ndarray]:
    """
    Load masks as:
      image stem -> mask array

    Example:
      IMG_5509_mask.png -> key 'IMG_5509'

    This avoids problems if reconstruction image names are .jpg, .jpeg,
    uppercase extensions, etc.
    """
    masks = {}

    for mask_path in sorted(mask_dir.glob("*_mask.png")):
        image_stem = mask_path.name.replace("_mask.png", "")

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if mask is None:
            print(f"Warning: could not read mask: {mask_path}")
            continue

        masks[image_stem] = mask

    return masks


def get_point2d_xy(image, point2d_idx: int):
    p2d = image.points2D[point2d_idx]

    xy = p2d.xy
    x = float(xy[0])
    y = float(xy[1])

    return x, y


def majority_vote(labels: list[int], ignore_background: bool = False):
    if ignore_background:
        labels = [x for x in labels if x != 0]

    if not labels:
        return None, 0

    counts = Counter(labels)
    label, votes = counts.most_common(1)[0]

    return label, votes


def write_ply(points, colors, output_path: Path):
    """
    Write ASCII PLY with RGB colors.

    points: list of (x, y, z)
    colors: list of (r, g, b)
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")

        for (x, y, z), (r, g, b) in zip(points, colors):
            f.write(f"{x} {y} {z} {r} {g} {b}\n")


def main() -> None:
    args = parse_args()

    work_dir = resolve_path(args.work_dir)
    model_path = work_dir / args.model_subdir
    mask_dir = work_dir / args.mask_subdir
    output_dir = work_dir / args.output_subdir

    if not work_dir.exists():
        raise FileNotFoundError(f"Work directory does not exist: {work_dir}")

    if not model_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {model_path}")

    if not mask_dir.exists():
        raise FileNotFoundError(f"Mask directory does not exist: {mask_dir}")

    print(f"Work dir:       {work_dir}")
    print(f"Sparse model:   {model_path}")
    print(f"Masks:          {mask_dir}")
    print(f"Output folder:  {output_dir}")

    print(f"\nLoading reconstruction: {model_path}")
    reconstruction = pycolmap.Reconstruction(model_path)

    print(f"Images in reconstruction: {len(reconstruction.images)}")
    print(f"3D points in reconstruction: {len(reconstruction.points3D)}")

    print(f"\nLoading masks from: {mask_dir}")
    masks = load_masks(mask_dir)

    if not masks:
        raise RuntimeError(f"No masks loaded from: {mask_dir}")

    print(f"Masks loaded: {len(masks)}")

    labeled_rows = []
    class_points = defaultdict(list)
    class_colors = defaultdict(list)

    semantic_points = []
    semantic_colors = []

    missing_mask_images = set()
    out_of_bounds_count = 0
    unlabeled_count = 0

    for point3d_id, point3d in reconstruction.points3D.items():
        xyz = np.array(point3d.xyz, dtype=float)

        label_votes = []

        for track_el in point3d.track.elements:
            image_id = track_el.image_id
            point2d_idx = track_el.point2D_idx

            if image_id not in reconstruction.images:
                continue

            image = reconstruction.images[image_id]
            image_name = image.name
            image_stem = Path(image_name).stem

            if image_stem not in masks:
                missing_mask_images.add(image_name)
                continue

            mask = masks[image_stem]

            x, y = get_point2d_xy(image, point2d_idx)

            xi = int(round(x))
            yi = int(round(y))

            if yi < 0 or yi >= mask.shape[0] or xi < 0 or xi >= mask.shape[1]:
                out_of_bounds_count += 1
                continue

            class_id = int(mask[yi, xi])
            label_votes.append(class_id)

        final_label, vote_count = majority_vote(
            label_votes,
            ignore_background=args.ignore_background,
        )

        if final_label is None or vote_count < args.min_votes:
            unlabeled_count += 1
            continue

        class_name = CLASS_NAMES.get(final_label, f"class_{final_label}")
        color = CLASS_COLORS.get(final_label, (255, 255, 255))

        semantic_points.append(tuple(xyz))
        semantic_colors.append(color)

        class_points[final_label].append(tuple(xyz))
        class_colors[final_label].append(color)

        labeled_rows.append({
            "point3D_id": point3d_id,
            "x": xyz[0],
            "y": xyz[1],
            "z": xyz[2],
            "class_id": final_label,
            "class_name": class_name,
            "votes": vote_count,
            "all_votes": " ".join(map(str, label_votes)),
        })

    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "semantic_points.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "point3D_id",
                "x",
                "y",
                "z",
                "class_id",
                "class_name",
                "votes",
                "all_votes",
            ],
        )
        writer.writeheader()
        writer.writerows(labeled_rows)

    semantic_ply_path = output_dir / "semantic_sparse.ply"

    write_ply(
        semantic_points,
        semantic_colors,
        semantic_ply_path,
    )

    for class_id, pts in class_points.items():
        class_name = CLASS_NAMES.get(class_id, f"class_{class_id}")
        safe_name = class_name.replace(" ", "_")

        write_ply(
            pts,
            class_colors[class_id],
            output_dir / f"{safe_name}_points.ply",
        )

    print("\nDone.")
    print(f"Labeled points: {len(labeled_rows)}")
    print(f"Unlabeled points: {unlabeled_count}")
    print(f"Out-of-bounds observations: {out_of_bounds_count}")

    if missing_mask_images:
        print("\nWarning: missing masks for these reconstruction images:")
        for name in sorted(missing_mask_images):
            print(f"  {name}")

    print("\nClass counts:")
    counts = Counter(row["class_id"] for row in labeled_rows)

    for class_id, count in sorted(counts.items()):
        print(f"  {class_id} ({CLASS_NAMES.get(class_id, 'unknown')}): {count}")

    print(f"\nCSV: {csv_path}")
    print(f"PLY: {semantic_ply_path}")
    print(f"Output folder: {output_dir}")


if __name__ == "__main__":
    main()