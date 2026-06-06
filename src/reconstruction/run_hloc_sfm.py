from pathlib import Path
import argparse
import shutil
from copy import deepcopy

from hloc import extract_features, match_features, pairs_from_exhaustive, reconstruction


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run HLOC SfM reconstruction on a workspace folder."
    )

    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="Workspace folder containing an images/ folder, e.g. workspace/test_house_001",
    )

    parser.add_argument(
        "--images-subdir",
        type=str,
        default="images",
        help="Name of the image folder inside work-dir. Default: images",
    )

    parser.add_argument(
        "--output-subdir",
        type=str,
        default="hloc_outputs",
        help="Name of the output folder inside work-dir. Default: hloc_outputs",
    )

    parser.add_argument(
        "--max-keypoints",
        type=int,
        default=8192,
        help="Maximum SuperPoint keypoints per image.",
    )

    parser.add_argument(
        "--resize-max",
        type=int,
        default=2048,
        help="Maximum image resize dimension for feature extraction.",
    )

    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def main() -> None:
    args = parse_args()

    work_dir = resolve_path(args.work_dir)
    images = work_dir / args.images_subdir
    outputs = work_dir / args.output_subdir

    sfm_dir = outputs / "sfm_superpoint_lightglue"
    pairs = outputs / "pairs-exhaustive.txt"

    if not work_dir.exists():
        raise FileNotFoundError(f"Work folder not found: {work_dir}")

    if not images.exists():
        raise FileNotFoundError(f"Image folder not found: {images}")

    image_files = [
        p for p in images.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", '.heic']
    ]

    if len(image_files) < 2:
        raise RuntimeError(f"Need at least 2 images. Found {len(image_files)}.")

    feature_conf = deepcopy(extract_features.confs["superpoint_aachen"])
    feature_conf["model"]["max_keypoints"] = args.max_keypoints
    feature_conf["preprocessing"]["resize_max"] = args.resize_max
    feature_conf["output"] = f"feats-superpoint-n{args.max_keypoints}-r{args.resize_max}"

    matcher_conf = match_features.confs["superpoint+lightglue"]

    print(f"Work dir: {work_dir}")
    print(f"Images: {images}")
    print(f"Image count: {len(image_files)}")
    print(f"Outputs: {outputs}")

    outputs.mkdir(parents=True, exist_ok=True)

    if sfm_dir.exists():
        print(f"Removing old SfM directory: {sfm_dir}")
        shutil.rmtree(sfm_dir)

    print("\n[1/4] Extracting SuperPoint features...")
    feature_path = extract_features.main(
        feature_conf,
        images,
        outputs,
        overwrite=True,
    )

    print("\n[2/4] Creating exhaustive image pairs...")
    pairs_from_exhaustive.main(
        pairs,
        features=feature_path,
    )

    print("\n[3/4] Matching features with LightGlue...")
    match_path = match_features.main(
        matcher_conf,
        pairs,
        feature_path,
        matches=outputs / "matches-superpoint-lightglue.h5",
        overwrite=True,
    )

    print("\n[4/4] Running COLMAP/pycolmap reconstruction...")
    model = reconstruction.main(
        sfm_dir,
        images,
        pairs,
        feature_path,
        match_path,
    )

    if model is None:
        raise RuntimeError("HLOC reconstruction failed.")

    print("\nDone.")
    print(f"Sparse model written to: {sfm_dir}")
    print("Expected files:")
    print(f"  {sfm_dir / 'cameras.bin'}")
    print(f"  {sfm_dir / 'images.bin'}")
    print(f"  {sfm_dir / 'points3D.bin'}")

    print("\nReconstruction stats:")
    print(f"  Registered images: {model.num_reg_images()}")
    print(f"  3D points: {model.num_points3D()}")


if __name__ == "__main__":
    main()