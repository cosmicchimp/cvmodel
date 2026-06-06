from pathlib import Path
import argparse

import cv2
import numpy as np
import torch
from ultralytics.models.sam import SAM3SemanticPredictor


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_SAM3_WEIGHTS = "/home/cosmicchimp/models/sam3.pt"


CLASSES = {
    0: "background",
    1: "wall",
    2: "roof",
    3: "opening",
    4: "deck_stairs",
    5: "railing",
}

CLASS_PROMPTS = {
    1: [
        "flat vertical exterior wall surface",
        "flat house siding wall",
        "vertical building facade wall plane",
    ],
    2: [
        "roof",
        "shingle roof",
        "roof surface",
    ],
    3: [
        "window",
        "door",
        "garage door",
    ],
    4: [
        "wooden deck",
        "outdoor deck",
        "deck staircase",
        "outdoor stairs",
        "porch steps",
        "wooden stairs",
    ],
    5: [
        "deck railing",
        "stair railing",
        "porch railing",
        "handrail",
    ],
}

# Higher priority classes overwrite lower priority ones.
CLASS_PRIORITY = {
    0: 0,
    1: 1,  # wall
    2: 2,  # roof
    3: 3,  # opening
    4:4,
    5:5
}

DEBUG_COLORS = {
    0: (0, 0, 0),
    1: (80, 200, 80),      # wall
    2: (80, 80, 220),      # roof
    3: (220, 180, 40),     # opening
    4: (180, 80, 220),     # deck/stairs
    5: (40, 220, 220),     # railing
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate SAM semantic masks for a workspace image folder."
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
        help="Image folder inside work-dir. Default: images",
    )

    parser.add_argument(
        "--mask-subdir",
        type=str,
        default="masks",
        help="Output mask folder inside work-dir. Default: masks",
    )

    parser.add_argument(
        "--debug-subdir",
        type=str,
        default="mask_debug",
        help="Output debug overlay folder inside work-dir. Default: mask_debug",
    )

    parser.add_argument(
        "--sam-weights",
        type=str,
        default=DEFAULT_SAM3_WEIGHTS,
        help=f"Path to SAM3 weights. Default: {DEFAULT_SAM3_WEIGHTS}",
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="SAM confidence threshold. Default: 0.25",
    )

    parser.add_argument(
        "--half",
        action="store_true",
        help="Use half precision. Recommended only when using CUDA/GPU.",
    )

    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    """
    Resolve relative paths against the project root so the script works
    whether called from repo root or from src/reconstruction.
    """
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def masks_to_numpy(result):
    """
    Converts a SAM/Ultralytics result into a boolean numpy array:
    shape = [num_masks, height, width]
    """
    if result is None or result.masks is None or result.masks.data is None:
        return None

    data = result.masks.data

    if isinstance(data, torch.Tensor):
        data = data.detach().cpu().numpy()

    return data.astype(bool)


def apply_masks(class_map, priority_map, masks, class_id):
    """
    Writes SAM masks into one semantic class map.
    """
    if masks is None:
        return

    priority = CLASS_PRIORITY[class_id]

    for m in masks:
        update = m & (priority >= priority_map)
        class_map[update] = class_id
        priority_map[update] = priority


def save_debug_overlay(image_bgr, class_map, out_path):
    color_mask = np.zeros_like(image_bgr)

    for class_id, color in DEBUG_COLORS.items():
        color_mask[class_map == class_id] = color

    overlay = cv2.addWeighted(image_bgr, 0.65, color_mask, 0.35, 0.0)
    cv2.imwrite(str(out_path), overlay)


def main() -> None:
    args = parse_args()

    work_dir = resolve_path(args.work_dir)
    image_dir = work_dir / args.images_subdir
    mask_dir = work_dir / args.mask_subdir
    debug_dir = work_dir / args.debug_subdir

    if not work_dir.exists():
        raise FileNotFoundError(f"Work folder not found: {work_dir}")

    if not image_dir.exists():
        raise FileNotFoundError(f"Image folder not found: {image_dir}")

    mask_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted([
        p for p in image_dir.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    if not image_files:
        raise RuntimeError(f"No JPG/PNG images found in {image_dir}")

    print(f"Work dir:  {work_dir}")
    print(f"Images:    {image_dir}")
    print(f"Masks:     {mask_dir}")
    print(f"Debug:     {debug_dir}")
    print(f"Image count: {len(image_files)}")

    overrides = dict(
        model=args.sam_weights,
        task="segment",
        mode="predict",
        conf=args.conf,
        half=args.half,
        save=False,
        verbose=False,
    )

    predictor = SAM3SemanticPredictor(overrides=overrides)

    for image_path in image_files:
        print(f"\nProcessing {image_path.name}")

        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            print(f"Skipping unreadable image: {image_path}")
            continue

        h, w = image_bgr.shape[:2]

        class_map = np.zeros((h, w), dtype=np.uint8)
        priority_map = np.zeros((h, w), dtype=np.uint8)

        predictor.set_image(str(image_path))

        for class_id, prompts in CLASS_PROMPTS.items():
            print(f"  Class {class_id}: {CLASSES[class_id]}")

            all_masks = []

            for prompt in prompts:
                print(f"    Prompt: {prompt}")

                results = predictor(text=[prompt])

                if results is None:
                    continue

                if not isinstance(results, (list, tuple)):
                    results = [results]

                for result in results:
                    masks = masks_to_numpy(result)
                    if masks is not None:
                        all_masks.append(masks)

            if all_masks:
                all_masks = np.concatenate(all_masks, axis=0)
                apply_masks(class_map, priority_map, all_masks, class_id)

        mask_path = mask_dir / f"{image_path.stem}_mask.png"
        debug_path = debug_dir / f"{image_path.stem}_debug.jpg"

        cv2.imwrite(str(mask_path), class_map)
        save_debug_overlay(image_bgr, class_map, debug_path)

        print(f"  Saved mask:  {mask_path}")
        print(f"  Saved debug: {debug_path}")


if __name__ == "__main__":
    main()