 #!/usr/bin/env python3
"""Classical computer-vision lane line extractor.

Pipeline (in order):
    1. Load a static road image with OpenCV
    2. HSV colour filtering  -> keep only white and yellow lane paint
    3. Gaussian blur         -> suppress noise before edge detection
    4. Canny edge detection  -> find lane boundaries
    5. ROI masking           -> keep only the road area in front of the car

Usage:
    python lane_extractor.py                         # process everything in images/
    python lane_extractor.py path/to/road.jpg        # process one image
    python lane_extractor.py images/ -o results/     # custom input / output
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Tunable parameters
# --------------------------------------------------------------------------
# HSV ranges (OpenCV: H 0-179, S 0-255, V 0-255)
# Low V floor so white paint still passes when partly in shadow; the low
# saturation ceiling keeps coloured regions (sky, grass) out.
WHITE_LOWER = np.array([0, 0, 110])
WHITE_UPPER = np.array([179, 45, 255])
YELLOW_LOWER = np.array([15, 80, 120])
YELLOW_UPPER = np.array([35, 255, 255])

BLUR_KERNEL = (5, 5)
BLUR_SIGMA = 0

CANNY_LOW = 50
CANNY_HIGH = 150

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# --------------------------------------------------------------------------
# Pipeline stages
# --------------------------------------------------------------------------
def load_image(path):
    """Step 1: load a road image as a BGR array."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def hsv_lane_mask(bgr):
    """Step 2: isolate white and yellow lane paint in HSV space.

    HSV separates colour (H) from brightness (V), so the thresholds hold up
    better under shadows and lighting changes than raw BGR thresholds.
    Returns the binary colour mask and the image with the mask applied.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, WHITE_LOWER, WHITE_UPPER)
    yellow = cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER)
    mask = cv2.bitwise_or(white, yellow)
    filtered = cv2.bitwise_and(bgr, bgr, mask=mask)
    return mask, filtered


def gaussian_blur(img):
    """Step 3: Gaussian blur to reduce noise."""
    return cv2.GaussianBlur(img, BLUR_KERNEL, BLUR_SIGMA)


def canny_edges(img):
    """Step 4: Canny edge detection (expects/produces single-channel)."""
    return cv2.Canny(img, CANNY_LOW, CANNY_HIGH)


def region_of_interest(img):
    """Step 5: keep only a trapezoid covering the road ahead of the car.

    The polygon is defined as fractions of the image size so it scales to
    any resolution. Tweak the fractions for different camera mounts.
    """
    h, w = img.shape[:2]
    polygon = np.array([[
        (int(0.05 * w), h),            # bottom-left
        (int(0.42 * w), int(0.60 * h)),  # top-left
        (int(0.58 * w), int(0.60 * h)),  # top-right
        (int(0.95 * w), h),            # bottom-right
    ]], dtype=np.int32)
    roi = np.zeros_like(img)
    cv2.fillPoly(roi, polygon, 255)
    return cv2.bitwise_and(img, roi), polygon


def process(bgr):
    """Run the full pipeline and return every intermediate stage."""
    color_mask, filtered = hsv_lane_mask(bgr)
    gray = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
    blurred = gaussian_blur(gray)
    edges = canny_edges(blurred)
    lanes, polygon = region_of_interest(edges)

    # Overlay the extracted lane edges (red) and the ROI outline (green).
    overlay = bgr.copy()
    overlay[lanes > 0] = (0, 0, 255)
    cv2.polylines(overlay, polygon, True, (0, 255, 0), 2)

    return {
        "1_original": bgr,
        "2_hsv_mask": color_mask,
        "3_blurred": blurred,
        "4_canny": edges,
        "5_roi_lanes": lanes,
        "6_overlay": overlay,
    }


# --------------------------------------------------------------------------
# I/O helpers
# --------------------------------------------------------------------------
def make_summary(stages):
    """Stack the stages into a 2x3 labelled grid for easy visual checking."""
    tiles = []
    for name, img in stages.items():
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        tile = img.copy()
        label = name.split("_", 1)[1].replace("_", " ")
        cv2.rectangle(tile, (0, 0), (190, 28), (0, 0, 0), -1)
        cv2.putText(tile, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    top = np.hstack(tiles[:3])
    bottom = np.hstack(tiles[3:])
    return np.vstack([top, bottom])


def collect_inputs(target):
    target = Path(target)
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(p for p in target.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    raise FileNotFoundError(f"No such file or directory: {target}")


def main():
    parser = argparse.ArgumentParser(description="Classical lane line extractor")
    parser.add_argument("input", nargs="?", default="images",
                        help="image file or folder (default: images/)")
    parser.add_argument("-o", "--output", default="results",
                        help="output folder (default: results/)")
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = collect_inputs(args.input)
    if not paths:
        sys.exit(f"No images found in {args.input}")

    for path in paths:
        stages = process(load_image(path))
        stem = path.stem
        cv2.imwrite(str(out_dir / f"{stem}_lanes.jpg"), stages["6_overlay"])
        cv2.imwrite(str(out_dir / f"{stem}_summary.jpg"), make_summary(stages))
        print(f"processed {path.name} -> {out_dir}/{stem}_summary.jpg")


if __name__ == "__main__":
    main()
