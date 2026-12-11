# Project 2: Lane Extractor

A classical computer-vision pipeline that finds lane lines in a static road image using OpenCV. No machine learning, just colour filtering, edge detection, and geometry.

![Pipeline summary](results/road_summary.jpg)

*Top row: original, HSV colour mask, blurred. Bottom row: Canny edges, ROI-masked lanes, final overlay.*

## How it works

The script runs each image through five stages:

1. **Load**: read the road image with OpenCV.
2. **HSV colour filtering**: keep only white and yellow lane paint. HSV separates colour from brightness, so the thresholds hold up better in shadows than raw BGR values.
3. **Gaussian blur**: suppress noise before edge detection.
4. **Canny edge detection**: find the boundaries of the lane paint.
5. **ROI masking**: keep only a trapezoid covering the road ahead of the car, so buildings and sky are ignored.

The final overlay draws the extracted lane edges in red and the ROI outline in green on top of the original image.

## Requirements

- Python 3.8+
- OpenCV
- NumPy

```bash
pip install opencv-python numpy
```

## Usage

Run the script on a single image:

```bash
python Project-2--Lane-Extractor.py road.jpeg
```

On Windows you can also use the `py` launcher:

```bash
py Project-2--Lane-Extractor.py road.jpeg
```

Other options:

```bash
# Process every image in a folder
python Project-2--Lane-Extractor.py path/to/folder

# Choose a custom output folder
python Project-2--Lane-Extractor.py road.jpeg -o my_results
```

With no arguments, the script looks for an `images/` folder. Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`.

> **Note:** filenames must match exactly, including the extension. `road.jpeg` and `road.jpg` are different files.

## Output

For each input image, two files are written to `results/` (or your `-o` folder):

| File | Description |
| --- | --- |
| `<name>_lanes.jpg` | Original image with detected lane edges (red) and the ROI outline (green) |
| `<name>_summary.jpg` | 2x3 grid showing every pipeline stage, useful for debugging |

## Project structure

```
Project-2--Lane-Extractor/
├── Project-2--Lane-Extractor.py   # the pipeline
├── road.jpeg                      # sample real road image
├── road_synthetic.jpg             # sample synthetic road image
└── results/                       # generated output
```

## Tuning

All tunable parameters sit at the top of the script:

| Parameter | What it controls |
| --- | --- |
| `WHITE_LOWER` / `WHITE_UPPER` | HSV range for white paint. Raise the V floor (the last value of `WHITE_LOWER`) if buildings or sky leak into the mask |
| `YELLOW_LOWER` / `YELLOW_UPPER` | HSV range for yellow paint |
| `BLUR_KERNEL` | Gaussian blur size. Larger means smoother but softer edges |
| `CANNY_LOW` / `CANNY_HIGH` | Canny edge thresholds |
| ROI polygon | Defined as fractions of image size in `region_of_interest()`. Adjust for different camera mounts |

## Limitations

- Works on single static images, not video.
- The ROI is a fixed trapezoid, so it assumes the camera is mounted facing straight down the road.
- Fixed colour thresholds can pick up bright, low-saturation areas like white buildings or overcast sky. Tighten the HSV ranges or the ROI for busy scenes.
- Output is edge pixels, not fitted lane lines. A natural next step is adding a Hough transform to turn the edges into straight lane lines.

## License

Add a license of your choice (for example MIT) before sharing publicly.
