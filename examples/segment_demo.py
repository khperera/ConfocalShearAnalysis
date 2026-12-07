"""Run the existing 2D processing path on a synthetic image; no GUI required."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from src.core.holder import ImageHolder
from src.core.segmentor import ImageSegment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo-output"))
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Choose a new or empty output directory.")
    image = np.full((256, 256, 3), 20, dtype=np.uint8)
    for center, radius in [((60, 65), 22), ((170, 65), 30), ((105, 165), 26), ((205, 190), 18)]:
        cv2.circle(image, center, radius, (50, 210, 90), -1)
    stored = ImageHolder(img=image.copy())
    segmentor = ImageSegment(config_file_path=str(ROOT / "config/demo.json"))
    segmentor.apply_segmentation(stored)
    processed = stored.return_image()
    if processed.shape != image.shape[:2] or set(np.unique(processed)) != {0, 255}:
        raise RuntimeError("Expected a two-valued 2D threshold output.")
    output.mkdir(parents=True, exist_ok=True)
    for name, array in [("input.png", image), ("processed.png", processed)]:
        if not cv2.imwrite(str(output / name), array):
            raise OSError("Could not save " + name)
    summary = {"input": "synthetic bright disks", "shape": list(processed.shape),
               "values": [int(v) for v in np.unique(processed)],
               "method": "existing ImageSegment adaptive-threshold path",
               "scope": "Execution example, not detection-accuracy validation"}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
