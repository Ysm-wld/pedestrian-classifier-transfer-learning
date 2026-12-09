"""PnPLO data: parse VOC annotations, crop objects, cache fixed-size crops per split.

The dataset ships as Train/Val/Test folders of images with PASCAL-VOC XML annotations. Each
annotated object becomes one crop. The class mapping is fixed (person = 1, person-like = 0) so
every split is encoded the same way.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLASSES = ("person-like", "person")  # index = label; "person" is the positive class
SPLITS = ("Train", "Val", "Test")
MIN_SIDE = 8  # boxes narrower or shorter than this (in pixels, after clipping) are dropped


@dataclass(frozen=True)
class Box:
    image: str  # file stem, e.g. "image (101)"
    label: int
    xmin: int
    ymin: int
    xmax: int
    ymax: int


def parse_annotation(xml_path: Path) -> tuple[list[Box], tuple[int, int] | None]:
    """Boxes in one VOC XML file, plus the (width, height) it declares, if any."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    wh = None
    if size is not None and size.findtext("width") and size.findtext("height"):
        wh = (int(float(size.findtext("width"))), int(float(size.findtext("height"))))
    boxes = []
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip()
        if name not in CLASSES:
            raise ValueError(f"{xml_path.name}: unknown class {name!r}")
        bb = obj.find("bndbox")
        coords = [int(round(float(bb.findtext(k)))) for k in ("xmin", "ymin", "xmax", "ymax")]
        boxes.append(Box(xml_path.stem, CLASSES.index(name), *coords))
    return boxes, wh


def clip_box(box: Box, width: int, height: int) -> Box | None:
    """Clip to the image; None if what remains is smaller than MIN_SIDE on either side."""
    x0, y0 = max(0, box.xmin), max(0, box.ymin)
    x1, y1 = min(width, box.xmax), min(height, box.ymax)
    if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
        return None
    return Box(box.image, box.label, x0, y0, x1, y1)


def split_dirs(root: Path, split: str) -> tuple[Path, Path]:
    """Images and annotations folders of a split (the Kaggle archive nests them twice)."""
    base = root / split / split
    if not base.exists():
        base = root / split
    return base / "JPEGImages", base / "Annotations"


@dataclass
class CropSet:
    x: np.ndarray  # (n, size, size, 3) uint8 RGB
    y: np.ndarray  # (n,) int64
    image: np.ndarray  # (n,) source image stem, for error analysis
    dropped: int  # boxes dropped as degenerate


def load_split(root: Path, split: str, size: int) -> CropSet:
    import cv2

    img_dir, ann_dir = split_dirs(root, split)
    xs, ys, names, dropped = [], [], [], 0
    for xml_path in sorted(ann_dir.glob("*.xml")):
        boxes, _ = parse_annotation(xml_path)
        img_path = img_dir / f"{xml_path.stem}.jpg"
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        for b in boxes:
            c = clip_box(b, w, h)
            if c is None:
                dropped += 1
                continue
            crop = img[c.ymin : c.ymax, c.xmin : c.xmax]
            xs.append(cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA))
            ys.append(c.label)
            names.append(c.image)
    return CropSet(np.stack(xs), np.asarray(ys, dtype=np.int64), np.asarray(names), dropped)


def load_cached(root: Path, split: str, size: int, cache_dir: Path) -> CropSet:
    cache = cache_dir / f"{split.lower()}_{size}.npz"
    if cache.exists():
        z = np.load(cache)
        return CropSet(z["x"], z["y"], z["image"], int(z["dropped"]))
    cs = load_split(root, split, size)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, x=cs.x, y=cs.y, image=cs.image, dropped=cs.dropped)
    return cs
