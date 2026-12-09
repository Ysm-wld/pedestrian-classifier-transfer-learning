from pathlib import Path

import numpy as np
import pytest

from pnplo.data import Box, clip_box, load_split, parse_annotation

XML = """<annotation><filename>{name}.jpg</filename>
<size><width>{w}</width><height>{h}</height><depth>3</depth></size>
{objects}</annotation>"""
OBJ = """<object><name>{cls}</name><bndbox><xmin>{x0}</xmin><ymin>{y0}</ymin>
<xmax>{x1}</xmax><ymax>{y1}</ymax></bndbox></object>"""


def _write(ann_dir: Path, name: str, objects: list[tuple], w=64, h=48) -> None:
    objs = "".join(OBJ.format(cls=c, x0=a, y0=b, x1=d, y1=e) for c, a, b, d, e in objects)
    (ann_dir / f"{name}.xml").write_text(XML.format(name=name, w=w, h=h, objects=objs))


def test_parse_annotation_maps_classes(tmp_path):
    _write(tmp_path, "img", [("person", 1, 2, 30, 40), ("person-like", 5, 5, 20, 20)])
    boxes, size = parse_annotation(tmp_path / "img.xml")
    assert size == (64, 48)
    assert [b.label for b in boxes] == [1, 0]
    assert (boxes[0].xmin, boxes[0].ymax) == (1, 40)


def test_parse_annotation_rejects_unknown_class(tmp_path):
    _write(tmp_path, "img", [("car", 1, 2, 30, 40)])
    with pytest.raises(ValueError, match="unknown class"):
        parse_annotation(tmp_path / "img.xml")


def test_clip_box_clips_and_drops_degenerate():
    b = clip_box(Box("i", 1, -5, -5, 200, 30), width=64, height=48)
    assert (b.xmin, b.ymin, b.xmax, b.ymax) == (0, 0, 64, 30)
    assert clip_box(Box("i", 1, 10, 10, 12, 40), 64, 48) is None  # 2 px wide


def test_load_split_crops_every_box(tmp_path):
    cv2 = pytest.importorskip("cv2")
    base = tmp_path / "Test" / "Test"
    (base / "JPEGImages").mkdir(parents=True)
    (base / "Annotations").mkdir()
    img = np.zeros((48, 64, 3), np.uint8)
    img[:, :32] = (0, 0, 255)  # red in BGR on the left half
    cv2.imwrite(str(base / "JPEGImages" / "a.jpg"), img)
    _write(base / "Annotations", "a", [("person", 0, 0, 30, 48), ("person-like", 34, 0, 64, 48)])
    cs = load_split(tmp_path, "Test", size=16)
    assert cs.x.shape == (2, 16, 16, 3) and cs.x.dtype == np.uint8
    assert cs.y.tolist() == [1, 0]
    assert cs.x[0, ..., 0].mean() > 200  # converted to RGB: red channel first
    assert cs.x[1].mean() < 30
