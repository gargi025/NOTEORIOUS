"""PaddleOCR text-region detection."""

from __future__ import annotations

import logging
from typing import Union

import numpy as np

log = logging.getLogger(__name__)

Box = tuple[int, int, int, int]


def polygons_to_boxes(polys) -> list[Box]:
    boxes = []
    for poly in polys:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        boxes.append((int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))))
    return boxes


def sort_reading_order(boxes: list[Box]) -> list[Box]:
    """
    Group boxes into rows (vertical overlap > 50% of the smaller box) and
    sort rows top-to-bottom, boxes within a row left-to-right. Sorting by
    (y1, x1) alone breaks when two words on one line start a few pixels
    apart vertically.
    """

    rows: list[list[Box]] = []
    for box in sorted(boxes, key=lambda b: (b[1] + b[3]) / 2):
        placed = False
        for row in rows:
            ref = row[0]
            overlap = min(box[3], ref[3]) - max(box[1], ref[1])
            smaller = min(box[3] - box[1], ref[3] - ref[1]) or 1
            if overlap / smaller > 0.5:
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])

    ordered = []
    for row in sorted(rows, key=lambda r: min(b[1] for b in r)):
        ordered.extend(sorted(row, key=lambda b: b[0]))
    return ordered


class TextLineDetector:

    def __init__(self):
        from paddleocr import TextDetection

        log.info("Loading PaddleOCR text detector...")
        try:
            # Matches the call that worked on the team's PaddleOCR version.
            self.model = TextDetection(engine="paddle")
        except TypeError:
            # PaddleOCR versions without the `engine` argument.
            self.model = TextDetection()

    def detect(self, image: Union[str, np.ndarray]) -> list[Box]:
        output = self.model.predict(image)

        boxes: list[Box] = []
        for result in output:
            polys = result.json["res"]["dt_polys"]
            boxes.extend(polygons_to_boxes(polys))

        boxes = sort_reading_order(boxes)
        log.debug("Detected boxes: %s", boxes)
        return boxes
