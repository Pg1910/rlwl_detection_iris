"""
Convert SAM3 masks into YOLO-seg label lines.

YOLO-seg label format (one line per object):
  <class_id> x1 y1 x2 y2 ... xn yn      (coordinates normalised to 0..1)

The class_id is the index of the class in classes.json (railway track = 0, road = 1, ...).

`mask_to_yolo_lines` is the core. How you read your SAM3 output (PNG masks, .npy,
RLE in JSON, ...) depends on how you saved it, so the loader is not written yet.
"""
import cv2
import numpy as np


def mask_to_yolo_lines(mask: np.ndarray, class_id: int, min_area: int = 30, epsilon: float = 0.0015):
    """mask: HxW bool/uint8 binary mask for ONE object (or one class). Returns a list of label lines."""
    m = (mask > 0).astype(np.uint8)
    h, w = m.shape[:2]
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        # simplify the polygon a little so label files stay small
        c = cv2.approxPolyDP(c, epsilon * cv2.arcLength(c, True), True)
        if len(c) < 3:
            continue
        pts = c.reshape(-1, 2).astype(np.float32)
        pts[:, 0] /= w
        pts[:, 1] /= h
        pts = np.clip(pts, 0, 1)
        lines.append(f"{class_id} " + " ".join(f"{v:.5f}" for v in pts.reshape(-1)))
    return lines


def write_label(path, lines):
    with open(path, "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
