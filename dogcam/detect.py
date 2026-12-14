"""Off-the-shelf dog detection (COCO-pretrained YOLO, class 16 = dog)."""
from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from .config import Detector as DetectorCfg

DOG = 16


@dataclass
class Det:
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in full-frame pixels
    conf: float


class DogDetector:
    def __init__(self, cfg: DetectorCfg):
        from ultralytics import YOLO  # heavy import; keep the web process light
        self.cfg = cfg
        self.model = YOLO(cfg.weights)

    def __call__(self, img: Image.Image) -> list[Det]:
        r = self.model.predict(img, classes=[DOG], conf=self.cfg.conf,
                               imgsz=self.cfg.imgsz, verbose=False)[0]
        return [Det(tuple(int(v) for v in b.xyxy[0].tolist()), float(b.conf))
                for b in r.boxes]

    def crop(self, img: Image.Image, box) -> Image.Image:
        return crop(img, box, self.cfg.crop_padding)


def crop(img: Image.Image, box, pad: float = 0.15) -> Image.Image:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return img.crop((max(0, x1 - pad * w), max(0, y1 - pad * h),
                     min(img.width, x2 + pad * w), min(img.height, y2 + pad * h)))
