"""Detect -> embed -> score -> store, shared by polling and recording."""
from __future__ import annotations

import io
import threading
import time
from dataclasses import dataclass
from datetime import datetime

from PIL import Image

from . import identify
from .config import Cam, Config
from .detect import DogDetector
from .embed import Embedder
from .grab import HlsClient
from .store import Store


@dataclass
class Found:
    crop_id: int
    box: tuple[int, int, int, int]
    score: float | None


def jpeg(img: Image.Image, quality: int = 90, max_side: int | None = None) -> bytes:
    if max_side and max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side))
    b = io.BytesIO()
    img.convert("RGB").save(b, "JPEG", quality=quality)
    return b.getvalue()


class Pipeline:
    def __init__(self, cfg: Config, store: Store):
        self.cfg = cfg
        self.store = store
        self.hls = HlsClient(cfg.source, cfg.poll)
        self.detector = DogDetector(cfg.detector)
        self.embedder = Embedder(cfg.identify.embed_model)
        self.model: identify.Model | None = identify.load(store)
        # Ultralytics and torch models are not safe to call from several threads at once.
        self.infer_lock = threading.Lock()

    @property
    def threshold(self) -> float | None:
        m = self.model
        return m.threshold if m and m.can_trigger else None

    def reload_model(self) -> bool:
        row = self.store.active_model()
        if row and (self.model is None or row["version"] != self.model.version):
            self.model = identify.load(self.store)
            return True
        return False

    def analyze(self, cam: Cam, img: Image.Image, t: float,
                clip_id: int | None = None) -> list[Found]:
        with self.infer_lock:
            dets = self.detector(img)
            crops = [self.detector.crop(img, d.box) for d in dets]
            embs = self.embedder(crops) if crops else None
        scores = self.model.score(embs) if (self.model and embs is not None) else [None] * len(dets)

        stamp = datetime.fromtimestamp(t).strftime("%Y-%m-%d/%H%M%S") + f"{int(t * 1000) % 1000:03d}"
        # The frame key groups crops of one moment (for frame negatives) even
        # when the frame image itself is not saved.
        fp = self.cfg.storage.frames
        frame_key = f"frames/{stamp}_{cam.slug}.jpg" if dets else None
        if dets and fp.save:
            self.store.add_frame(frame_key, t, cam.name, jpeg(img, fp.quality, fp.max_side))
        out = []
        for i, (d, c) in enumerate(zip(dets, crops)):
            s = None if scores[i] is None else float(scores[i])
            cid = self.store.add_crop(f"crops/{stamp}_{cam.slug}_{i:02d}.jpg", t, cam.name,
                                      frame_key, d.box, d.conf, jpeg(c, self.cfg.storage.crop_quality),
                                      embs[i], s, clip_id)
            out.append(Found(cid, d.box, s))
        if clip_id is None:
            best = max((f.score for f in out if f.score is not None), default=None)
            self.store.add_sighting(t, cam.name, len(out), best, frame_key)
        return out

    def now(self) -> float:
        return time.time()
