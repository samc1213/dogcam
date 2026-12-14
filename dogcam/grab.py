"""HLS client for idogcam-style camera servers."""
from __future__ import annotations

import io
import time
from dataclasses import dataclass
from urllib.parse import urljoin

import av
import requests
from PIL import Image

from .config import Cam, CamSource, Poll


@dataclass
class Segment:
    url: str
    duration: float


def decode_frames(ts: bytes, every_n: int = 0) -> list[Image.Image]:
    """Frames from a .ts segment: only the first if every_n=0, else every n-th."""
    out = []
    with av.open(io.BytesIO(ts), format="mpegts") as c:
        for i, f in enumerate(c.decode(video=0)):
            if every_n == 0:
                return [f.to_image()]
            if i % every_n == 0:
                out.append(f.to_image())
    return out


def is_placeholder(img: Image.Image) -> bool:
    """The server serves a black 'Loading' card while a cold stream starts."""
    g = img.convert("L").resize((64, 36))
    return sum(1 for p in g.getdata() if p < 20) / (64 * 36) > 0.85


class HlsClient:
    def __init__(self, src: CamSource, poll: Poll):
        self.src = src
        self.poll = poll
        self.http = requests.Session()
        self.http.headers["User-Agent"] = "Mozilla/5.0 (dogcam)"

    def playlist(self, cam: Cam) -> list[Segment]:
        url = self.src.playlist_url(cam)
        r = self.http.get(url, timeout=self.poll.request_timeout_seconds)
        r.raise_for_status()
        segs, dur = [], 3.0
        for ln in r.text.splitlines():
            if ln.startswith("#EXTINF:"):
                dur = float(ln[8:].split(",")[0])
            elif ln and not ln.startswith("#"):
                segs.append(Segment(urljoin(url, ln), dur))
        return segs

    def fetch(self, seg: Segment) -> bytes:
        r = self.http.get(seg.url, timeout=self.poll.request_timeout_seconds)
        r.raise_for_status()
        return r.content

    def snapshot(self, cam: Cam) -> Image.Image:
        """First frame of the newest real segment, waiting out the warm-up card."""
        deadline = time.monotonic() + self.poll.warmup_timeout_seconds
        while True:
            segs = self.playlist(cam)
            if not segs:
                raise RuntimeError(f"{cam.name}: empty playlist")
            frames = decode_frames(self.fetch(segs[-1]))
            if frames and not is_placeholder(frames[0]):
                return frames[0]
            if time.monotonic() > deadline:
                raise TimeoutError(f"{cam.name}: still 'Loading' after warm-up")
            time.sleep(3)
