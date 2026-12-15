"""HLS client for idogcam-style camera servers."""
from __future__ import annotations

import io
import logging
import queue
import threading
import time
from dataclasses import dataclass
from urllib.parse import urljoin

import av
import requests
from PIL import Image

from .config import Cam, CamSource, Poll

log = logging.getLogger(__name__)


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


@dataclass
class Footage:
    data: bytes
    duration: float
    img: Image.Image  # first frame


class Stream(threading.Thread):
    """Downloads a cam continuously, queueing its real (non-'Loading') segments.

    It has its own thread because the server lists only the last few segments
    (about 9 s) and shuts a stream down soon after the requests stop. Running
    the models on a frame can take that long, so downloading must not wait.
    """

    def __init__(self, hls: HlsClient, cam: Cam, poll_seconds: float = 1.5):
        super().__init__(name=f"stream-{cam.slug}", daemon=True)
        self.hls, self.cam, self.poll_seconds = hls, cam, poll_seconds
        self.queue: queue.SimpleQueue[Footage] = queue.SimpleQueue()
        self._stop_flag = threading.Event()
        self._seen: set[str] = set()
        self._last: str | None = None

    def stop(self):
        self._stop_flag.set()

    def drain(self) -> list[Footage]:
        out = []
        while True:
            try:
                out.append(self.queue.get_nowait())
            except queue.Empty:
                return out

    def run(self):
        while not self._stop_flag.is_set():
            try:
                self.step()
            except Exception as e:  # noqa: BLE001
                log.warning("%s: stream: %s", self.cam.name, type(e).__name__)
            self._stop_flag.wait(self.poll_seconds)

    def step(self):
        segs = self.hls.playlist(self.cam)
        urls = [s.url for s in segs]
        if urls and self._last not in urls and urls[-1] in self._seen:
            self._seen.clear()  # the stream restarted and is reusing its URLs
        for seg in segs:
            if self._stop_flag.is_set():
                return
            if seg.url in self._seen:
                continue
            self._seen.add(seg.url)
            self._last = seg.url
            f = self._footage(seg)
            if f is not None:
                self.queue.put(f)

    def _footage(self, seg: Segment) -> Footage | None:
        for attempt in (1, 2):
            try:
                data = self.hls.fetch(seg)
                break
            except requests.RequestException as e:
                # Not the message: it contains the URL, and so the auth value.
                if attempt == 2:
                    log.warning("%s: skipped a segment: %s", self.cam.name, type(e).__name__)
                    return None
        try:
            frames = decode_frames(data)
        except av.error.FFmpegError:
            return None
        if not frames or is_placeholder(frames[0]):
            return None
        return Footage(data, seg.duration, frames[0])
