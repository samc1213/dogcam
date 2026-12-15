"""Record a cam while my dog is on it, then save an MP4 clip."""
from __future__ import annotations

import io
import logging
import math
import tempfile
import threading
import time
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PIL import Image

from . import janitor
from .config import Cam, Encode
from .grab import Stream
from .pipeline import Pipeline, jpeg

log = logging.getLogger(__name__)


def motion_between(a: Image.Image, box_a, b: Image.Image, box_b) -> float:
    """0..1: how much the dog moved between two checks.

    The larger of: box displacement relative to the dog's size, and pixel
    change inside the union of both boxes (catches play in place).
    """
    ca = ((box_a[0] + box_a[2]) / 2, (box_a[1] + box_a[3]) / 2)
    cb = ((box_b[0] + box_b[2]) / 2, (box_b[1] + box_b[3]) / 2)
    size = math.sqrt(((box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
                      + (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])) / 2) or 1
    disp = math.dist(ca, cb) / size
    u = (min(box_a[0], box_b[0]), min(box_a[1], box_b[1]),
         max(box_a[2], box_b[2]), max(box_a[3], box_b[3]))
    pa = np.asarray(a.crop(u).convert("L").resize((64, 64)), dtype=np.float32)
    pb = np.asarray(b.crop(u).convert("L").resize((64, 64)), dtype=np.float32)
    pix = float(np.abs(pa - pb).mean() / 255)
    return min(1.0, max(disp, 4 * pix))


ENCODERS = {"h264": "libx264", "hevc": "libx265", "av1": "libsvtav1"}
TB = Fraction(1, 90000)  # MPEG-TS clock


def _packets(chunks: list[bytes]):
    """Video packets of all segments with continuous, increasing timestamps.

    Each segment is demuxed on its own and shifted to follow the previous one,
    so a stream restart (timestamps jumping back to 0) or a skipped segment
    cannot break the output. Yields (input_stream, packet), packet in 1/90000.
    """
    next_dts, step = 0, 9000
    for data in chunks:
        try:
            c = av.open(io.BytesIO(data), format="mpegts")
        except av.error.FFmpegError:
            continue
        with c:
            st = c.streams.video[0]
            pk = [p for p in c.demux(st) if p.dts is not None and p.pts is not None]
            if not pk:
                continue
            gaps = sorted(b.dts - a.dts for a, b in zip(pk, pk[1:]) if b.dts > a.dts)
            if gaps:
                step = gaps[len(gaps) // 2]
            off = next_dts - pk[0].dts
            last = None
            for p in pk:
                d = p.dts + off
                if last is not None and d <= last:
                    d = last + 1
                p.pts, p.dts = p.pts + (d - p.dts), d
                p.time_base = TB
                last = d
                yield st, p
            next_dts = last + step


def encode(chunks: list[bytes], out: Path, enc: Encode) -> float:
    """Write the segments as an MP4 per the encode policy; returns seconds."""
    if enc.codec == "copy":
        return remux(chunks, out)
    if enc.codec not in ENCODERS:
        raise ValueError(f"unknown codec {enc.codec!r}")
    dec = av.CodecContext.create("h264", "r")
    dec.thread_type = "AUTO"
    with av.open(str(out), "w", format="mp4", options={"movflags": "+faststart"}) as dst:
        ost = None
        first = last = None
        for ist, pkt in _packets(chunks):
            for frame in dec.decode(pkt):
                if frame.pts is None:
                    continue
                if ost is None:
                    w, h = frame.width, frame.height
                    if enc.max_height and h > enc.max_height:
                        w, h = round(w * enc.max_height / h / 2) * 2, enc.max_height
                    opts = {"crf": str(enc.crf), "preset": enc.preset}
                    if enc.codec == "hevc":
                        opts["x265-params"] = "log-level=error"
                    ost = dst.add_stream(ENCODERS[enc.codec], rate=10, options=opts)
                    ost.width, ost.height, ost.pix_fmt = w, h, "yuv420p"
                    ost.codec_context.time_base = TB
                    ost.time_base = TB
                    ost.codec_context.thread_count = enc.threads
                    if enc.codec == "hevc":
                        ost.codec_context.codec_tag = "hvc1"  # lets Safari play it
                    first = frame.pts
                if last is not None and frame.pts <= last:
                    continue
                last = frame.pts
                f = frame.reformat(width=ost.width, height=ost.height, format="yuv420p")
                f.pts, f.time_base = frame.pts - first, TB
                for p in ost.encode(f):
                    dst.mux(p)
        if ost is None:
            return 0.0
        for p in ost.encode():
            dst.mux(p)
    return float((last - first) * TB)


def remux(chunks: list[bytes], out: Path) -> float:
    """Join .ts segments into a browser-playable MP4 without re-encoding."""
    with av.open(str(out), "w", format="mp4", options={"movflags": "+faststart"}) as dst:
        ost = None
        first = last = None
        for ist, pkt in _packets(chunks):
            if ost is None:
                if not pkt.is_keyframe:
                    continue
                ost = dst.add_stream_from_template(ist)
                first = pkt.dts
            pkt.dts -= first
            pkt.pts -= first
            last = pkt.pts
            pkt.stream = ost
            dst.mux(pkt)
    return float(last * TB) if ost is not None else 0.0


class Recorder(threading.Thread):
    """Turns a running Stream into a clip. Owns the stream and stops it."""

    def __init__(self, pipe: Pipeline, cam: Cam, stream: Stream, on_done=None):
        super().__init__(name=f"rec-{cam.slug}", daemon=True)
        self.pipe, self.cam, self.stream, self.on_done = pipe, cam, stream, on_done
        self.stop_flag = threading.Event()
        self.cooldown = 0.0  # how long to leave this cam alone afterwards

    def run(self):
        try:
            self._run()
        except Exception:
            log.exception("%s: recording failed", self.cam.name)
        finally:
            self.stream.stop()
            if self.on_done:
                self.on_done(self.cam, self.cooldown)

    def _run(self):
        pipe, cam, rc = self.pipe, self.cam, self.pipe.cfg.record
        store = pipe.store
        t0 = time.time()
        clip_id = store.start_clip(cam.name, t0)
        log.info("%s: recording (clip %s)", cam.name, clip_id)
        chunks: list[bytes] = []
        seconds = 0.0
        last_seen = last_moving = t0
        best, best_img = 0.0, None
        prev = None  # (img, box) of the last confident sighting
        motions: list[float] = []
        unchecked = 0  # segments since the last check
        still = False
        while not self.stop_flag.is_set():
            new = self.stream.drain()
            if new and not chunks:
                last_seen = last_moving = time.time()  # warm-up doesn't count
            for f in new:
                if seconds >= rc.max_clip_seconds:
                    break
                chunks.append(f.data)
                seconds += f.duration
                unchecked += 1
            if new and unchecked >= rc.check_every_segments:
                # Only the newest: checks can be slower than the stream.
                unchecked = 0
                img = new[-1].img
                found = pipe.analyze(cam, img, time.time(), clip_id)
                thr = pipe.threshold
                hits = [f for f in found if thr is not None and f.score is not None and f.score >= thr]
                if hits:
                    now = time.time()  # after the check, so a slow one can't use up the post-roll
                    top = max(hits, key=lambda f: f.score)
                    last_seen = now
                    if top.score > best:
                        best, best_img = top.score, img
                    if prev is not None:
                        m = motion_between(prev[0], prev[1], img, top.box)
                        motions.append(m)
                        if m >= rc.still_motion:
                            last_moving = now
                    else:
                        last_moving = now
                    prev = (img, top.box)
            now = time.time()
            patience = rc.post_roll_seconds if chunks else pipe.cfg.poll.warmup_timeout_seconds
            if now - last_seen > patience or seconds >= rc.max_clip_seconds:
                break
            if chunks and rc.stop_when_still_seconds and now - last_moving > rc.stop_when_still_seconds:
                log.info("%s: dog is still, ending clip", cam.name)
                still = True
                break
            self.stop_flag.wait(0.5)
        self.stream.stop()
        if self._finish(clip_id, t0, chunks, seconds, best, best_img, motions):
            self.cooldown = rc.still_cooldown_seconds if still else rc.cooldown_seconds

    def _finish(self, clip_id, t0, chunks, seconds, best, best_img, motions) -> bool:
        """Save or drop the clip; returns whether it was saved."""
        pipe, cam, store = self.pipe, self.cam, self.pipe.store
        rc, pol = pipe.cfg.record, pipe.cfg.storage.clips
        motion = float(np.percentile(motions, 75)) if motions else 0.0
        if best_img is None:
            store.finish_clip(clip_id, None, None, None, None, time.time(), None)
            log.info("%s: dog not confirmed after the trigger (%.0fs), dropped", cam.name, seconds)
            return False
        if seconds < rc.min_clip_seconds:
            store.finish_clip(clip_id, None, None, None, None, time.time(), None)
            log.info("%s: clip too short (%.0fs), dropped", cam.name, seconds)
            return False
        stamp = datetime.fromtimestamp(t0).strftime("%Y-%m-%d/%H%M%S") + f"_{clip_id}"
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False, dir=store.dir) as f:
            tmp = Path(f.name)
        try:
            dur = encode(chunks, tmp, pipe.cfg.record.encode)
            row = {"t_start": t0, "t_end": t0 + dur, "motion": motion, "best_score": best}
            if pol.interest.min_to_keep and janitor.interest(row, pol.interest, t0) < pol.interest.min_to_keep:
                store.finish_clip(clip_id, None, None, None, None, time.time(), None)
                log.info("%s: clip below min interest, dropped", cam.name)
                return False
            store.finish_clip(clip_id, f"clips/{stamp}_{cam.slug}.mp4", tmp,
                              f"thumbs/{stamp}_{cam.slug}.jpg", jpeg(best_img, 80, 640),
                              t0 + dur, best, motion)
            log.info("%s: saved %.0fs clip, motion %.2f, score %.2f", cam.name, dur, motion, best)
            return True
        finally:
            tmp.unlink(missing_ok=True)
