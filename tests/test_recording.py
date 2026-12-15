"""Streaming and recording, against a fake camera server."""
import threading
import time
from types import SimpleNamespace

import pytest
import requests
from PIL import Image

from dogcam import config, grab, recorder, worker
from dogcam.grab import Footage, Segment, Stream
from dogcam.pipeline import Found
from dogcam.store import Store

CAM = config.Cam(name="Room 1", camera_num=1, viewer_id=1)
REAL = Image.new("RGB", (64, 36), (120, 120, 120))
CARD = Image.new("RGB", (64, 36))


class FakeHls:
    def __init__(self, playlists, bad=()):
        self.playlists, self.bad, self.fetches = list(playlists), dict(bad), []

    def playlist(self, cam):
        return [Segment(u, 3.0) for u in self.playlists.pop(0)]

    def fetch(self, seg):
        self.fetches.append(seg.url)
        if self.bad.get(seg.url, 0) > 0:
            self.bad[seg.url] -= 1
            raise requests.HTTPError("500")
        return seg.url.encode()


@pytest.fixture(autouse=True)
def fake_decode(monkeypatch):
    monkeypatch.setattr(grab, "decode_frames", lambda d: [CARD if d.startswith(b"card") else REAL])


def collect(hls, steps):
    s = Stream(hls, CAM)
    for _ in range(steps):
        s.step()
    return [f.data.decode() for f in s.drain()]


def test_stream_drops_loading_card_and_repeats():
    assert collect(FakeHls([["card0", "card1"], ["card1", "s2"], ["s2", "s3"]]), 3) == ["s2", "s3"]


def test_stream_retries_then_skips_a_bad_segment():
    hls = FakeHls([["s0", "s1", "s2"]], bad={"s0": 1, "s1": 2})
    assert collect(hls, 1) == ["s0", "s2"]


def test_stream_restart_reuses_urls():
    assert collect(FakeHls([["s0", "s1"], ["s2", "s3"], ["s0", "s1"]]), 3) == ["s0", "s1", "s2", "s3", "s0", "s1"]


def fake_pipe(tmp_path, scores, **record):
    cfg = config.load("does-not-exist.yaml", {})
    for k, v in record.items():
        setattr(cfg.record, k, v)
    it = iter(scores)
    return SimpleNamespace(cfg=cfg, store=Store(tmp_path), threshold=0.5, hls=None,
                           analyze=lambda *a: [Found(1, (0, 0, 10, 10), next(it, 0.0))])


class FakeStream:
    def __init__(self, batches):
        self.batches, self.stopped = list(batches), False

    def drain(self):
        return self.batches.pop(0) if self.batches else []

    def stop(self):
        self.stopped = True


def test_recorder_keeps_footage_and_stops_stream(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(recorder, "encode", lambda chunks, out, enc: saved.extend(chunks) or 9.0)
    st = FakeStream([[], [Footage(b"a", 3, REAL), Footage(b"b", 3, REAL)], [Footage(b"c", 3, REAL)]])
    pipe = fake_pipe(tmp_path, [0.9], post_roll_seconds=1.2)
    r = recorder.Recorder(pipe, CAM, st)
    r.run()
    assert r.cooldown == 600
    assert saved == [b"a", b"b", b"c"] and st.stopped
    assert pipe.store.db.execute("SELECT status, best_score FROM clips").fetchone()[:] == ("done", 0.9)


def test_recorder_respects_max_length(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(recorder, "encode", lambda chunks, out, enc: saved.extend(chunks) or 6.0)
    pipe = fake_pipe(tmp_path, [0.9], max_clip_seconds=6)
    recorder.Recorder(pipe, CAM, FakeStream([[Footage(b"x", 3, REAL)] * 5])).run()
    assert len(saved) == 2


@pytest.mark.parametrize("score,recorded", [(0.9, True), (0.1, False)])
def test_stream_runs_during_analysis_and_is_handed_over(tmp_path, monkeypatch, score, recorded):
    events, recs = [], []
    stream = SimpleNamespace(start=lambda: events.append("start"), stop=lambda: events.append("stop"))
    monkeypatch.setattr(worker, "Stream", lambda hls, cam: stream)
    monkeypatch.setattr(worker, "Recorder", lambda pipe, cam, s, done: recs.append(s)
                        or SimpleNamespace(start=lambda: events.append("record")))
    w = worker.Worker.__new__(worker.Worker)
    w.pipe = fake_pipe(tmp_path, [score])
    w.cfg, w.store, w.recorders, w.lock = w.pipe.cfg, w.pipe.store, {}, threading.Lock()
    w.cooldown_until = {}
    analyze = w.pipe.analyze
    w.pipe.analyze = lambda *a: events.append("analyze") or analyze(*a)
    assert w.analyze_and_record(CAM, REAL) == 1
    assert events == ["start", "analyze", "record" if recorded else "stop"]
    assert recs == ([stream] if recorded else [])


def test_still_dog_gets_the_longer_cooldown_and_dropped_clips_none(tmp_path, monkeypatch):
    monkeypatch.setattr(recorder, "encode", lambda chunks, out, enc: 9.0)
    batches = [[Footage(b"x", 3, REAL)] * 2] + [[]] * 1 + [[Footage(b"x", 3, REAL)] * 2] * 20
    still = recorder.Recorder(fake_pipe(tmp_path, [0.9] * 20, stop_when_still_seconds=1.2), CAM, FakeStream(batches))
    still.run()
    assert still.cooldown == 1800
    dropped = recorder.Recorder(fake_pipe(tmp_path, [0.1] * 20, post_roll_seconds=0.6), CAM, FakeStream(batches))
    dropped.run()
    assert dropped.cooldown == 0


def test_cooldown_is_per_cam(tmp_path):
    w = worker.Worker.__new__(worker.Worker)
    w.pipe = fake_pipe(tmp_path, [])
    w.cfg, w.store, w.lock = w.pipe.cfg, w.pipe.store, threading.Lock()
    w.recorders, w.cooldown_until = {CAM.name: None}, {}
    other = config.Cam(name="Yard", camera_num=2, viewer_id=2)
    w._rec_done(CAM, 600)
    assert not w._can_record(CAM) and w._can_record(other)
    w.cooldown_until[CAM.name] = time.monotonic() - 1
    assert w._can_record(CAM)
