"""The long-running worker: poll cams on a schedule, record, retrain, prune."""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo

from . import identify, janitor
from .config import DAYS, Cam, Config, Schedule
from .pipeline import Pipeline
from .recorder import Recorder
from .store import Store

log = logging.getLogger(__name__)


def in_window(s: Schedule, now: datetime | None = None) -> bool:
    if s.always_on:
        return True
    now = now or datetime.now(ZoneInfo(s.timezone))
    now = now.astimezone(ZoneInfo(s.timezone))
    start, end = s.start.replace(tzinfo=None), s.end.replace(tzinfo=None)  # wall-clock in s.timezone
    return DAYS[now.weekday()] in s.days and start <= now.time() < end


class Worker:
    def __init__(self, cfg: Config, store: Store):
        self.cfg = cfg
        self.store = store
        self.pipe = Pipeline(cfg, store)
        self.recorders: dict[str, Recorder] = {}
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max(1, len(cfg.source.cams)))
        self.last_janitor = 0.0

    # -- recording ---------------------------------------------------------
    def _rec_done(self, cam: Cam):
        with self.lock:
            self.recorders.pop(cam.name, None)
            self._publish_state()

    def _publish_state(self):
        self.store.set("recording", sorted(self.recorders))

    def maybe_record(self, cam: Cam, best: float | None):
        rc, thr = self.cfg.record, self.pipe.threshold
        if not rc.enabled or thr is None or best is None or best < thr:
            return
        with self.lock:
            if cam.name in self.recorders or len(self.recorders) >= rc.max_concurrent:
                return
            r = Recorder(self.pipe, cam, self._rec_done)
            self.recorders[cam.name] = r
            self._publish_state()
        r.start()

    # -- one polling pass --------------------------------------------------
    def pass_once(self) -> dict[str, int | str]:
        with self.lock:
            busy = set(self.recorders)
        cams = [c for c in self.cfg.source.cams if c.name not in busy]
        futs = {c: self.pool.submit(self.pipe.hls.snapshot, c) for c in cams}
        summary: dict[str, int | str] = {c: "rec" for c in busy}
        for cam, f in futs.items():
            try:
                img = f.result()
            except Exception as e:  # noqa: BLE001
                log.warning("%s: %s", cam.name, e)
                summary[cam.name] = "err"
                continue
            found = self.pipe.analyze(cam, img, time.time())
            summary[cam.name] = len(found)
            self.maybe_record(cam, max((x.score for x in found if x.score is not None), default=None))
        return summary

    def housekeeping(self):
        idc = self.cfg.identify
        n = self.store.get("labels_since_train", 0)
        if idc.retrain_every_labels and n >= idc.retrain_every_labels:
            try:
                identify.train(self.store, idc)
            except ValueError as e:
                log.info("retrain skipped: %s", e)
                self.store.set("labels_since_train", 0)
        if self.pipe.reload_model():
            m = self.pipe.model
            log.info("using model v%s (%s, threshold %s)", m.version, m.kind, m.threshold)
        if time.time() - self.last_janitor > self.cfg.storage.janitor_interval_seconds:
            janitor.run(self.store, self.cfg)
            self.last_janitor = time.time()

    def run_forever(self):
        log.info("worker up: %d cams, interval %ss", len(self.cfg.source.cams),
                 self.cfg.poll.interval_seconds)
        self._publish_state()
        while True:
            t0 = time.monotonic()
            try:
                self.housekeeping()
            except Exception:
                log.exception("housekeeping failed")
            active = in_window(self.cfg.schedule)
            self.store.set("worker", {"t": time.time(), "active": active})
            if not active:
                time.sleep(60)
                continue
            try:
                s = self.pass_once()
                log.info("pass %s", " ".join(f"{k}:{v}" for k, v in s.items()))
            except Exception:
                log.exception("pass failed")
            time.sleep(max(1.0, self.cfg.poll.interval_seconds - (time.monotonic() - t0)))
