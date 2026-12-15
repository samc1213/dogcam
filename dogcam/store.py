"""Storage layer: SQLite for metadata, a blob store for images and video.

Everything lives under storage.data_dir:
    dogcam.db         metadata (crops, frames, clips, models, sightings)
    blobs/<key>       crops/…, frames/…, clips/…, thumbs/…, models/…

Labelled crops are the training set and are never pruned by the janitor.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames(
  key TEXT PRIMARY KEY, t REAL NOT NULL, cam TEXT NOT NULL, bytes INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS frames_t ON frames(t);

CREATE TABLE IF NOT EXISTS crops(
  id INTEGER PRIMARY KEY,
  key TEXT UNIQUE NOT NULL,
  t REAL NOT NULL,
  cam TEXT NOT NULL,
  frame_key TEXT,
  box TEXT NOT NULL,
  conf REAL NOT NULL,
  bytes INTEGER NOT NULL,
  emb BLOB,
  score REAL,
  label TEXT CHECK(label IN ('mine', 'not')),
  labeled_t REAL,
  clip_id INTEGER);
CREATE INDEX IF NOT EXISTS crops_t ON crops(t);
CREATE INDEX IF NOT EXISTS crops_cam_t ON crops(cam, t);
CREATE INDEX IF NOT EXISTS crops_label ON crops(label);
CREATE INDEX IF NOT EXISTS crops_frame ON crops(frame_key);
CREATE INDEX IF NOT EXISTS crops_clip ON crops(clip_id);

CREATE TABLE IF NOT EXISTS clips(
  id INTEGER PRIMARY KEY,
  key TEXT UNIQUE,
  thumb_key TEXT,
  cam TEXT NOT NULL,
  t_start REAL NOT NULL,
  t_end REAL,
  bytes INTEGER NOT NULL DEFAULT 0,
  best_score REAL,
  motion REAL,
  rating TEXT CHECK(rating IN ('up', 'down')),
  pinned INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'recording');
CREATE INDEX IF NOT EXISTS clips_t ON clips(t_start);

CREATE TABLE IF NOT EXISTS models(
  version INTEGER PRIMARY KEY,
  t REAL NOT NULL,
  kind TEXT NOT NULL,
  key TEXT NOT NULL,
  n_pos INTEGER, n_neg INTEGER,
  threshold REAL,
  metrics TEXT);

CREATE TABLE IF NOT EXISTS sightings(
  t REAL NOT NULL, cam TEXT NOT NULL, n_dogs INTEGER NOT NULL,
  best_score REAL, frame_key TEXT, PRIMARY KEY(t, cam));

CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
"""


class BlobStore(Protocol):
    def put(self, key: str, data: bytes) -> int: ...
    def put_file(self, key: str, src: Path) -> int: ...
    def path(self, key: str) -> Path: ...
    def read(self, key: str) -> bytes: ...
    def delete(self, key: str) -> None: ...


class LocalBlobStore:
    """Files under a directory. Keys are relative paths."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, key: str) -> Path:
        p = (self.root / key).resolve()
        if self.root not in p.parents:
            raise ValueError(f"bad key {key!r}")
        return p

    def put(self, key: str, data: bytes) -> int:
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)
        return len(data)

    def put_file(self, key: str, src: Path) -> int:
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        Path(src).replace(p)
        return p.stat().st_size

    def read(self, key: str) -> bytes:
        return self.path(key).read_bytes()

    def delete(self, key: str) -> None:
        self.path(key).unlink(missing_ok=True)


@dataclass
class Crop:
    id: int
    key: str
    t: float
    cam: str
    frame_key: str | None
    box: list[int]
    conf: float
    score: float | None
    label: str | None
    clip_id: int | None

    @classmethod
    def from_row(cls, r: sqlite3.Row) -> "Crop":
        return cls(r["id"], r["key"], r["t"], r["cam"], r["frame_key"],
                   json.loads(r["box"]), r["conf"], r["score"], r["label"], r["clip_id"])


def to_blob(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float32).tobytes()


def from_blob(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float32)


class Store:
    def __init__(self, data_dir: Path, keep_thumbs_up: bool = False):
        self.dir = Path(data_dir)
        # SQL condition for clips the janitor never prunes.
        self.kept_clip = "(pinned=1 OR rating='up')" if keep_thumbs_up else "(pinned=1)"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.blobs: BlobStore = LocalBlobStore(self.dir / "blobs")
        self.db_path = self.dir / "dogcam.db"
        self._local = threading.local()
        self.db.executescript(SCHEMA)  # commits on its own; idempotent

    # -- connections -------------------------------------------------------
    @property
    def db(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA busy_timeout=30000")
            self._local.conn = c
        return c

    def tx(self):
        return _Tx(self.db)

    # -- kv ----------------------------------------------------------------
    def get(self, k: str, default=None):
        r = self.db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return json.loads(r[0]) if r else default

    def set(self, k: str, v) -> None:
        self.db.execute("INSERT INTO kv(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                        (k, json.dumps(v)))

    # -- writes ------------------------------------------------------------
    def add_frame(self, key: str, t: float, cam: str, data: bytes) -> None:
        n = self.blobs.put(key, data)
        self.db.execute("INSERT OR REPLACE INTO frames VALUES(?,?,?,?)", (key, t, cam, n))

    def add_crop(self, key: str, t: float, cam: str, frame_key: str | None, box,
                 conf: float, data: bytes, emb: np.ndarray | None,
                 score: float | None, clip_id: int | None = None,
                 label: str | None = None) -> int:
        n = self.blobs.put(key, data)
        cur = self.db.execute(
            "INSERT INTO crops(key,t,cam,frame_key,box,conf,bytes,emb,score,label,labeled_t,clip_id)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (key, t, cam, frame_key, json.dumps(list(box)), conf, n,
             None if emb is None else to_blob(emb), score, label,
             time.time() if label else None, clip_id))
        return cur.lastrowid

    def add_sighting(self, t: float, cam: str, n_dogs: int, best: float | None,
                     frame_key: str | None) -> None:
        self.db.execute("INSERT OR REPLACE INTO sightings VALUES(?,?,?,?,?)",
                        (t, cam, n_dogs, best, frame_key))

    def start_clip(self, cam: str, t_start: float) -> int:
        return self.db.execute("INSERT INTO clips(cam,t_start) VALUES(?,?)",
                               (cam, t_start)).lastrowid

    def finish_clip(self, clip_id: int, key: str | None, src: Path | None,
                    thumb_key: str | None, thumb: bytes | None, t_end: float,
                    best: float | None, motion: float | None = None) -> None:
        if key is None:  # too short or failed: drop it and its crops' link
            self.db.execute("DELETE FROM clips WHERE id=?", (clip_id,))
            self.db.execute("UPDATE crops SET clip_id=NULL WHERE clip_id=?", (clip_id,))
            return
        n = self.blobs.put_file(key, src)
        if thumb_key and thumb:
            n += self.blobs.put(thumb_key, thumb)
        self.db.execute("UPDATE clips SET key=?, thumb_key=?, t_end=?, bytes=?, best_score=?,"
                        " motion=?, status='done' WHERE id=?",
                        (key, thumb_key, t_end, n, best, motion, clip_id))

    def set_labels(self, labels: dict[str, str | None]) -> int:
        now = time.time()
        with self.tx() as c:
            for key, lab in labels.items():
                c.execute("UPDATE crops SET label=?, labeled_t=? WHERE key=?",
                          (lab, now if lab else None, key))
        n = self.get("labels_since_train", 0) + len(labels)
        self.set("labels_since_train", n)
        return n

    def set_scores(self, ids: Iterable[int], scores: Iterable[float]) -> None:
        with self.tx() as c:
            c.executemany("UPDATE crops SET score=? WHERE id=?",
                          [(float(s), int(i)) for i, s in zip(ids, scores)])

    # -- reads -------------------------------------------------------------
    def embeddings(self, where: str = "emb IS NOT NULL", args=()) -> tuple[list[sqlite3.Row], np.ndarray]:
        rows = self.db.execute(f"SELECT * FROM crops WHERE {where}", args).fetchall()
        rows = [r for r in rows if r["emb"] is not None]
        X = np.stack([from_blob(r["emb"]) for r in rows]) if rows else np.zeros((0, 0), np.float32)
        return rows, X

    def active_model(self) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM models ORDER BY version DESC LIMIT 1").fetchone()

    def usage(self) -> dict[str, dict]:
        q = {
            "labeled_crops": "SELECT count(*), coalesce(sum(bytes),0) FROM crops WHERE label IS NOT NULL",
            "unlabeled_crops": "SELECT count(*), coalesce(sum(bytes),0) FROM crops WHERE label IS NULL",
            "frames": "SELECT count(*), coalesce(sum(bytes),0) FROM frames",
            "clips": f"SELECT count(*), coalesce(sum(bytes),0) FROM clips WHERE status='done' AND NOT {self.kept_clip}",
            "kept_clips": f"SELECT count(*), coalesce(sum(bytes),0) FROM clips WHERE status='done' AND {self.kept_clip}",
        }
        out = {}
        for k, sql in q.items():
            n, b = self.db.execute(sql).fetchone()
            out[k] = {"count": n, "bytes": b}
        return out


class _Tx:
    def __init__(self, c: sqlite3.Connection):
        self.c = c

    def __enter__(self):
        self.c.execute("BEGIN IMMEDIATE")
        return self.c

    def __exit__(self, et, *_):
        self.c.execute("ROLLBACK" if et else "COMMIT")
