"""Retention: enforce the storage caps from config.

Never pruned:
  * labelled crops (the training set)
  * unlabelled crops that share a frame with a labelled crop (they are the
    frame negatives the classifier trains on), and those frames
  * pinned clips, and thumbs-up clips if clips.keep_thumbs_up

Everything else is pruned by age (max_days), then by size (max_gb) per
category, then by the overall total_max_gb ceiling.
"""
from __future__ import annotations

import logging
import time

from .config import Config, Interest
from .store import Store

log = logging.getLogger(__name__)
GB = 1024 ** 3

PROTECTED_FRAMES = "SELECT frame_key FROM crops WHERE label IS NOT NULL AND frame_key IS NOT NULL"
FREE_CROP = f"label IS NULL AND (frame_key IS NULL OR frame_key NOT IN ({PROTECTED_FRAMES}))"
FREE_FRAME = f"key NOT IN ({PROTECTED_FRAMES})"


def interest(clip, p: Interest, now: float) -> float:
    dur = max(0.0, (clip["t_end"] or clip["t_start"]) - clip["t_start"])
    base = (p.motion_weight * (clip["motion"] or 0)
            + p.score_weight * (clip["best_score"] or 0)
            + p.duration_weight * min(1.0, dur / 60))
    age_days = (now - clip["t_start"]) / 86400
    return base * 0.5 ** (age_days / p.age_half_life_days) if p.age_half_life_days > 0 else base


def delete_clip(store: Store, row) -> None:
    for k in (row["key"], row["thumb_key"]):
        if k:
            store.blobs.delete(k)
    store.db.execute("DELETE FROM clips WHERE id=?", (row["id"],))
    store.db.execute("UPDATE crops SET clip_id=NULL WHERE clip_id=?", (row["id"],))


def _delete_crops(store: Store, rows) -> int:
    for r in rows:
        store.blobs.delete(r["key"])
    store.db.executemany("DELETE FROM crops WHERE id=?", [(r["id"],) for r in rows])
    return len(rows)


def _delete_frames(store: Store, rows) -> int:
    for r in rows:
        store.blobs.delete(r["key"])
    store.db.executemany("DELETE FROM frames WHERE key=?", [(r["key"],) for r in rows])
    return len(rows)


def _prune_by_size(store: Store, table: str, where: str, max_bytes: float,
                   delete, order: str = "t") -> int:
    used = store.db.execute(f"SELECT coalesce(sum(bytes),0) FROM {table} WHERE {where}").fetchone()[0]
    n = 0
    while used > max_bytes:
        rows = store.db.execute(
            f"SELECT * FROM {table} WHERE {where} ORDER BY {order} LIMIT 200").fetchall()
        if not rows:
            break
        for r in rows:
            if used <= max_bytes:
                break
            delete(store, [r])
            used -= r["bytes"]
            n += 1
    return n


def clip_prune_order(store: Store, cfg: Config, now: float) -> list:
    """Unkept, finished clips in the order they should be deleted."""
    pol = cfg.storage.clips
    rows = store.db.execute(
        f"SELECT * FROM clips WHERE status='done' AND NOT {store.kept_clip}").fetchall()
    if pol.prune_order == "oldest":
        key = lambda r: (r["rating"] != "down", r["t_start"])  # noqa: E731
    else:
        key = lambda r: (r["rating"] != "down", interest(r, pol.interest, now))  # noqa: E731
    return sorted(rows, key=key)


def run(store: Store, cfg: Config, now: float | None = None) -> dict:
    now = now or time.time()
    st = cfg.storage
    rep = {"clips": 0, "crops": 0, "frames": 0}

    # Clips: abandoned recordings, thumbs-down, age, then size by interest.
    for r in store.db.execute("SELECT * FROM clips WHERE status='recording' AND t_start<?",
                              (now - 3 * 3600,)).fetchall():
        delete_clip(store, r)
    if st.clips.thumbs_down == "delete":
        for r in store.db.execute(f"SELECT * FROM clips WHERE rating='down' AND NOT {store.kept_clip}"):
            delete_clip(store, r)
            rep["clips"] += 1
    for r in store.db.execute(f"SELECT * FROM clips WHERE status='done' AND NOT {store.kept_clip}"
                              " AND t_start<?", (now - st.clips.max_days * 86400,)).fetchall():
        delete_clip(store, r)
        rep["clips"] += 1
    order = clip_prune_order(store, cfg, now)
    used = sum(r["bytes"] for r in order)
    for r in order:
        if used <= st.clips.max_gb * GB:
            break
        delete_clip(store, r)
        used -= r["bytes"]
        rep["clips"] += 1

    # Unlabelled crops and frames: age, then size, oldest first.
    old = store.db.execute(f"SELECT id, key FROM crops WHERE {FREE_CROP} AND t<?",
                           (now - st.unlabeled_crops.max_days * 86400,)).fetchall()
    rep["crops"] += _delete_crops(store, old)
    rep["crops"] += _prune_by_size(store, "crops", FREE_CROP, st.unlabeled_crops.max_gb * GB,
                                   _delete_crops)
    old = store.db.execute(f"SELECT key FROM frames WHERE {FREE_FRAME} AND t<?",
                           (now - st.frames.max_days * 86400,)).fetchall()
    rep["frames"] += _delete_frames(store, old)
    rep["frames"] += _prune_by_size(store, "frames", FREE_FRAME, st.frames.max_gb * GB,
                                    _delete_frames)

    # Overall ceiling: take the oldest prunable item from any category.
    def prunable_total():
        q = lambda sql: store.db.execute(sql).fetchone()[0]  # noqa: E731
        return (q(f"SELECT coalesce(sum(bytes),0) FROM crops WHERE {FREE_CROP}")
                + q(f"SELECT coalesce(sum(bytes),0) FROM frames WHERE {FREE_FRAME}")
                + sum(r["bytes"] for r in clip_prune_order(store, cfg, now)))

    over = prunable_total() - st.total_max_gb * GB
    while over > 0:
        cands = []
        c = store.db.execute(f"SELECT * FROM crops WHERE {FREE_CROP} ORDER BY t LIMIT 1").fetchone()
        if c:
            cands.append((c["t"], "crops", c))
        f = store.db.execute(f"SELECT * FROM frames WHERE {FREE_FRAME} ORDER BY t LIMIT 1").fetchone()
        if f:
            cands.append((f["t"], "frames", f))
        order = clip_prune_order(store, cfg, now)
        if order:
            cands.append((order[0]["t_start"], "clips", order[0]))
        if not cands:
            break
        _, kind, r = min(cands, key=lambda x: x[0])
        {"crops": lambda: _delete_crops(store, [r]),
         "frames": lambda: _delete_frames(store, [r]),
         "clips": lambda: delete_clip(store, r)}[kind]()
        rep[kind] += 1
        over -= r["bytes"]

    store.db.execute("DELETE FROM sightings WHERE t<?", (now - 90 * 86400,))
    if any(rep.values()):
        log.info("janitor pruned %s", rep)
    return rep


def gb(b: float) -> float:
    return round(b / GB, 3) if b else 0.0

