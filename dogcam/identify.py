"""Is this crop my dog? Training and scoring on DINOv2 embeddings.

Two kinds of model, both saved as a versioned blob plus a row in `models`:

* prototype  - fewer labels than identify.min_*: score is the mean of the 3
               best cosine similarities to "mine" crops. Good for ranking the
               labelling page; never used to trigger recording.
* logreg     - logistic regression. Its threshold is tuned on out-of-fold
               predictions, grouped by 30-minute block so near-duplicate crops
               of one moment never sit on both sides of a split.
"""
from __future__ import annotations

import io
import json
import logging
import pickle
import time
from dataclasses import dataclass, field

import numpy as np

from .config import Identify
from .store import Store

log = logging.getLogger(__name__)
BLOCK_SECONDS = 1800


@dataclass
class Model:
    kind: str
    version: int = 0
    threshold: float | None = None
    clf: object | None = None
    protos: np.ndarray | None = None
    metrics: dict = field(default_factory=dict)

    @property
    def can_trigger(self) -> bool:
        return self.kind == "logreg" and self.threshold is not None

    def score(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0)
        if self.kind == "logreg":
            return self.clf.predict_proba(X)[:, 1]
        S = X @ self.protos.T
        S.sort(axis=1)
        return S[:, -min(3, S.shape[1]):].mean(1)


def _overlap_of_smaller(a, b) -> float:
    """Intersection as a share of the smaller box.

    Unlike IoU this is high when one box sits inside the other, which is
    what a second detection of the same dog (just its head or back half, or
    a looser box around it and a neighbour) looks like.
    """
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small else 0.0


# A crop overlapping a "mine" box by more than this may well be the same dog,
# so it is never used as an implied negative.
FRAME_NEGATIVE_MAX_OVERLAP = 0.1


def training_set(store: Store, cfg: Identify):
    """(X, y, t, n_frame_negatives) from labels plus implied frame negatives."""
    rows, X = store.embeddings("emb IS NOT NULL AND label IS NOT NULL")
    y = [1 if r["label"] == "mine" else 0 for r in rows]
    t = [r["t"] for r in rows]
    n_implied = 0
    if cfg.frame_negatives:
        mine = store.db.execute(
            "SELECT frame_key, box FROM crops WHERE label='mine' AND frame_key IS NOT NULL").fetchall()
        boxes = {}
        for r in mine:
            boxes.setdefault(r["frame_key"], []).append(json.loads(r["box"]))
        if boxes:
            qs = ",".join("?" * len(boxes))
            cand, Xc = store.embeddings(
                f"emb IS NOT NULL AND label IS NULL AND frame_key IN ({qs})", tuple(boxes))
            keep = [i for i, r in enumerate(cand)
                    if all(_overlap_of_smaller(json.loads(r["box"]), b) <= FRAME_NEGATIVE_MAX_OVERLAP
                           for b in boxes[r["frame_key"]])]
            if keep:
                X = np.concatenate([X, Xc[keep]]) if len(X) else Xc[keep]
                y += [0] * len(keep)
                t += [cand[i]["t"] for i in keep]
                n_implied = len(keep)
    return X, np.array(y), np.array(t), n_implied


def _tune(y: np.ndarray, p: np.ndarray, target: float) -> tuple[float | None, dict]:
    from sklearn.metrics import average_precision_score
    order = np.argsort(-p)
    ys, ps = y[order], p[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    rec = tp / max(1, ys.sum())
    ok = np.where(prec >= target)[0]
    m = {"average_precision": round(float(average_precision_score(y, p)), 4)}
    if len(ok) == 0:
        return None, m
    i = ok.max()  # the loosest threshold that still meets the precision target
    m.update(precision=round(float(prec[i]), 4), recall=round(float(rec[i]), 4))
    return float(ps[i]), m


def train(store: Store, cfg: Identify) -> Model:
    X, y, t, n_implied = training_set(store, cfg)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    if n_pos == 0:
        raise ValueError("label at least one crop as 'mine' first")

    if n_pos < cfg.min_positives or n_neg < cfg.min_negatives:
        m = Model("prototype", protos=X[y == 1],
                  metrics={"note": f"need {cfg.min_positives} mine / {cfg.min_negatives} not"
                                   " for a classifier"})
    else:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import average_precision_score
        from sklearn.model_selection import GroupKFold

        def make(c: float):
            # sklearn >= 1.10 spells the inverse regularization strength 1/C as alpha.
            return LogisticRegression(alpha=1 / c, class_weight="balanced", max_iter=5000)

        groups = (t // BLOCK_SECONDS).astype(int)
        k = min(5, len(set(groups)))
        best_c, oof, best_ap = cfg.regularization[0], np.full(len(y), np.nan), -1.0
        if k >= 2:
            # Pick the regularization strength by out-of-fold average precision.
            for c in cfg.regularization:
                o = np.full(len(y), np.nan)
                for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
                    if len(set(y[tr])) < 2:
                        continue
                    o[te] = make(c).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                h = ~np.isnan(o)
                ap = average_precision_score(y[h], o[h]) if h.sum() and len(set(y[h])) == 2 else -1
                if ap > best_ap:
                    best_c, oof, best_ap = c, o, ap
        have = ~np.isnan(oof)
        thr, metrics = (_tune(y[have], oof[have], cfg.target_precision)
                        if have.sum() and len(set(y[have])) == 2 else (None, {}))
        metrics.update(folds=k, C=best_c)
        if thr is None:
            metrics["note"] = (f"no threshold reached {cfg.target_precision:.0%} precision on held-out"
                               " data; recording stays off until more labels")
        clf = make(best_c).fit(X, y)
        m = Model("logreg", clf=clf, threshold=thr, metrics=metrics)
    if cfg.threshold is not None and m.kind == "logreg":
        m.threshold = cfg.threshold
    m.metrics.update(n_pos=n_pos, n_neg=n_neg, frame_negatives=n_implied)
    save(store, m)
    rescore(store, m)
    store.set("labels_since_train", 0)
    log.info("trained model v%s %s %s", m.version, m.kind, m.metrics)
    return m


def save(store: Store, m: Model) -> None:
    with store.tx() as c:
        v = (c.execute("SELECT coalesce(max(version),0)+1 FROM models").fetchone()[0])
        key = f"models/v{v:04d}.pkl"
        buf = io.BytesIO()
        pickle.dump({"kind": m.kind, "clf": m.clf, "protos": m.protos,
                     "threshold": m.threshold, "metrics": m.metrics}, buf)
        store.blobs.put(key, buf.getvalue())
        c.execute("INSERT INTO models VALUES(?,?,?,?,?,?,?,?)",
                  (v, time.time(), m.kind, key, m.metrics.get("n_pos"),
                   m.metrics.get("n_neg"), m.threshold, json.dumps(m.metrics)))
    m.version = v


def load(store: Store) -> Model | None:
    row = store.active_model()
    if row is None:
        return None
    # Our own pickles, written by save() into our own data dir.
    d = pickle.loads(store.blobs.read(row["key"]))
    return Model(d["kind"], row["version"], d["threshold"], d["clf"], d["protos"], d["metrics"])


def rescore(store: Store, m: Model) -> int:
    rows, X = store.embeddings()
    if rows:
        store.set_scores([r["id"] for r in rows], m.score(X))
    return len(rows)
