"""Web UI and JSON API: where's my dog, clips, labelling, training."""
from __future__ import annotations

import asyncio
import html
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import parse_qs, quote
from zoneinfo import ZoneInfo

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse

from . import auth, identify, janitor
from .config import Config
from .store import Store

PAGES = Path(__file__).parent / "pages"
SIGNOUT = ('<form method="post" action="/logout" style="display:inline">'
           '<button class="linkish" type="submit">Sign out</button></form>')


def create_app(cfg: Config, store: Store) -> FastAPI:
    app = FastAPI(title=cfg.web.title, docs_url="/api/docs")
    tz = ZoneInfo(cfg.schedule.timezone)
    cams = {c.name: c for c in cfg.source.cams}
    train_lock = threading.Lock()

    def media(key: str | None) -> str | None:
        return f"/media/{key}" if key else None

    def iso(t: float | None) -> str | None:
        return datetime.fromtimestamp(t, tz).isoformat(timespec="seconds") if t else None

    def threshold() -> float | None:
        m = store.active_model()
        return m["threshold"] if m and m["kind"] == "logreg" else None

    def day_range(day: str) -> tuple[float, float]:
        d = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=tz)
        return d.timestamp(), (d + timedelta(days=1)).timestamp()

    def page(name: str, status: int = 200, **values: str) -> HTMLResponse:
        text = (PAGES / name).read_text(encoding="utf-8").replace("{{title}}", html.escape(cfg.web.title))
        for k, v in values.items():
            text = text.replace("{{" + k + "}}", html.escape(v))
        text = text.replace("{{signout}}", SIGNOUT if ac.password_hash else "")
        return HTMLResponse(text, status_code=status)

    # -- login -------------------------------------------------------------
    ac = cfg.web.auth
    if ac.required and not ac.password_hash:
        raise SystemExit("web.auth.required is set but web.auth.password_hash is empty;"
                         " make one with `python -m dogcam hash-password`")
    if ac.password_hash:
        sessions = auth.Sessions(ac.password_hash, store.dir / "session_secret", ac.session_days)
        throttle = auth.Throttle(ac.max_failures_per_client, ac.max_failures_total)
        public = {"/login", "/favicon.ico"}

        @app.middleware("http")
        async def require_login(request: Request, call_next):
            if request.url.path in public or sessions.valid(request.cookies.get(auth.COOKIE)):
                return await call_next(request)
            if request.url.path.startswith(("/api/", "/media/", "/openapi")):
                return JSONResponse({"detail": "login required"}, status_code=401)
            target = request.url.path + (f"?{request.url.query}" if request.url.query else "")
            return RedirectResponse("/login?next=" + quote(target), status_code=303)

        def client_ip(request: Request) -> str:
            # nginx sets X-Real-IP; the app is only reachable through it.
            return request.headers.get("x-real-ip") or (request.client.host if request.client else "?")

        def safe_next(n: str | None) -> str:
            return n if n and n.startswith("/") and not n.startswith("//") else "/"

        @app.get("/login", response_class=HTMLResponse)
        def login_page(next: str = "/"):
            return page("login.html", error="", next=safe_next(next))

        @app.post("/login")
        async def login(request: Request):
            form = parse_qs((await request.body()).decode(errors="replace"))
            nxt = safe_next(form.get("next", ["/"])[0])
            who = client_ip(request)
            if throttle.blocked(who):
                return page("login.html", 429, error="Too many attempts. Try again in a few minutes.", next=nxt)
            ok = await run_in_threadpool(auth.verify_password, form.get("password", [""])[0], ac.password_hash)
            if not ok:
                throttle.fail(who)
                await asyncio.sleep(1)
                return page("login.html", 401, error="Wrong password.", next=nxt)
            resp = RedirectResponse(nxt, status_code=303)
            https = request.headers.get("x-forwarded-proto") == "https" or request.url.scheme == "https"
            resp.set_cookie(auth.COOKIE, sessions.issue(), max_age=int(ac.session_days * 86400),
                            httponly=True, samesite="lax", secure=https, path="/")
            return resp

    @app.post("/logout")
    def logout():
        resp = RedirectResponse("/login" if ac.password_hash else "/", status_code=303)
        resp.delete_cookie(auth.COOKIE, path="/")
        return resp

    @app.get("/", response_class=HTMLResponse)
    def index():
        return page("index.html")

    @app.get("/label", response_class=HTMLResponse)
    def label_page():
        return page("label.html")

    @app.get("/media/{key:path}")
    def get_media(key: str):
        try:
            p = store.blobs.path(key)
        except ValueError:
            raise HTTPException(404)
        if not p.is_file():
            raise HTTPException(404)
        return FileResponse(p, headers={"Cache-Control": "max-age=86400"})

    # -- status ------------------------------------------------------------
    @app.get("/api/status")
    def status():
        now = time.time()
        thr = threshold()
        latest = {}
        for r in store.db.execute(
                "SELECT s.* FROM sightings s JOIN (SELECT cam, max(t) t FROM sightings GROUP BY cam) m"
                " ON s.cam=m.cam AND s.t=m.t").fetchall():
            latest[r["cam"]] = r
        cam_rows = []
        for c in cfg.source.cams:
            r = latest.get(c.name)
            fresh = r is not None and now - r["t"] < 3 * cfg.poll.interval_seconds
            cam_rows.append({
                "name": c.name, "viewer_url": c.viewer_url,
                "t": iso(r["t"]) if r else None, "fresh": fresh,
                "n_dogs": r["n_dogs"] if r else None,
                "best_score": r["best_score"] if r else None,
                "mine": bool(fresh and thr is not None and (r["best_score"] or 0) >= thr),
                "frame_url": media(r["frame_key"]) if r else None,
            })
        seen = None
        if thr is not None:
            r = last_confirmed_sighting(store, thr)
            if r:
                seen = {"cam": r["cam"], "t": iso(r["t"]), "ago_s": now - r["t"],
                        "score": r["score"], "crop_url": media(r["key"]),
                        "viewer_url": cams[r["cam"]].viewer_url if r["cam"] in cams else None}
        m = store.active_model()
        counts = dict(store.db.execute(
            "SELECT coalesce(label,'unlabeled'), count(*) FROM crops GROUP BY label").fetchall())
        st = cfg.storage
        caps = {"clips": st.clips.max_gb, "unlabeled_crops": st.unlabeled_crops.max_gb,
                "frames": st.frames.max_gb}
        usage = store.usage()
        for k, v in usage.items():
            v["gb"] = janitor.gb(v["bytes"])
            v["cap_gb"] = caps.get(k)
        return {
            "now": iso(now),
            "worker": store.get("worker"),
            "recording": store.get("recording", []),
            "cams": cam_rows,
            "last_seen": seen,
            "model": None if m is None else {
                "version": m["version"], "kind": m["kind"], "t": iso(m["t"]),
                "threshold": m["threshold"], "metrics": _json(m["metrics"])},
            "labels": {"mine": counts.get("mine", 0), "not": counts.get("not", 0),
                       "unlabeled": counts.get("unlabeled", 0),
                       "since_train": store.get("labels_since_train", 0)},
            "storage": usage,
            "total_cap_gb": st.total_max_gb,
        }

    # -- clips -------------------------------------------------------------
    def clip_json(r):
        return {"id": r["id"], "cam": r["cam"], "t_start": iso(r["t_start"]),
                "seconds": round((r["t_end"] or r["t_start"]) - r["t_start"], 1),
                "url": media(r["key"]), "thumb_url": media(r["thumb_key"]),
                "mb": round(r["bytes"] / 1e6, 2), "best_score": r["best_score"],
                "motion": r["motion"], "rating": r["rating"], "pinned": bool(r["pinned"]),
                "interest": round(janitor.interest(r, cfg.storage.clips.interest, time.time()), 3),
                "viewer_url": cams[r["cam"]].viewer_url if r["cam"] in cams else None}

    @app.get("/api/clips")
    def clips(day: str | None = None, sort: str = "time"):
        if day:
            a, b = day_range(day)
            rows = store.db.execute("SELECT * FROM clips WHERE status='done' AND t_start>=? AND t_start<?",
                                    (a, b)).fetchall()
        else:
            rows = store.db.execute("SELECT * FROM clips WHERE status='done'").fetchall()
        out = [clip_json(r) for r in rows]
        out.sort(key=(lambda c: -c["interest"]) if sort == "interest" else (lambda c: c["t_start"]),
                 reverse=sort != "interest")
        days = [r[0] for r in store.db.execute(
            "SELECT DISTINCT date(t_start, 'unixepoch', ?) FROM clips WHERE status='done' ORDER BY 1 DESC",
            (_utc_offset(tz),)).fetchall()]
        return {"clips": out, "days": days}

    @app.patch("/api/clips/{clip_id}")
    def update_clip(clip_id: int, body: dict = Body(...)):
        r = store.db.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
        if r is None:
            raise HTTPException(404)
        if "pinned" in body:
            store.db.execute("UPDATE clips SET pinned=? WHERE id=?", (int(bool(body["pinned"])), clip_id))
        if "rating" in body:
            rating = body["rating"]
            if rating not in ("up", "down", None):
                raise HTTPException(400, "rating must be up, down or null")
            store.db.execute("UPDATE clips SET rating=? WHERE id=?", (rating, clip_id))
            labelled = _label_from_clip(store, clip_id, rating, threshold())
            if rating == "down" and cfg.storage.clips.thumbs_down == "delete" and not r["pinned"]:
                janitor.delete_clip(store, r)
                return {"deleted": True, "labelled": labelled}
            return {"ok": True, "labelled": labelled}
        return {"ok": True}

    @app.delete("/api/clips/{clip_id}")
    def delete_clip(clip_id: int):
        r = store.db.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
        if r is None:
            raise HTTPException(404)
        janitor.delete_clip(store, r)
        return {"deleted": True}

    # -- labelling ---------------------------------------------------------
    @app.get("/api/crops")
    def crops(sort: str = "score", label: str = "unlabeled", cam: str | None = None,
              day: str | None = None, limit: int = 120, offset: int = 0):
        where, args = [], []
        if label == "unlabeled":
            where.append("label IS NULL")
        elif label in ("mine", "not"):
            where.append("label=?")
            args.append(label)
        if cam:
            where.append("cam=?")
            args.append(cam)
        if day:
            a, b = day_range(day)
            where += ["t>=?", "t<?"]
            args += [a, b]
        thr = threshold()
        order = {
            "score": "score IS NULL, score DESC",
            "uncertain": f"score IS NULL, abs(score - {thr if thr is not None else 0.5})",
            "time": "t DESC",
        }.get(sort, "t DESC")
        sql = (f"SELECT id,key,t,cam,frame_key,score,label,clip_id FROM crops"
               f" {'WHERE ' + ' AND '.join(where) if where else ''} ORDER BY {order} LIMIT ? OFFSET ?")
        rows = store.db.execute(sql, (*args, limit, offset)).fetchall()
        frames = {r["key"] for r in store.db.execute(
            f"SELECT key FROM frames WHERE key IN ({','.join('?' * len(rows))})",
            [r["frame_key"] for r in rows]).fetchall()} if rows else set()
        return {"threshold": thr, "crops": [{
            "key": r["key"], "t": iso(r["t"]), "cam": r["cam"], "score": r["score"],
            "label": r["label"], "url": media(r["key"]),
            "frame_url": media(r["frame_key"]) if r["frame_key"] in frames else None,
        } for r in rows]}

    @app.post("/api/labels")
    def set_labels(labels: dict[str, str | None] = Body(...)):
        bad = {v for v in labels.values() if v not in ("mine", "not", None)}
        if bad:
            raise HTTPException(400, f"bad labels {bad}")
        n = store.set_labels(labels)
        return {"ok": True, "since_train": n}

    # -- training ----------------------------------------------------------
    @app.post("/api/train")
    def train():
        if not train_lock.acquire(blocking=False):
            raise HTTPException(409, "already training")
        try:
            m = identify.train(store, cfg.identify)
        except ValueError as e:
            raise HTTPException(400, str(e))
        finally:
            train_lock.release()
        return {"version": m.version, "kind": m.kind, "threshold": m.threshold, "metrics": m.metrics}

    @app.get("/api/models")
    def models():
        return [{"version": r["version"], "t": iso(r["t"]), "kind": r["kind"],
                 "threshold": r["threshold"], "metrics": _json(r["metrics"])}
                for r in store.db.execute("SELECT * FROM models ORDER BY version DESC LIMIT 50")]

    @app.post("/api/janitor")
    def run_janitor():
        return janitor.run(store, cfg)

    return app


CONFIRM_WINDOW_S = 180


def last_confirmed_sighting(store: Store, thr: float):
    """The newest crop that is my dog, by label or by a confirmed match.

    A match only counts once the same cam matched again within
    CONFIRM_WINDOW_S, so a one-frame false alarm never shows as "last seen".
    Crops labelled "not mine" never count.

    The unary + keeps SQLite off the label index. Nearly every crop is
    unlabelled, so using it rescans the whole table for each match. Without it,
    this walks back from the newest crop and looks up neighbours by (cam, t).
    """
    return store.db.execute(
        "SELECT * FROM crops c WHERE +c.label='mine' OR (+c.label IS NULL AND c.score>=:thr AND EXISTS("
        " SELECT 1 FROM crops o WHERE o.cam=c.cam AND o.id!=c.id AND o.t!=c.t"
        " AND o.t BETWEEN c.t-:win AND c.t+:win AND (+o.label='mine' OR (+o.label IS NULL AND o.score>=:thr))))"
        " ORDER BY c.t DESC LIMIT 1", {"thr": thr, "win": CONFIRM_WINDOW_S}).fetchone()


def _label_from_clip(store: Store, clip_id: int, rating: str | None, thr: float | None) -> int:
    """Clip feedback becomes crop labels.

    Thumbs down: every crop in the clip that the model called mine is not.
    Thumbs up: in each frame, the top-scoring crop over threshold is mine.
    """
    if rating is None or thr is None:
        return 0
    rows = store.db.execute("SELECT key, frame_key, score FROM crops WHERE clip_id=? AND label IS NULL"
                            " AND score>=?", (clip_id, thr)).fetchall()
    if rating == "down":
        labels = {r["key"]: "not" for r in rows}
    else:
        best = {}
        for r in rows:
            if r["frame_key"] not in best or r["score"] > best[r["frame_key"]]["score"]:
                best[r["frame_key"]] = r
        labels = {r["key"]: "mine" for r in best.values()}
    if labels:
        store.set_labels(labels)
    return len(labels)


def _json(s):
    import json
    return json.loads(s) if s else None


def _utc_offset(tz: ZoneInfo) -> str:
    off = datetime.now(tz).utcoffset() or timedelta()
    return f"{int(off.total_seconds() // 3600):+d} hours"
