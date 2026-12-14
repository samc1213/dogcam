"""dogcam command line.

    python -m dogcam worker          poll, record, retrain, prune (long-running)
    python -m dogcam web             the web UI
    python -m dogcam train           train a model from the current labels
    python -m dogcam janitor         enforce storage caps once
    python -m dogcam config          print the effective config
    python -m dogcam hash-password   make web.auth.password_hash (prompts, or reads stdin)
    python -m dogcam import-legacy DIR [LABELS.json]
                                     import crops saved by the first prototype
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import yaml

from . import config as config_mod


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dogcam")
    ap.add_argument("--config", help="config file (default $DOGCAM_CONFIG or ./config.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("worker")
    sub.add_parser("web")
    sub.add_parser("train")
    sub.add_parser("janitor")
    sub.add_parser("config")
    sub.add_parser("hash-password")
    imp = sub.add_parser("import-legacy")
    imp.add_argument("raw_dir", type=Path)
    imp.add_argument("labels", type=Path, nargs="?")
    a = ap.parse_args(argv)

    if a.cmd == "hash-password":
        import getpass
        import sys

        from .auth import hash_password
        if sys.stdin.isatty():
            pw = getpass.getpass("Password: ")
            if pw != getpass.getpass("Again: "):
                sys.exit("passwords differ")
        else:
            pw = sys.stdin.readline().rstrip("\r\n")
        if len(pw) < 8:
            sys.exit("use at least 8 characters")
        print(hash_password(pw))
        return

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = config_mod.load(a.config)

    if a.cmd == "config":
        print(yaml.safe_dump(json.loads(cfg.model_dump_json()), sort_keys=False))
        return

    from .store import Store
    store = Store(cfg.storage.data_dir, cfg.storage.clips.keep_thumbs_up)

    if a.cmd == "worker":
        from .worker import Worker
        Worker(cfg, store).run_forever()
    elif a.cmd == "web":
        import uvicorn

        from .web import create_app
        uvicorn.run(create_app(cfg, store), host=cfg.web.host, port=cfg.web.port, log_level="warning")
    elif a.cmd == "train":
        from . import identify
        m = identify.train(store, cfg.identify)
        print(json.dumps({"version": m.version, "kind": m.kind, "threshold": m.threshold,
                          "metrics": m.metrics}, indent=4))
    elif a.cmd == "janitor":
        from . import janitor
        print(janitor.run(store, cfg))
    elif a.cmd == "import-legacy":
        import_legacy(cfg, store, a.raw_dir, a.labels)


def import_legacy(cfg, store, raw_dir: Path, labels_path: Path | None):
    """Import data/raw/<day>/{crops,frames,detections.jsonl} from the prototype."""
    from PIL import Image

    from .embed import Embedder
    labels = json.loads(labels_path.read_text()) if labels_path and labels_path.exists() else {}
    emb = Embedder(cfg.identify.embed_model)
    slugs = {}
    n = 0
    for log in sorted(raw_dir.glob("*/detections.jsonl")):
        day = log.parent.name
        rows = [json.loads(x) for x in log.read_text().splitlines() if x.strip()]
        for i in range(0, len(rows), 64):
            batch = [r for r in rows[i:i + 64]
                     if (log.parent / "crops" / r["crop"]).exists()
                     and store.db.execute("SELECT 1 FROM crops WHERE key=?",
                                          (f"crops/{day}/{r['crop']}",)).fetchone() is None]
            if not batch:
                continue
            imgs = [Image.open(log.parent / "crops" / r["crop"]) for r in batch]
            vecs = emb(imgs)
            for r, v in zip(batch, vecs):
                t = datetime.fromisoformat(r["ts"]).astimezone().timestamp()  # local time when saved
                frame_key = f"frames/{day}/{r['frame']}"
                fsrc = log.parent / "frames" / r["frame"]
                if fsrc.exists() and frame_key not in slugs:
                    store.add_frame(frame_key, t, r["cam"], fsrc.read_bytes())
                    slugs[frame_key] = True
                store.add_crop(f"crops/{day}/{r['crop']}", t, r["cam"], frame_key, r["box"],
                               r["conf"], (log.parent / "crops" / r["crop"]).read_bytes(), v, None,
                               label=labels.get(f"{day}/{r['crop']}"))
                n += 1
        print(f"{day}: imported {n} crops so far", flush=True)
    print(f"done: {n} crops, {sum(1 for v in labels.values() if v)} labels")


if __name__ == "__main__":
    main()
