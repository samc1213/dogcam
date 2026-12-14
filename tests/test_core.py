import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from dogcam import config, identify, janitor
from dogcam.store import Store
from dogcam.worker import in_window

GB = 1024 ** 3


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path)


def cfg_with(**env):
    return config.load("does-not-exist.yaml", {f"DOGCAM__{k}": v for k, v in env.items()})


def test_env_overrides_nested_values():
    c = cfg_with(STORAGE__CLIPS__MAX_GB="7.5", SCHEDULE__DAYS="[mon, wed]",
                 RECORD__ENCODE__CODEC="av1")
    assert c.storage.clips.max_gb == 7.5
    assert c.schedule.days == ["mon", "wed"]
    assert c.record.encode.codec == "av1"
    assert c.storage.unlabeled_crops.max_gb == 5  # untouched default


def test_schedule_window():
    s = config.Schedule(timezone="America/Denver", days=["mon"], start="07:00", end="19:00")
    tz = ZoneInfo("America/Denver")
    assert in_window(s, datetime(2026, 12, 14, 12, 0, tzinfo=tz))  # Monday noon
    assert not in_window(s, datetime(2026, 12, 14, 19, 30, tzinfo=tz))
    assert not in_window(s, datetime(2026, 12, 15, 12, 0, tzinfo=tz))  # Tuesday


def add_crop(store, key, t, label=None, frame="f", box=(0, 0, 10, 10), size=1000, emb=None):
    return store.add_crop(key, t, "Cam", frame, box, 0.9, b"x" * size,
                          emb if emb is not None else np.ones(4, np.float32), None, label=label)


def add_clip(store, t, size, motion=0.0, score=0.9, rating=None, pinned=0):
    cid = store.start_clip("Cam", t)
    store.db.execute("UPDATE clips SET key=?, t_end=?, bytes=?, motion=?, best_score=?, rating=?,"
                     " pinned=?, status='done' WHERE id=?",
                     (f"clips/{cid}.mp4", t + 30, size, motion, score, rating, pinned, cid))
    store.blobs.put(f"clips/{cid}.mp4", b"v")
    return cid


def ids(store):
    return {r[0] for r in store.db.execute("SELECT id FROM clips")}


def test_janitor_never_prunes_training_data(store):
    now = time.time()
    c = cfg_with(STORAGE__UNLABELED_CROPS__MAX_DAYS="1", STORAGE__UNLABELED_CROPS__MAX_GB="0")
    add_crop(store, "crops/a.jpg", now - 5 * 86400, label="mine", frame="f1")
    add_crop(store, "crops/b.jpg", now - 5 * 86400, frame="f1")  # shares a frame with a label
    add_crop(store, "crops/c.jpg", now - 5 * 86400, frame="f2")  # free
    add_crop(store, "crops/d.jpg", now, frame="f3")  # fresh, but over the 0 GB cap
    janitor.run(store, c, now)
    left = {r[0] for r in store.db.execute("SELECT key FROM crops")}
    assert left == {"crops/a.jpg", "crops/b.jpg"}
    assert not store.blobs.path("crops/c.jpg").exists()


def test_clip_size_cap_prunes_least_interesting_first(store):
    now = time.time()
    c = cfg_with(STORAGE__CLIPS__MAX_GB=str(2.5e6 / GB))  # room for ~2.5 MB
    still = add_clip(store, now - 60, 1_000_000, motion=0.0)
    lively = add_clip(store, now - 120, 1_000_000, motion=0.9)
    medium = add_clip(store, now - 30, 1_000_000, motion=0.4)
    janitor.run(store, c, now)
    assert ids(store) == {lively, medium}
    assert still not in ids(store)


def test_oldest_policy_and_pins(store):
    now = time.time()
    c = cfg_with(STORAGE__CLIPS__MAX_GB=str(1.5e6 / GB), STORAGE__CLIPS__PRUNE_ORDER="oldest")
    old_pinned = add_clip(store, now - 300, 1_000_000, pinned=1)
    old = add_clip(store, now - 200, 1_000_000, motion=1.0)
    new = add_clip(store, now - 100, 1_000_000)
    janitor.run(store, c, now)
    assert ids(store) == {old_pinned, new}


def test_thumbs_down_deleted_and_age_limit(store):
    now = time.time()
    c = cfg_with(STORAGE__CLIPS__MAX_DAYS="2")
    down = add_clip(store, now, 10, rating="down")
    stale = add_clip(store, now - 3 * 86400, 10, motion=1)
    ok = add_clip(store, now, 10)
    janitor.run(store, c, now)
    assert ids(store) == {ok}
    assert down not in ids(store) and stale not in ids(store)


def test_interest_decays_with_age():
    p = config.Interest(age_half_life_days=1)
    row = {"t_start": 0.0, "t_end": 60.0, "motion": 1.0, "best_score": 1.0}
    assert janitor.interest(row, p, 86400) == pytest.approx(janitor.interest(row, p, 0) / 2)


def test_train_prototype_then_classifier_with_frame_negatives(store):
    rng = np.random.default_rng(0)
    mine_dir = rng.normal(size=16)
    t0 = time.time() - 10 * 3600
    idc = config.Identify(min_positives=10, min_negatives=10, target_precision=0.8)

    def vec(center):
        v = center + rng.normal(scale=0.6, size=16)
        return (v / np.linalg.norm(v)).astype(np.float32)

    add_crop(store, "crops/m0.jpg", t0, label="mine", frame="fr0", emb=vec(mine_dir))
    assert identify.train(store, idc).kind == "prototype"

    for i in range(1, 40):
        t = t0 + i * 900  # spread over many 30-minute blocks
        add_crop(store, f"crops/m{i}.jpg", t, label="mine", frame=f"fr{i}", emb=vec(mine_dir))
        # an unlabelled other dog in the same frame -> implied negative
        add_crop(store, f"crops/o{i}.jpg", t, frame=f"fr{i}", box=(500, 500, 600, 600),
                 emb=vec(-mine_dir))
    m = identify.train(store, idc)
    assert m.kind == "logreg"
    assert m.metrics["frame_negatives"] == 39
    assert m.threshold is not None and m.metrics["precision"] >= 0.8
    s = dict(store.db.execute("SELECT key, score FROM crops").fetchall())
    assert s["crops/m5.jpg"] > s["crops/o5.jpg"]
    assert identify.load(store).version == m.version


@pytest.mark.parametrize("text", ["19:00", "'19:00'", "19:00:00"])
def test_times_are_not_base60_numbers(text):
    # PyYAML's default loader reads 19:00 as 1140; that crash-looped the worker.
    c = cfg_with(SCHEDULE__START="07:00", SCHEDULE__END=text)
    assert c.schedule.start.hour == 7 and c.schedule.end.hour == 19 and c.schedule.end.minute == 0
    tz = ZoneInfo(c.schedule.timezone)
    assert in_window(c.schedule, datetime(2026, 12, 14, 16, 30, tzinfo=tz))
    assert not in_window(c.schedule, datetime(2026, 12, 14, 19, 30, tzinfo=tz))


def test_file_times_unquoted(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text(
        "schedule:\n"
        "  start: 7:30\n"
        "  end: 19:00\n"
        "poll:\n"
        "  interval_seconds: 1.5e1\n"
        "storage:\n"
        "  clips:\n"
        "    max_gb: 20\n"
    )
    c = config.load(f, {})
    assert (c.schedule.start.hour, c.schedule.start.minute, c.schedule.end.hour) == (7, 30, 19)
    assert c.poll.interval_seconds == 15 and c.storage.clips.max_gb == 20


def test_second_box_on_my_dog_is_not_a_frame_negative(store):
    # The detector sometimes boxes one dog twice: whole body, and just its back
    # half. IoU between those is low, but the half box is still my dog.
    t = time.time()
    add_crop(store, "crops/mine.jpg", t, label="mine", frame="f", box=(100, 100, 400, 300))
    add_crop(store, "crops/half.jpg", t, frame="f", box=(250, 120, 400, 300))  # IoU ~0.45 of whole
    add_crop(store, "crops/head.jpg", t, frame="f", box=(100, 100, 180, 160))  # IoU ~0.08
    add_crop(store, "crops/loose.jpg", t, frame="f", box=(80, 90, 700, 400))   # mine + a neighbour
    add_crop(store, "crops/other.jpg", t, frame="f", box=(900, 100, 1100, 300))
    X, y, _, n = identify.training_set(store, config.Identify())
    assert n == 1  # only the separate dog
