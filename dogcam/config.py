"""Configuration: a YAML file plus environment overrides.

The file comes from $DOGCAM_CONFIG (default ./config.yaml). Any value can be
overridden with an environment variable whose name is the path to it, joined
by double underscores, e.g.

    DOGCAM__STORAGE__CLIPS__MAX_GB=10
    DOGCAM__POLL__INTERVAL_SECONDS=60

Values are parsed as YAML, so numbers, booleans and lists work.
"""
from __future__ import annotations

import os
import re
from datetime import time
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


class Cam(BaseModel):
    model_config = ConfigDict(frozen=True)  # hashable: used as a dict key

    name: str
    camera_num: int
    viewer_id: int | None = None  # idogcam viewer id, for "watch live" links

    @property
    def slug(self) -> str:
        return "".join(ch if ch.isalnum() else "_" for ch in self.name.lower())

    @property
    def viewer_url(self) -> str | None:
        if self.viewer_id is None:
            return None
        return f"https://www.idogcam.com/idogcamviewer.php?id={self.viewer_id}"


class CamSource(BaseModel):
    """A camera server that serves HLS like idogcam's viewer pages do."""
    host: str = ""  # e.g. https://example.viewidogcam.com:10000
    auth: str = ""  # the auth= value the public viewer page uses
    quality: int = 2
    cams: list[Cam] = Field(default_factory=list)

    def playlist_url(self, cam: Cam) -> str:
        return (f"{self.host}/++hls_mediaplaylist?&cameraNum={cam.camera_num}"
                f"&quality={self.quality}&auth={self.auth}")


class Schedule(BaseModel):
    """When the worker polls. Outside these windows it sleeps."""
    timezone: str = "America/Denver"
    days: list[str] = Field(default_factory=lambda: DAYS[:5])
    start: time = time(7, 0)
    end: time = time(19, 0)
    always_on: bool = False  # ignore the window (handy for testing)

    @field_validator("start", "end", mode="before")
    @classmethod
    def _pad_hour(cls, v):
        # Accept 7:30 as well as 07:30.
        if isinstance(v, str) and re.fullmatch(r"\d:\d\d(:\d\d)?", v.strip()):
            return "0" + v.strip()
        return v


class Poll(BaseModel):
    interval_seconds: float = 45
    warmup_timeout_seconds: float = 30  # how long to wait out a "Loading" card
    request_timeout_seconds: float = 20


class Detector(BaseModel):
    weights: str = "yolo11s.pt"
    conf: float = 0.25
    imgsz: int = 1280
    crop_padding: float = 0.15


class Identify(BaseModel):
    embed_model: str = "facebook/dinov2-small"
    # Below these label counts the model is a nearest-neighbour match to your
    # labelled crops; above them it is a trained classifier.
    min_positives: int = 15
    min_negatives: int = 15
    # Your dog appears at most once per frame, so other dogs in a frame that
    # has a "mine" crop are free negatives.
    frame_negatives: bool = True
    # The classifier's threshold is tuned on held-out data to hit this precision.
    target_precision: float = 0.9
    threshold: float | None = None  # set to override the tuned threshold
    retrain_every_labels: int = 25  # auto-retrain after this many new labels; 0 = off
    # Inverse regularization strengths (C) to try; the best by held-out AP wins.
    regularization: list[float] = Field(default_factory=lambda: [1, 3, 10, 30])


class Encode(BaseModel):
    """How clips are stored.

    copy  - the camera's own H.264 stream, untouched: no CPU, about 0.2 MB/s
    h264  - re-encoded and scaled: plays everywhere, roughly 3-5x smaller
    hevc  - smaller again, but not every browser plays it
    av1   - smallest; plays in current Chrome/Firefox/Safari; slowest to encode
    """
    codec: str = "h264"
    max_height: int = 720  # scale down to this height (0 = keep camera size)
    crf: int = 30  # quality: lower is better and bigger (x264 ~18-30, av1 ~25-45)
    preset: str = "veryfast"  # x264/x265 preset name; for av1 a number like "8"
    threads: int = 2


class Record(BaseModel):
    enabled: bool = True
    encode: Encode = Encode()
    max_concurrent: int = 2
    post_roll_seconds: float = 20  # keep recording this long after the last sighting
    max_clip_seconds: float = 90
    min_clip_seconds: float = 6
    check_every_segments: int = 2  # re-identify every N segments while recording
    # Stop a clip once the dog has been still this long (0 = never). "Still"
    # means the motion score between checks stays below still_motion.
    stop_when_still_seconds: float = 45
    still_motion: float = 0.08
    # After saving a clip, wait this long before recording the same cam again.
    cooldown_seconds: float = 600
    still_cooldown_seconds: float = 1800  # same, if the clip ended because the dog was still


class Cap(BaseModel):
    max_gb: float = 5
    max_days: float = 30


class Interest(BaseModel):
    """How "interesting" a clip is, for deciding what to prune first.

    interest = motion_weight * motion + score_weight * best_score
             + duration_weight * min(1, seconds / 60)
    then halved every age_half_life_days. Clips are pruned lowest-first.
    """
    motion_weight: float = 1.0
    score_weight: float = 0.3
    duration_weight: float = 0.2
    age_half_life_days: float = 4
    # Clips whose interest is below this are dropped as soon as they finish (0 = keep all).
    min_to_keep: float = 0.0


class ClipPolicy(Cap):
    max_gb: float = 20
    max_days: float = 14
    # "interest": prune the least interesting first; "oldest": plain FIFO.
    prune_order: str = "interest"
    interest: Interest = Interest()
    # Thumbs up/down say "is / isn't my dog" and feed training. Pinning is how
    # to keep a clip; set this to also never prune thumbs-up clips.
    keep_thumbs_up: bool = False
    thumbs_down: str = "delete"  # wrong-dog clips: "delete" at once, or "prune_first"


class FramePolicy(Cap):
    """Full frames are only context for labelling; training uses the crops."""
    max_gb: float = 3
    max_days: float = 7
    save: bool = True
    max_side: int = 960
    quality: int = 75


class Storage(BaseModel):
    data_dir: Path = Path("data")
    clips: ClipPolicy = ClipPolicy()
    unlabeled_crops: Cap = Cap()
    frames: FramePolicy = FramePolicy()
    crop_quality: int = 90
    # Hard ceiling over everything except labelled crops and pinned clips.
    total_max_gb: float = 35
    janitor_interval_seconds: float = 600


class Auth(BaseModel):
    """Login for the web UI. Off while password_hash is unset.

    Make a hash with `python -m dogcam hash-password`.
    """
    password_hash: str | None = None
    # Refuse to start without a password_hash. Set this wherever the UI is
    # reachable from the internet, so a missing secret can't leave it open.
    required: bool = False
    session_days: float = 30
    max_failures_per_client: int = 10  # per 15 minutes
    max_failures_total: int = 50  # per 15 minutes, across all clients


class Web(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    title: str = "Dogcam"
    auth: Auth = Auth()


class Config(BaseModel):
    source: CamSource = CamSource()
    schedule: Schedule = Schedule()
    poll: Poll = Poll()
    detector: Detector = Detector()
    identify: Identify = Identify()
    record: Record = Record()
    storage: Storage = Storage()
    web: Web = Web()


class _Loader(yaml.SafeLoader):
    """SafeLoader without YAML 1.1's base-60 numbers.

    Plain PyYAML reads an unquoted 19:00 as the integer 1140, which turns a
    schedule end of 7 pm into 00:19 UTC. Here times stay strings.
    """


_Loader.yaml_implicit_resolvers = {
    ch: [(tag, rx) for tag, rx in rs
         if tag not in ("tag:yaml.org,2002:int", "tag:yaml.org,2002:float")]
    for ch, rs in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:int", re.compile(r"^[-+]?(?:0|[1-9][0-9_]*|0x[0-9a-fA-F_]+|0o[0-7_]+)$"),
    list("-+0123456789"))
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?"
               r"|[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)"
               r"|\.[0-9_]+(?:[eE][-+]?[0-9]+)?"
               r"|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"),
    list("-+0123456789."))


def _yaml(text: str):
    return yaml.load(text, Loader=_Loader)  # noqa: S506 - a SafeLoader subclass


def _apply_env(raw: dict, env: dict[str, str]) -> dict:
    for key, val in env.items():
        if not key.startswith("DOGCAM__"):
            continue
        path = [p.lower() for p in key[len("DOGCAM__"):].split("__")]
        node = raw
        for p in path[:-1]:
            node = node.setdefault(p, {})
        node[path[-1]] = _yaml(val)
    return raw


def load(path: str | os.PathLike | None = None,
         env: dict[str, str] | None = None) -> Config:
    path = Path(path or os.environ.get("DOGCAM_CONFIG", "config.yaml"))
    raw = _yaml(path.read_text()) if path.exists() else {}
    return Config.model_validate(_apply_env(raw or {}, dict(os.environ if env is None else env)))
