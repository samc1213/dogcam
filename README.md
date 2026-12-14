# dogcam

Spot your dog on doggy-daycare webcams (the idogcam kind), keep short clips of
them, and get better at it the more you label.

- **Find dogs:** every 45 s, one frame per cam goes through a COCO-pretrained
  YOLO detector.
- **Find *your* dog:** each dog crop is embedded with DINOv2 and scored by a
  small classifier trained on your labels. Until there are enough labels it
  falls back to similarity to the crops you marked.
- **Record:** when your dog is confidently on a cam, that cam's stream is
  recorded until the dog leaves, holds still too long, or a length cap is hit,
  then saved as an MP4 (re-encoded to save space if you like).
- **Refine:** label crops in the web UI, or thumbs-up/down whole clips; the
  model retrains automatically every N labels or on demand.
- **Bounded storage:** clips, unlabelled crops and frames each have a size and
  age cap, plus an overall ceiling. Clips are pruned least-interesting first
  (motion, confidence, length, age). Labelled crops, the training set, are
  never pruned.

## Run it

```sh
cp config.example.yaml config.yaml   # fill in source: host, auth and cams
uv sync
uv run python -m dogcam worker       # polls, records, retrains, prunes
uv run python -m dogcam web          # http://localhost:8000
```

With Docker, one image serves both roles:

```yaml
services:
  worker:
    image: ghcr.io/samc1213/dogcam:latest
    command: python -m dogcam worker
    restart: unless-stopped
    volumes: [./config.yaml:/config/config.yaml:ro, ./data:/data]
  web:
    image: ghcr.io/samc1213/dogcam:latest
    restart: unless-stopped
    ports: ["8000:8000"]
    volumes: [./config.yaml:/config/config.yaml:ro, ./data:/data]
```

## Configure

Everything is in [`config.example.yaml`](config.example.yaml), with defaults and
notes. Any value can be overridden from the environment by its path, e.g.
`DOGCAM__STORAGE__CLIPS__MAX_GB=10` or `DOGCAM__SCHEDULE__ALWAYS_ON=true`.

`python -m dogcam config` prints the effective configuration.

## Login

Set a password before putting the UI on the internet:

```sh
python -m dogcam hash-password          # or: docker run --rm -it ghcr.io/samc1213/dogcam python -m dogcam hash-password
```

Put the output in `web.auth.password_hash` (or `DOGCAM__WEB__AUTH__PASSWORD_HASH`),
and set `web.auth.required: true` so the UI refuses to start if the hash is
ever missing. Only the hash is stored; sessions are signed cookies that last
`session_days`, and changing the password signs everyone out.

## Storage

All state lives in `storage.data_dir`:

| Path | What |
|---|---|
| `dogcam.db` | SQLite: crops (with embeddings and labels), frames, clips, models, sightings |
| `blobs/crops/` | dog crops: the training data |
| `blobs/frames/` | downscaled full frames, for context while labelling |
| `blobs/clips/`, `blobs/thumbs/` | recorded clips and their posters |
| `blobs/models/` | every trained model, versioned |

Back up the whole directory to keep your labels.

## Commands

| Command | |
|---|---|
| `worker` | the long-running poller/recorder |
| `web` | web UI and JSON API (`/api/docs`) |
| `train` | train a model from the current labels |
| `janitor` | enforce storage caps now |
| `config` | print the effective config |
| `hash-password` | make a `web.auth.password_hash` |
