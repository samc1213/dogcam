"""Single-password login for the web UI.

* The config holds only a PBKDF2 hash (`python -m dogcam hash-password`).
* Sessions are signed cookies: "<expiry>.<hmac>". The HMAC key mixes a random
  per-install secret (data_dir/session_secret) with the password hash, so
  changing the password logs every session out.
* Failed logins are throttled per client and globally.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

ALGO = "pbkdf2_sha256"
ITERATIONS = 600_000
COOKIE = "dogcam_session"


def hash_password(password: str, iterations: int = ITERATIONS) -> str:
    # ':' separators, not '$', so the hash survives docker compose interpolation.
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return ":".join([ALGO, str(iterations), _b64(salt), _b64(dk)])


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, it, salt, want = stored.split(":")
    except ValueError:
        return False
    if algo != ALGO:
        return False
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), _unb64(salt), int(it))
    return hmac.compare_digest(dk, _unb64(want))


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


class Sessions:
    def __init__(self, password_hash: str, secret_file: Path, days: float):
        if not secret_file.exists():
            secret_file.parent.mkdir(parents=True, exist_ok=True)
            secret_file.write_text(secrets.token_hex(32))
        self.key = hashlib.sha256((secret_file.read_text().strip() + password_hash).encode()).digest()
        self.ttl = days * 86400

    def _sig(self, payload: str) -> str:
        return _b64(hmac.new(self.key, payload.encode(), hashlib.sha256).digest())

    def issue(self) -> str:
        exp = str(int(time.time() + self.ttl))
        return f"{exp}.{self._sig(exp)}"

    def valid(self, token: str | None) -> bool:
        if not token or "." not in token:
            return False
        exp, sig = token.split(".", 1)
        if not hmac.compare_digest(sig, self._sig(exp)):
            return False
        return exp.isdigit() and int(exp) > time.time()


class Throttle:
    """At most `per_client` failures per client and `total` overall per window."""

    def __init__(self, per_client: int = 10, total: int = 50, window: float = 900):
        self.per_client, self.total, self.window = per_client, total, window
        self.fails: dict[str, deque] = defaultdict(deque)
        self.all: deque = deque()
        self.lock = threading.Lock()

    def _trim(self, q: deque, now: float):
        while q and q[0] < now - self.window:
            q.popleft()

    def blocked(self, client: str) -> bool:
        now = time.time()
        with self.lock:
            q = self.fails[client]
            self._trim(q, now)
            self._trim(self.all, now)
            return len(q) >= self.per_client or len(self.all) >= self.total

    def fail(self, client: str):
        now = time.time()
        with self.lock:
            self.fails[client].append(now)
            self.all.append(now)
