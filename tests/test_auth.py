import pytest
from fastapi.testclient import TestClient

from dogcam import auth, config
from dogcam.store import Store
from dogcam.web import create_app

PW = "correct horse battery"
HASH = auth.hash_password(PW, iterations=1000)  # fast for tests


def client(tmp_path, password_hash=HASH, **auth_kw):
    cfg = config.Config.model_validate({"web": {"auth": {"password_hash": password_hash, **auth_kw}}})
    return TestClient(create_app(cfg, Store(tmp_path)), follow_redirects=False)


def login(c, pw=PW, nxt="/"):
    return c.post("/login", data={"password": pw, "next": nxt})


def test_hash_roundtrip():
    assert auth.verify_password(PW, HASH)
    assert not auth.verify_password("nope", HASH)
    assert not auth.verify_password(PW, "garbage")
    assert ":" in HASH and "$" not in HASH  # safe inside docker compose


def test_everything_needs_login(tmp_path):
    c = client(tmp_path)
    r = c.get("/label?x=1")
    assert r.status_code == 303 and r.headers["location"] == "/login?next=/label%3Fx%3D1"
    for path in ["/api/status", "/media/crops/x.jpg", "/openapi.json", "/api/docs"]:
        assert c.get(path).status_code in (401, 303), path
    assert c.post("/api/train").status_code == 401
    assert c.get("/login").status_code == 200


def test_login_flow(tmp_path):
    c = client(tmp_path)
    r = login(c, "wrong")
    assert r.status_code == 401 and "Wrong password" in r.text
    r = login(c, nxt="/label")
    assert r.status_code == 303 and r.headers["location"] == "/label"
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie
    assert c.get("/api/status").status_code == 200
    assert c.get("/").status_code == 200
    c.post("/logout")
    assert c.get("/api/status").status_code == 401


def test_secure_cookie_behind_https_proxy(tmp_path):
    c = client(tmp_path)
    r = c.post("/login", data={"password": PW}, headers={"X-Forwarded-Proto": "https"})
    assert "secure" in r.headers["set-cookie"].lower()


@pytest.mark.parametrize("nxt", ["https://evil.example/", "//evil.example/", "javascript:alert(1)"])
def test_no_open_redirect(tmp_path, nxt):
    r = login(client(tmp_path), nxt=nxt)
    assert r.headers["location"] == "/"


def test_throttle(tmp_path):
    c = client(tmp_path, max_failures_per_client=3)
    for _ in range(3):
        assert login(c, "wrong").status_code == 401
    assert login(c).status_code == 429  # even the right password, until the window passes
    other = c.post("/login", data={"password": PW}, headers={"X-Real-IP": "10.0.0.9"})
    assert other.status_code == 303


def test_password_change_ends_sessions(tmp_path):
    c = client(tmp_path)
    token = login(c).cookies.get(auth.COOKIE) or c.cookies.get(auth.COOKIE)
    c2 = client(tmp_path, password_hash=auth.hash_password("a new password", iterations=1000))
    c2.cookies.set(auth.COOKIE, token)
    assert c2.get("/api/status").status_code == 401


def test_tampered_or_expired_cookie(tmp_path):
    s = auth.Sessions(HASH, tmp_path / "secret", days=1)
    t = s.issue()
    assert s.valid(t)
    exp, sig = t.split(".")
    assert not s.valid(f"{int(exp) + 999}.{sig}")
    assert not s.valid(f"1.{s._sig('1')}")  # expired in 1970
    assert not s.valid(None) and not s.valid("junk")


def test_required_without_hash_refuses_to_start(tmp_path):
    with pytest.raises(SystemExit):
        client(tmp_path, password_hash=None, required=True)


def test_no_hash_means_open(tmp_path):
    c = client(tmp_path, password_hash=None)
    assert c.get("/api/status").status_code == 200


def test_last_seen_needs_confirmation_and_skips_not_mine(tmp_path):
    import numpy as np
    from dogcam.web import last_confirmed_sighting
    st = Store(tmp_path)
    e = np.ones(4, np.float32)
    add = lambda key, t, cam, score, label=None: st.add_crop(key, t, cam, "f" + key, (0, 0, 1, 1), 0.9,
                                                            b"x", e, score, label=label)
    add("a", 1000, "Room A", 0.95)              # confirmed by b
    add("b", 1060, "Room A", 0.90)
    add("lone", 5000, "Room B", 0.99)           # one-frame false alarm: no partner
    add("nope", 6000, "Room C", 0.99, "not")    # labelled not mine
    add("nope2", 6050, "Room C", 0.99)          # its only partner is labelled not mine
    assert last_confirmed_sighting(st, 0.8)["key"] == "b"
    add("me", 4000, "Room D", 0.10, "mine")     # a "mine" label counts on its own
    assert last_confirmed_sighting(st, 0.8)["key"] == "me"


def test_last_seen_does_not_rescan_unlabelled_crops(tmp_path):
    from dogcam.web import last_confirmed_sighting
    st = Store(tmp_path)
    queries = []
    st.db.set_trace_callback(queries.append)
    last_confirmed_sighting(st, 0.8)
    st.db.set_trace_callback(None)
    plan = " ".join(r["detail"] for r in st.db.execute("EXPLAIN QUERY PLAN " + queries[0]))
    assert "crops_cam_t (cam=? AND t>? AND t<?)" in plan
    assert "crops_label" not in plan
