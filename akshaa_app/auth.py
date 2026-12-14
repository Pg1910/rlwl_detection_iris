"""
Accounts and sessions for Akshaa Infra.

Passwords are stored only as salted PBKDF2-SHA256 hashes in data/users.json. Sessions are a signed,
expiring cookie (HMAC-SHA256 with a random key kept in data/secret.key), HttpOnly and SameSite=Strict.

  python auth.py add <email> "<display name>"     # prompts for the password, never echoes or stores it in clear
"""
from __future__ import annotations

import base64, getpass, hashlib, hmac, json, os, secrets, sys, time
from pathlib import Path

DATA = Path(__file__).parent / "data"
USERS = DATA / "users.json"
KEY_FILE = DATA / "secret.key"
ITER = 310_000
SESSION_HOURS = 12


_KEY: bytes | None = None


def _key() -> bytes:
    global _KEY
    if _KEY is None:  # read once: every request checks the session
        DATA.mkdir(parents=True, exist_ok=True)
        if not KEY_FILE.exists():
            KEY_FILE.write_bytes(secrets.token_bytes(32))
        _KEY = KEY_FILE.read_bytes()
    return _KEY


def _users() -> dict:
    return json.loads(USERS.read_text()) if USERS.exists() else {}


def _hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ITER).hex()


def add_user(email: str, name: str, password: str):
    users = _users()
    salt = secrets.token_bytes(16)
    users[email.strip().lower()] = dict(name=name, salt=salt.hex(), hash=_hash(password, salt), iter=ITER,
                                         prefs=users.get(email.strip().lower(), {}).get("prefs", {}))
    DATA.mkdir(parents=True, exist_ok=True)
    USERS.write_text(json.dumps(users, indent=1))


def check(email: str, password: str) -> bool:
    u = _users().get(email.strip().lower())
    if not u:
        _hash(password, b"0" * 16)  # same work either way: no timing hint about which emails exist
        return False
    return hmac.compare_digest(u["hash"], hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(u["salt"]),
                                                              u.get("iter", ITER)).hex())


def user(email: str) -> dict | None:
    u = _users().get(email)
    return None if u is None else dict(email=email, name=u.get("name", email), prefs=u.get("prefs", {}))


def save_prefs(email: str, prefs: dict):
    users = _users()
    if email in users:
        users[email]["prefs"] = prefs
        USERS.write_text(json.dumps(users, indent=1))


def make_token(email: str) -> str:
    body = base64.urlsafe_b64encode(json.dumps([email, int(time.time()) + SESSION_HOURS * 3600]).encode()).decode()
    sig = hmac.new(_key(), body.encode(), hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


def read_token(token: str | None) -> str | None:
    if not token or "." not in token:
        return None
    body, sig = token.rsplit(".", 1)
    if not hmac.compare_digest(sig, hmac.new(_key(), body.encode(), hashlib.sha256).hexdigest()):
        return None
    try:
        email, exp = json.loads(base64.urlsafe_b64decode(body.encode()))
    except Exception:
        return None
    return email if exp > time.time() and email in _users() else None


class Throttle:
    """After 5 wrong passwords from one address, refuse for 60 seconds."""

    def __init__(self, limit=5, window=60):
        self.limit, self.window, self.fails = limit, window, {}

    def blocked(self, ip: str) -> int:
        n, t = self.fails.get(ip, (0, 0))
        left = int(t + self.window - time.time())
        return left if n >= self.limit and left > 0 else 0

    def fail(self, ip: str):
        n, t = self.fails.get(ip, (0, 0))
        self.fails[ip] = (1 if time.time() - t > self.window else n + 1, time.time())

    def ok(self, ip: str):
        self.fails.pop(ip, None)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "add":
        pw = os.environ.get("AKSHAA_NEW_PASSWORD") or getpass.getpass("Password: ")
        add_user(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else sys.argv[2].split("@")[0], pw)
        print(f"saved {sys.argv[2].lower()}")
    else:
        print(__doc__)
