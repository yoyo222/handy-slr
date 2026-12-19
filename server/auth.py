"""Local accounts, stored as bcrypt hashes in server/data/users.json."""

import json
import logging
from pathlib import Path

import bcrypt

from handy.storage import DATA_DIR, safe_name

USERS_FILE = DATA_DIR / "users.json"

log = logging.getLogger("handy")


class Accounts:
    def __init__(self, path: Path = USERS_FILE):
        self.path = path
        self.users: dict[str, str] = json.loads(path.read_text()) if path.exists() else {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.users))

    def verify(self, username: str, password: str) -> bool:
        hashed = self.users.get(username)
        return hashed is not None and bcrypt.checkpw(password.encode(), hashed.encode())

    def create(self, username: str, password: str) -> bool:
        try:
            username = safe_name(username)
        except ValueError:
            return False
        if username in self.users or not password:
            return False
        self.users[username] = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
        self._save()
        return True


class LoginSession:
    """Authentication state of one websocket connection."""

    def __init__(self, accounts: Accounts):
        self.accounts = accounts
        self.user: str | None = None
        self.remember_me = False
        self.functions = {"login": self.login, "signup": self.signup}

    def _accept(self, username: str, remember_me: bool) -> bool:
        self.user = username
        self.remember_me = remember_me
        return True

    def login(self, username: str, password: str, rememberMe: bool = False) -> bool:
        log.info("login attempt: %s", username)
        return self.accounts.verify(username, password) and self._accept(username, rememberMe)

    def signup(self, username: str, password: str, rememberMe: bool = False) -> bool:
        log.info("signup attempt: %s", username)
        return self.accounts.create(username, password) and self._accept(username.strip(), rememberMe)
