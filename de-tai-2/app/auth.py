"""Login and roles (FR-22, FR-23, NFR-10).

Owner: Nhật Anh (N9). Accounts live in ``data/users.yaml`` with bcrypt password hashes only.
The ``user_id`` sent to Langfuse is a SHA-256 hash of the user name, not the name itself.

Add or change an account::

    python -m app.auth add <username> <role>      # asks for the password
"""

from __future__ import annotations

import getpass
import hashlib
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import bcrypt
import yaml

from app.config import PROJECT_ROOT, ROLES

USERS_FILE = PROJECT_ROOT / "data" / "users.yaml"


@dataclass(frozen=True)
class User:
    """An authenticated user.

    Attributes:
        username: Login name.
        user_id: Hashed username sent to Langfuse.
        role: ``employee``, ``manager`` or ``admin``.
        display_name: Name shown in the UI.
    """

    username: str
    user_id: str
    role: str = "employee"
    display_name: str = ""


def hash_username(username: str) -> str:
    """Return the pseudonymous user ID used in traces."""
    return "u_" + hashlib.sha256(username.strip().lower().encode("utf-8")).hexdigest()[:16]


def hash_password(password: str) -> str:
    """Return a bcrypt hash of ``password``."""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


@lru_cache(maxsize=4)
def _load(path: Path = USERS_FILE) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {str(k).lower(): v for k, v in (data.get("users") or {}).items()}


def authenticate(username: str, password: str) -> bool:
    """Check a username/password pair against the bcrypt hashes (Gradio ``auth`` callback)."""
    record = _load().get((username or "").strip().lower())
    if not record or not password:
        return False
    try:
        return bcrypt.checkpw(password.encode("utf-8"), str(record["password_hash"]).encode())
    except (KeyError, ValueError):
        return False


def get_user(username: str | None) -> User:
    """Return the user record; unknown users get the least-privileged ``employee`` role."""
    name = (username or "").strip().lower()
    record = _load().get(name, {})
    role = record.get("role", "employee")
    return User(
        username=name or "anonymous",
        user_id=hash_username(name or "anonymous"),
        role=role if role in ROLES else "employee",
        display_name=record.get("display_name", name or "anonymous"),
    )


def add_user(username: str, role: str, password: str, path: Path = USERS_FILE) -> None:
    """Create or update an account in ``users.yaml``."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    users = (data or {}).get("users") or {}
    users[username.lower()] = {
        "display_name": users.get(username.lower(), {}).get("display_name", username),
        "role": role,
        "password_hash": hash_password(password),
    }
    path.write_text(yaml.safe_dump({"users": users}, allow_unicode=True, sort_keys=False))
    _load.cache_clear()


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "add":
        add_user(sys.argv[2], sys.argv[3], getpass.getpass("Password: "))
        print("saved", USERS_FILE)
    else:
        print(__doc__)
