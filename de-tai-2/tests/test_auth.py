"""Login and role tests (FR-22, FR-23, NFR-10)."""

from __future__ import annotations

from app import database
from app.auth import USERS_FILE, authenticate, get_user, hash_username


def test_correct_password_is_accepted():
    assert authenticate("an.nv", "employee123")
    assert authenticate("ADMIN", "admin123")  # user names are case-insensitive


def test_wrong_password_is_rejected():
    assert not authenticate("an.nv", "wrong")
    assert not authenticate("an.nv", "")
    assert not authenticate("nobody", "employee123")


def test_roles_are_loaded():
    assert get_user("an.nv").role == "employee"
    assert get_user("binh.tt").role == "manager"
    assert get_user("admin").role == "admin"
    assert get_user("unknown").role == "employee"


def test_user_id_is_hashed():
    user = get_user("binh.tt")
    assert user.user_id == hash_username("binh.tt")
    assert "binh" not in user.user_id


def test_users_file_has_no_plaintext_passwords():
    text = USERS_FILE.read_text(encoding="utf-8")
    for password in ("employee123", "manager123", "admin123"):
        assert password not in text
    assert text.count("$2b$") >= 3


def test_retrieve_filters_by_role_in_backend():
    employee = database.retrieve("salary bands", k=10, role=get_user("an.nv").role)
    manager = database.retrieve("salary bands", k=10, role=get_user("binh.tt").role)
    assert all(d.metadata["access"] == "all" for d in employee)
    assert any(d.metadata["access"] == "manager" for d in manager)
