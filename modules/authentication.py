"""User authentication, password handling, session & CSRF helpers (Module 1)."""

from __future__ import annotations

import re
import secrets
import sqlite3
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import Any

from flask import current_app, flash, g, redirect, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from modules.database import create_user, get_user_by_id, get_user_by_identifier

USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD_LENGTH = 8


def get_csrf_token() -> str:
    """Return or generate a per-session CSRF token."""
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_hex(32)
        session["_csrf_token"] = token
    return str(token)


def validate_csrf_token(submitted_token: str | None) -> bool:
    """Constant-time check of a submitted form CSRF token against session."""
    expected = session.get("_csrf_token")
    if not expected or not submitted_token:
        return False
    return secrets.compare_digest(str(expected), str(submitted_token))


def register_user(
    db_path: str | Path,
    full_name: str,
    username: str,
    email: str,
    password: str,
    confirm_password: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate inputs, hash password, and register a new user account."""
    full_name = full_name.strip()
    username = username.strip()
    email = email.strip().lower()

    if len(full_name) < 2:
        return None, "Full name must be at least 2 characters."
    if not USERNAME_PATTERN.match(username):
        return (
            None,
            "Username must be 3–32 characters using letters, numbers, '.', '_', or '-'.",
        )
    if not EMAIL_PATTERN.match(email):
        return None, "Please enter a valid email address."
    if len(password) < MIN_PASSWORD_LENGTH:
        return None, f"Password must be at least {MIN_PASSWORD_LENGTH} characters."
    if password != confirm_password:
        return None, "Passwords do not match."

    password_hash = generate_password_hash(password)
    try:
        user = create_user(
            db_path=db_path,
            full_name=full_name,
            username=username,
            email=email,
            password_hash=password_hash,
        )
        return user, None
    except sqlite3.IntegrityError:
        return None, "An account with that username or email already exists."


def authenticate_user(
    db_path: str | Path,
    identifier: str,
    password: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Verify user credentials by username or email."""
    identifier = identifier.strip()
    if not identifier or not password:
        return None, "Username/email and password are required."

    user = get_user_by_identifier(db_path, identifier)
    if not user or not check_password_hash(user["password_hash"], password):
        return None, "Invalid username/email or password."

    safe_user = {k: v for k, v in user.items() if k != "password_hash"}
    return safe_user, None


def login_user_session(user: dict[str, Any]) -> None:
    """Store authenticated user ID in Flask session and rotate CSRF token."""
    session.clear()
    session["user_id"] = int(user["id"])
    session["_csrf_token"] = secrets.token_hex(32)


def logout_user_session() -> None:
    """Clear the current authenticated session."""
    session.clear()


def load_logged_in_user() -> dict[str, Any] | None:
    """Load the logged-in user onto `flask.g.user` for the active request."""
    user_id = session.get("user_id")
    if user_id is None:
        g.user = None
        return None

    db_path = current_app.config["DATABASE_PATH"]
    user = get_user_by_id(db_path, int(user_id))
    if user is None:
        session.clear()
        g.user = None
        return None

    g.user = user
    return user


def login_required(view: Callable[..., Any]) -> Callable[..., Any]:
    """Redirect unauthenticated requests to the login page."""

    @wraps(view)
    def wrapped_view(*args: Any, **kwargs: Any) -> Any:
        if getattr(g, "user", None) is None:
            flash("Please log in to access LungVision AI.", "warning")
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)

    return wrapped_view
