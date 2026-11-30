"""Sign in with Google from the desktop app, through the system browser.

Google refuses to show its sign-in page inside an embedded web view (the app's window is one),
and gives a desktop app one supported way instead: open the user's own browser, and have Google
send it back to a loopback address the app listens on. The shell already listens on one.

1. The shell asks the pool for a nonce, and opens Google's consent page in the browser.
2. Google sends the browser back to the shell with a one-time code.
3. The shell swaps the code for an ID token and hands that to the pool, which checks it and
   issues a session. The token never reaches a page.

PKCE ties the code to the shell that asked for it, ``state`` ties the browser's return to a
sign-in this shell started, and the nonce ties the ID token to the pool it was requested for.
"""

from __future__ import annotations

import base64
import hashlib
import html
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlencode

CONSENT_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
CALLBACK_PATH = "/api/auth/google/callback"
# How long the browser has to come back.
PENDING_TTL_S = 600.0


class SignInError(Exception):
    pass


@dataclass(frozen=True)
class Pending:
    """A sign-in the browser has not come back from yet."""

    pool: str           # the coordinator it was started for, as the shell dials it
    verifier: str       # PKCE: proves to Google that the code is being redeemed by who asked
    client_id: str
    expires: float
    attempt: int = 0    # which sign-in of this shell it is: only the latest may sign the app in


def pkce_challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def redirect_uri(port: int) -> str:
    # The loopback address itself: "localhost" can resolve elsewhere or be firewalled.
    return f"http://127.0.0.1:{port}{CALLBACK_PATH}"


class SignIns:
    """The one sign-in this shell is waiting for, and how the last one ended.

    Only the latest attempt counts. Starting another, signing out or pointing the app at a
    different pool ends the one before it, including one whose browser has already come back
    and whose session the pool is still issuing: a late callback used to sign the app back in
    after the user had signed out."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._attempt = 0
        self._pending: Optional[tuple[str, Pending]] = None     # (state, sign-in) not yet redeemed
        self._outcome: dict = {"state": "idle", "message": ""}

    def begin(self, pool: str, nonce: str, client_id: str, port: int) -> str:
        """Record a new sign-in, in place of any before it, and return the consent page to open."""
        state, verifier = secrets.token_urlsafe(24), secrets.token_urlsafe(48)
        with self._lock:
            self._attempt += 1
            self._pending = (state, Pending(pool, verifier, client_id, time.time() + PENDING_TTL_S,
                                            self._attempt))
            self._outcome = {"state": "waiting", "message": ""}
        return CONSENT_URL + "?" + urlencode({
            "client_id": client_id,
            "redirect_uri": redirect_uri(port),
            "response_type": "code",
            "scope": "openid email profile",
            "code_challenge": pkce_challenge(verifier),
            "code_challenge_method": "S256",
            "state": state,
            "nonce": nonce,
            "prompt": "select_account",
        })

    def take(self, state: str) -> Optional[Pending]:
        """The sign-in the browser came back for, once, if it is still the one being waited for."""
        with self._lock:
            if not state or self._pending is None or self._pending[0] != state:
                return None
            pending, self._pending = self._pending[1], None
        return pending if pending.expires >= time.time() else None

    def current(self, pending: Pending) -> bool:
        """Is ``pending`` still the sign-in the user is waiting for?"""
        with self._lock:
            return pending.attempt == self._attempt

    def cancel(self) -> None:
        """The user signed out or the app left the pool: nothing started before now may sign in."""
        with self._lock:
            self._attempt += 1
            self._pending = None
            if self._outcome["state"] == "waiting":
                self._outcome = {"state": "idle", "message": ""}

    def finish(self, pending: Optional[Pending], ok: bool, message: str = "") -> None:
        """Record how ``pending`` ended (None: the attempt just begun), unless it was superseded:
        the window is then showing a newer attempt, or none."""
        with self._lock:
            if pending is None or pending.attempt == self._attempt:
                self._outcome = {"state": "done" if ok else "failed", "message": message}

    def outcome(self) -> dict:
        with self._lock:
            return dict(self._outcome)


def exchange_code(http, code: str, pending: Pending, client_secret: str, port: int) -> str:
    """Swap Google's one-time code for the ID token. ``http`` is a synchronous httpx-style client."""
    form = {
        "grant_type": "authorization_code",
        "code": code,
        "code_verifier": pending.verifier,
        "client_id": pending.client_id,
        "redirect_uri": redirect_uri(port),
    }
    if client_secret:
        form["client_secret"] = client_secret
    try:
        r = http.post(TOKEN_URL, data=form, timeout=15.0)
    except Exception as e:
        raise SignInError(f"Could not reach Google: {e}") from e
    try:
        data = r.json()
    except Exception:
        data = None
    if r.status_code != 200 or not isinstance(data, dict) or not isinstance(data.get("id_token"), str):
        why = data.get("error_description") or data.get("error") if isinstance(data, dict) else None
        raise SignInError(f"Google refused the sign-in{f' ({why})' if why else ''}.")
    return data["id_token"]


def result_page(ok: bool, message: str) -> str:
    """What the browser tab shows once it is back: the app's window is where things continue."""
    title = "You are signed in" if ok else "Sign-in did not finish"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>/compute · {html.escape(title)}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body {{ margin: 0; min-height: 100vh; display: grid; place-items: center; background: #0b0b0b;
         color: #f2f2f2; font: 16px/1.5 -apple-system, system-ui, sans-serif; }}
  main {{ max-width: 28rem; padding: 2rem; }}
  h1 {{ font-size: 1.5rem; margin: 0 0 .5rem; color: {"#d6ff00" if ok else "#ff6b5e"}; }}
  p {{ margin: 0; color: #b5b5b5; }}
</style></head>
<body><main><h1>{html.escape(title)}</h1><p>{html.escape(message)}</p></main></body></html>"""
