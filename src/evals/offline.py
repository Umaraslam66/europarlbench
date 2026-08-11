"""Hard proof that a verification check made no network call.

The frozen-behaviour test suite must cost $0 and must never touch an API. Pointing
``OPENROUTER_API_KEY`` at a bogus sentinel only proves that a call *would* fail
loudly; it does not prove that none was attempted. This module closes the door
one level lower: once `block_network()` has run, any attempt to open a TCP
connection anywhere in the process raises `NetworkAccessBlocked` instead of
reaching the network, and the attempt is recorded so it can be reported.

Nothing the suite needs opens a socket. SQLite reads a local file, pandas reads
SQLite, the OEIL and manifesto texts are files under ``data/``, and the LLM
client is never constructed at all. So a blocked attempt is always a real
finding, never a false alarm.

Both belts are worn together: the Makefile also sets an invalid API key, so even
if this guard were removed the LLM client would abort on HTTP 401 rather than
spend anything.
"""

from __future__ import annotations

import socket

#: Every address something tried to reach after the guard went in.
_attempts: list[str] = []
_installed = False


class NetworkAccessBlocked(RuntimeError):
    """Something tried to open a connection inside a $0, offline check."""


def block_network() -> None:
    """Make every outbound TCP connection raise. Idempotent."""
    global _installed
    if _installed:
        return

    def _guard_connect(self, address, *args, **kwargs):
        _attempts.append(repr(address))
        raise NetworkAccessBlocked(
            f"network access is blocked in this check; something tried to reach {address!r}"
        )

    def _guard_create(address, *args, **kwargs):
        _attempts.append(repr(address))
        raise NetworkAccessBlocked(
            f"network access is blocked in this check; something tried to reach {address!r}"
        )

    socket.socket.connect = _guard_connect
    socket.socket.connect_ex = _guard_connect
    socket.create_connection = _guard_create
    _installed = True


def is_blocked() -> bool:
    """Whether the guard is installed in this process.

    Returns:
        True once `block_network()` has run. The guard is process-local and
        cannot be uninstalled, so this never goes back to False, and it says
        nothing about subprocesses.

    Note that `socket.socket.connect_ex` is patched to *raise* rather than
    return an errno. That deliberately breaks its normal contract — its whole
    point is to report failure as a return value — because a check that quietly
    saw a non-zero errno and moved on is exactly the silence this module exists
    to prevent. Inside the suite nothing calls it; if something ever does, it
    should be loud.
    """
    return _installed


def attempts() -> list[str]:
    """Addresses something tried to reach since the guard went in."""
    return list(_attempts)


def describe() -> str:
    if not _installed:
        return "network guard: NOT installed"
    if not _attempts:
        return "network guard: installed, 0 outbound connections attempted"
    return (
        f"network guard: installed, {len(_attempts)} outbound connection(s) BLOCKED: "
        + ", ".join(_attempts[:5])
    )
