"""Standalone zero-path-leak hygiene check for public artifacts and receipts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

__all__ = ["verify_zero_path_leaks"]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_zero_path_leaks(payload: Any) -> None:
    """Fail closed if any workstation-specific home path or OS username leaks into tracked artifacts."""
    text = payload if isinstance(payload, str) else json.dumps(payload, sort_keys=True)
    home_str = str(Path.home())
    home_user = Path.home().name
    sep = chr(47)
    forbidden = [
        sep + "Users" + sep,
        sep + "home" + sep,
        "C:" + chr(92) + "Users" + chr(92),
        home_str,
    ]
    if home_user and len(home_user) >= 3:
        forbidden.append(home_user)
    for token in forbidden:
        _require(token not in text, "Forbidden workstation path or username leak detected in artifact")
