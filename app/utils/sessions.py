from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import xml.etree.ElementTree as ET

import requests

SESSIONS_URL = "https://www.althingi.is/altext/xml/loggjafarthing/"
MAX_AGE_S = 24 * 3600  # refresh the session list daily so new sessions show up
RETRY_AFTER_S = 3600  # after a failed refresh, keep using the stale file for an hour
_last_failed_refresh = 0.0


def _cache_path() -> Path:
    root = Path(__file__).resolve().parents[2]
    return root / "data" / "cache" / "loggjafarthing.xml"


def _parse(text: str) -> Optional[ET.Element]:
    try:
        return ET.fromstring(text)
    except Exception:
        return None


def _load_xml() -> Optional[ET.Element]:
    global _last_failed_refresh
    path = _cache_path()
    cached = path.read_text(encoding="utf-8", errors="replace") if path.exists() else None
    fresh = cached is not None and time.time() - path.stat().st_mtime < MAX_AGE_S
    if fresh or (cached is not None and time.time() - _last_failed_refresh < RETRY_AFTER_S):
        root = _parse(cached)
        if root is not None:
            return root
    try:
        headers = {"User-Agent": os.environ.get("THINGID_USER_AGENT") or "thingid-web/1.0 (python-requests)"}
        resp = requests.get(SESSIONS_URL, timeout=15, headers=headers)
        resp.raise_for_status()
        root = _parse(resp.text)
        if root is None or not any(_tag(n) == "þing" for n in root.iter()):
            raise ValueError("no <þing> in response")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(resp.text, encoding="utf-8")
        return root
    except Exception:
        _last_failed_refresh = time.time()
        return _parse(cached) if cached is not None else None


def _tag(node: ET.Element) -> str:
    tag = node.tag
    return tag.split("}", 1)[1] if "}" in tag else tag


def load_sessions() -> List[Dict[str, Any]]:
    root = _load_xml()
    if root is None:
        return []
    sessions: List[Dict[str, Any]] = []
    for node in root.iter():
        if _tag(node) != "þing":
            continue
        num_raw = node.attrib.get("númer") or node.attrib.get("numer")
        try:
            num = int(num_raw)
        except Exception:
            continue
        period = None
        start = None
        end = None
        for child in list(node):
            ctag = _tag(child)
            if ctag == "tímabil":
                period = (child.text or "").strip() or None
            elif ctag == "þingsetning":
                start = (child.text or "").strip() or None
            elif ctag == "þinglok":
                end = (child.text or "").strip() or None
        sessions.append({
            "number": num,
            "period": period,
            "start": start,
            "end": end,
        })
    sessions.sort(key=lambda s: s["number"], reverse=True)
    return sessions
