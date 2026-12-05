from __future__ import annotations

import re
from datetime import UTC, datetime
from urllib.parse import parse_qsl, urlencode, urlsplit

from sitemapper.models import Scope

_NOISE_PARAMS = frozenset({"hl", "authuser", "wt.mc_id", "toc", "bc", "tabs", "pivots", "context"})
_LOCALE_RE = re.compile(r"^[a-z]{2}([-_][a-z]{4})?[-_][a-z]{2}$", re.IGNORECASE)
_DEFAULT_PORTS = {80, 443}
_HOST_ALIASES = {"cloud.google.com": "docs.cloud.google.com"}
_LEARN_HOST = "learn.microsoft.com"


def _keep_param(name: str) -> bool:
    lowered = name.lower()
    return lowered not in _NOISE_PARAMS and not lowered.startswith("utm_")


def normalise(url: str) -> str:
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").lower()
    if parts.port and parts.port not in _DEFAULT_PORTS:
        host = f"{host}:{parts.port}"
    path = parts.path
    if path.endswith("/index.html"):
        path = path[: -len("/index.html")]
    path = path.rstrip("/")
    query = urlencode(sorted(p for p in parse_qsl(parts.query) if _keep_param(p[0])))
    return f"https://{host}{path}" + (f"?{query}" if query else "")


def canonical_key(url: str, *, default_locale: str = "en-us") -> str:
    parts = urlsplit(normalise(url))
    host = _HOST_ALIASES.get(parts.hostname or "", parts.netloc)
    path = parts.path
    if host == _LEARN_HOST and (path == "/azure" or path.startswith("/azure/")):
        path = f"/{default_locale}{path}"
    return f"https://{host}{path}" + (f"?{parts.query}" if parts.query else "")


def locale_of(url: str) -> str | None:
    segment = urlsplit(url).path.lstrip("/").split("/", 1)[0]
    return segment.lower() if _LOCALE_RE.match(segment) else None


def site_of(url: str) -> str:
    return (urlsplit(url).hostname or "").lower()


def _same_locale(a: str, b: str) -> bool:
    return a.lower().replace("_", "-") == b.lower().replace("_", "-")


def _host_in_scope(host: str, root_host: str, mode: str) -> bool:
    if mode == "subdomains":
        return host == root_host or host.endswith("." + root_host)
    return host == root_host


def in_scope(url: str, scope: Scope) -> bool:
    key = urlsplit(canonical_key(url))
    root = urlsplit(canonical_key(scope.root))
    if not _host_in_scope(key.hostname or "", root.hostname or "", scope.mode):
        return False
    if scope.mode == "root_path" and not (
        key.path == root.path or key.path.startswith(root.path + "/")
    ):
        return False
    if scope.locale and (found := locale_of(url)) and not _same_locale(found, scope.locale):
        return False
    if scope.include and not any(part in key.path for part in scope.include):
        return False
    return not any(part in key.path for part in scope.exclude)


def parse_lastmod(text: str | None) -> datetime | None:
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
