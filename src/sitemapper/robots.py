from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Robots:
    """Parsed robots.txt rules for one user agent."""

    rules: tuple[tuple[bool, re.Pattern[str], int], ...] = ()
    crawl_delay: float | None = None
    sitemaps: tuple[str, ...] = ()

    @classmethod
    def parse(cls, text: str, user_agent: str) -> Robots:
        token = user_agent.split("/")[0].strip().lower()
        groups: list[tuple[list[str], list[tuple[str, str]]]] = []
        sitemaps: list[str] = []
        previous_was_agent = False
        for raw in text.lstrip("﻿").splitlines():
            line = raw.split("#", 1)[0].strip()
            if ":" not in line:
                continue
            field, _, value = line.partition(":")
            field, value = field.strip().lower(), value.strip()
            if field == "sitemap":
                sitemaps.append(value)
            elif field == "user-agent":
                if not previous_was_agent:
                    groups.append(([], []))
                groups[-1][0].append(value.lower())
            elif groups:
                groups[-1][1].append((field, value))
            previous_was_agent = field == "user-agent"
        chosen = _pick_group(groups, token)
        rules: list[tuple[bool, re.Pattern[str], int]] = []
        delay: float | None = None
        for field, value in chosen:
            if field in ("allow", "disallow") and value:
                rules.append((field == "allow", _compile(value), len(value)))
            elif field == "crawl-delay":
                try:
                    delay = float(value)
                except ValueError:
                    continue
        return cls(tuple(rules), delay, tuple(sitemaps))

    def allowed(self, path: str) -> bool:
        """Longest matching pattern wins; Allow wins a tie; no match means allowed."""
        best_len, verdict = -1, True
        for allow, pattern, length in self.rules:
            if pattern.match(path) and (length > best_len or (length == best_len and allow)):
                best_len, verdict = length, allow
        return verdict


def _pick_group(
    groups: list[tuple[list[str], list[tuple[str, str]]]], token: str
) -> list[tuple[str, str]]:
    for agents, rules in groups:
        if any(a != "*" and a in token for a in agents):
            return rules
    for agents, rules in groups:
        if "*" in agents:
            return rules
    return []


def _compile(pattern: str) -> re.Pattern[str]:
    anchored = pattern.endswith("$")
    body = pattern[:-1] if anchored else pattern
    regex = ".*".join(re.escape(part) for part in body.split("*"))
    return re.compile(regex + ("$" if anchored else ""))
