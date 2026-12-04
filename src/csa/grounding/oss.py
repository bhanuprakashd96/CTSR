"""Open-source facts from the projects' own registries: PyPI and GitHub."""

from __future__ import annotations

import asyncio
import re
from typing import Any

import httpx

PYPI_URL = "https://pypi.org/pypi/{name}/json"
PYPI_PAGE = "https://pypi.org/project/{name}/"
GITHUB_API = "https://api.github.com/repos/{repo}"
GITHUB_PAGE = "https://github.com/{repo}"
PYPI_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
GITHUB_REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
GITHUB_HEADERS = {"Accept": "application/vnd.github+json"}


def _json(response: httpx.Response) -> Any:
    response.raise_for_status()
    return response.json()


class OssClient:
    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def pypi(self, name: str) -> dict[str, Any]:
        """Latest version, its release date and licence of a PyPI project."""
        if not PYPI_NAME.match(name):
            raise ValueError(f"not a PyPI project name: {name!r}")
        data = _json(await self._client.get(PYPI_URL.format(name=name)))
        info = data["info"]
        version = info["version"]
        files = data.get("releases", {}).get(version) or data.get("urls") or []
        return {
            "name": info["name"],
            "latest_version": version,
            "released_at": files[0].get("upload_time_iso_8601") if files else None,
            "license": info.get("license_expression") or info.get("license") or None,
            "source_url": PYPI_PAGE.format(name=name),
        }

    async def github(self, owner_repo: str) -> dict[str, Any]:
        """Last commit date, stars, open issues and licence of a GitHub repository."""
        if not GITHUB_REPO.match(owner_repo):
            raise ValueError(f"not an owner/repo: {owner_repo!r}")
        url = GITHUB_API.format(repo=owner_repo)
        repo, commits = await asyncio.gather(
            self._client.get(url, headers=GITHUB_HEADERS),
            self._client.get(f"{url}/commits", params={"per_page": 1}, headers=GITHUB_HEADERS),
        )
        repo_data, commit_list = _json(repo), _json(commits)
        last = commit_list[0]["commit"]["committer"]["date"] if commit_list else None
        return {
            "repo": repo_data["full_name"],
            "last_commit_at": last,
            "stars": repo_data["stargazers_count"],
            "open_issues": repo_data["open_issues_count"],
            "license": (repo_data.get("license") or {}).get("spdx_id"),
            "archived": repo_data.get("archived", False),
            "source_url": GITHUB_PAGE.format(repo=owner_repo),
        }
