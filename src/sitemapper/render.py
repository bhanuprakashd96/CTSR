from __future__ import annotations

from html.parser import HTMLParser
from types import TracebackType
from typing import Any

from sitemapper.models import MapConfig, RenderUnavailable

INSTALL_HINT = "uv sync --extra render && playwright install chromium"
SPA_MOUNT_IDS = frozenset({"root", "app", "__next"})
MIN_BODY_CHARS = 200
_SKIPPED_TAGS = frozenset({"script", "style", "noscript", "template"})


class _ShellProbe(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.has_mount = False
        self.text_chars = 0
        self._in_body = False
        self._skipping = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "body":
            self._in_body = True
        if tag in _SKIPPED_TAGS:
            self._skipping += 1
        if dict(attrs).get("id") in SPA_MOUNT_IDS:
            self.has_mount = True

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIPPED_TAGS and self._skipping:
            self._skipping -= 1

    def handle_data(self, data: str) -> None:
        if self._in_body and not self._skipping:
            self.text_chars += len(data.strip())


def needs_render(html: str) -> bool:
    """True for an almost empty body with an SPA mount element (`root`, `app`, `__next`)."""
    probe = _ShellProbe()
    probe.feed(html)
    return probe.has_mount and probe.text_chars < MIN_BODY_CHARS


class PlaywrightRenderer:
    """Headless-Chromium renderer; Playwright is imported only when entered."""

    def __init__(self, config: MapConfig) -> None:
        self._config = config
        self._playwright: Any = None
        self._browser: Any = None

    async def __aenter__(self) -> PlaywrightRenderer:
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise RenderUnavailable(INSTALL_HINT) from exc
        self._playwright = await async_playwright().start()
        try:
            self._browser = await self._playwright.chromium.launch()
        except Exception as exc:
            await self._playwright.stop()
            raise RenderUnavailable(INSTALL_HINT) from exc
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._browser is not None:
            await self._browser.close()
        if self._playwright is not None:
            await self._playwright.stop()

    async def html(self, url: str) -> str | None:
        """Rendered DOM after `networkidle`, or None when the page fails to load in time."""
        page = await self._browser.new_page(user_agent=self._config.user_agent)
        try:
            await page.goto(
                url, wait_until="networkidle", timeout=self._config.page_timeout_s * 1000
            )
            content: str = await page.content()
            return content
        except Exception:
            return None
        finally:
            await page.close()
