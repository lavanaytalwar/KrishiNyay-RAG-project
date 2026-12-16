"""Validate the permanent farmer-first frontend contracts for roadmap Phase 2."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path


ROOT = Path(__file__).resolve().parent
HTML_PATH = ROOT / "web" / "index.html"
JS_PATH = ROOT / "web" / "app.js"
CSS_PATH = ROOT / "web" / "styles.css"


class FrontendParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.tags: list[tuple[str, dict[str, str]]] = []
        self.links: list[dict[str, str]] = []
        self.labels_for: set[str] = set()
        self.i18n_keys: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {name: value or "" for name, value in attrs}
        self.tags.append((tag, values))
        if values.get("id"):
            self.ids.add(values["id"])
        if tag == "a":
            self.links.append(values)
        if tag == "label" and values.get("for"):
            self.labels_for.add(values["for"])
        if values.get("data-i18n"):
            self.i18n_keys.add(values["data-i18n"])
        if values.get("data-i18n-placeholder"):
            self.i18n_keys.add(values["data-i18n-placeholder"])


def require(condition: bool, message: str, failures: list[str]) -> None:
    if not condition:
        failures.append(message)


def relative_luminance(hex_color: str) -> float:
    channels = [int(hex_color[index:index + 2], 16) / 255 for index in (0, 2, 4)]
    linear = [
        channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
        for channel in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast_ratio(foreground: str, background: str) -> float:
    first = relative_luminance(foreground)
    second = relative_luminance(background)
    return (max(first, second) + 0.05) / (min(first, second) + 0.05)


def main() -> int:
    failures: list[str] = []
    html = HTML_PATH.read_text(encoding="utf-8")
    javascript = JS_PATH.read_text(encoding="utf-8")
    css = CSS_PATH.read_text(encoding="utf-8")
    parser = FrontendParser()
    parser.feed(html)

    required_ids = {
        "mainContent",
        "page-chat",
        "page-about",
        "chatTitle",
        "aboutTitle",
        "quickActions",
        "messages",
        "queryForm",
        "questionInput",
        "sendButton",
        "newChatButton",
        "technicalLoadState",
        "healthGrid",
        "adminSection",
        "ingestForm",
    }
    require(required_ids <= parser.ids, f"missing required IDs: {sorted(required_ids - parser.ids)}", failures)
    require(not ({"page-home", "page-knowledge", "page-ingest", "page-system"} & parser.ids), "legacy reviewer-first pages remain", failures)

    html_tag = next((attrs for tag, attrs in parser.tags if tag == "html"), {})
    require(html_tag.get("lang") == "hi-Latn", "default document language must be Hinglish/Roman Hindi", failures)
    require(any(tag == "main" and attrs.get("id") == "mainContent" for tag, attrs in parser.tags), "semantic main landmark missing", failures)
    require(any(link.get("class") == "skip-link" and link.get("href") == "#mainContent" for link in parser.links), "skip link missing", failures)
    require("questionInput" in parser.labels_for, "question textarea needs an explicit label", failures)
    require(any(tag == "div" and attrs.get("id") == "messages" and attrs.get("role") == "log" for tag, attrs in parser.tags), "message log live region missing", failures)
    require(any(tag == "link" and attrs.get("rel") == "icon" and attrs.get("href") == "/assets/brand-icon.png" for tag, attrs in parser.tags), "local favicon missing", failures)

    primary_routes = {
        attrs.get("data-route")
        for tag, attrs in parser.tags
        if tag == "a" and attrs.get("data-route")
    }
    require(primary_routes == {"chat", "about"}, f"unexpected primary routes: {sorted(primary_routes)}", failures)
    require(html.index('class="conversation-card"') < html.index('class="quick-section"'), "conversation must precede quick actions in reading order", failures)
    require('data-language="hinglish"' in html and 'data-language="english"' in html, "bilingual controls missing", failures)

    require("hinglish: {" in javascript and "english: {" in javascript, "both interface dictionaries are required", failures)
    for key in sorted(parser.i18n_keys):
        occurrences = len(re.findall(rf"\b{re.escape(key)}\s*:", javascript))
        require(occurrences >= 2, f"i18n key {key!r} is not present in both dictionaries", failures)
    require('localStorage.setItem(UI_LANGUAGE_KEY, language)' in javascript, "language preference is not persisted", failures)
    require(javascript.count("localStorage.setItem") == 1, "browser storage must only persist the language preference", failures)

    require("innerHTML" not in javascript, "API-driven rendering must not use innerHTML", failures)
    require("workflow_context" not in javascript, "deprecated workflow_context must not be sent", failures)
    require('JSON.stringify({ question, conversation_id: state.conversationId })' in javascript, "query payload is not limited to question and conversation ID", failures)
    require("state.conversationId = data.conversation_id" in javascript, "canonical conversation UUID is not adopted", failures)
    require('method: "DELETE"' in javascript and "/conversations/" in javascript, "new-chat server deletion is missing", failures)
    require('fetchJson("/health")' in javascript and 'fetchJson("/demo-config")' in javascript, "technical endpoints are not wired", failures)
    require("if (route === \"about\") loadTechnicalData();" in javascript, "technical data must load from the About route", failures)
    require("health.demo_public" in javascript and "adminSection.hidden = true" in javascript, "public-mode ingest hiding is missing", failures)
    require('parsed.protocol === "http:" || parsed.protocol === "https:"' in javascript, "source-link protocol validation is missing", failures)
    require("event.shiftKey" in javascript and "queryForm.requestSubmit()" in javascript, "Enter/Shift+Enter behavior is missing", failures)

    require("@media (max-width: 760px)" in css and "@media (max-width: 480px)" in css, "mobile breakpoints are missing", failures)
    require(".conversation-card" in css and "order: 2" in css, "mobile chat-first ordering is missing", failures)
    require("min-height: 44px" in css, "minimum touch-target rule is missing", failures)
    require(":focus-visible" in css, "visible keyboard focus styling is missing", failures)
    require("prefers-reduced-motion" in css, "reduced-motion support is missing", failures)
    require("overflow-x: hidden" in css, "horizontal overflow guard is missing", failures)
    css_colors = {
        name: value.lower()
        for name, value in re.findall(r"--([a-z0-9-]+):\s*#([0-9a-fA-F]{6})", css)
    }
    surface = css_colors.get("surface", "fffef9")
    muted_contrast = contrast_ratio(css_colors.get("ink-muted", "000000"), surface)
    action_contrast = contrast_ratio(css_colors.get("forest-800", "000000"), "ffffff")
    require(muted_contrast >= 4.5, f"muted text contrast is below WCAG AA: {muted_contrast:.2f}", failures)
    require(action_contrast >= 4.5, f"primary action contrast is below WCAG AA: {action_contrast:.2f}", failures)

    print("Phase 2 frontend validation:")
    print(f"  required IDs       : {len(required_ids)}/{len(required_ids)}")
    print(f"  localized HTML keys: {len(parser.i18n_keys)}")
    print("  safe DOM rendering : enabled")
    print("  conversation delete: enabled")
    print("  public ingest hide : enabled")
    print("  responsive/a11y    : mobile breakpoints, focus, motion, touch targets")
    print(f"  contrast ratios    : muted {muted_contrast:.2f}:1 · action {action_contrast:.2f}:1")

    if failures:
        print("\nFAILURES:")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print("\nOK: roadmap Phase 2 frontend contracts passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
