"""Bind the shared, self-contained browser sign-in end page."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import re
from functools import cache
from pathlib import Path
from urllib.parse import urlsplit

from dinkster_store.primitives import read_bytes, read_text

from .frontend import discover_frontend_bundle


def browser_return_url(origin: str | None, request_origin: str, *, same_origin: bool) -> str | None:
    if origin is None or (origin != request_origin and not same_origin):
        return None
    try:
        parsed = urlsplit(origin)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
            or any(ord(character) <= 32 for character in origin)
        ):
            return None
        _ = parsed.port
    except ValueError:
        return None
    return origin + "/"


@cache
def _template() -> tuple[str, str]:
    bundle = discover_frontend_bundle()
    site = (
        bundle / "site"
        if bundle is not None and (bundle / "site" / "manifest.json").is_file()
        else Path(__file__).resolve().parents[3] / "Dinkster-Frontend/packages/site/dist"
    )
    manifest = json.loads(read_text(site / "manifest.json", encoding="utf-8"))
    raw = read_bytes(site / "callback.html")
    if (
        manifest.get("format") != "dinkster.site/1"
        or manifest.get("files", {}).get("callback.html") != hashlib.sha256(raw).hexdigest()
        or manifest.get("callback", {}).get("template") != "callback.html"
    ):
        raise ValueError("Invalid sign-in page bundle")
    template = raw.decode("utf-8")
    csp = manifest["callback"]["csp"]
    style = re.search(r"<style>(.*?)</style>", template, re.DOTALL)
    expected = (
        "default-src 'none'; script-src 'none'; connect-src 'none'; style-src 'sha256-"
        + base64.b64encode(hashlib.sha256(style[1].encode()).digest()).decode()
        + "'; img-src data:; font-src data:; base-uri 'none'; form-action 'none'"
        if style is not None
        else None
    )
    if csp != expected or f'content="{csp}"' not in template:
        raise ValueError("Invalid sign-in page policy")
    return template, csp


def sign_in_page(
    heading: str, message: str, return_url: str | None = None
) -> tuple[bytes, dict[str, str]]:
    template, csp = _template()
    if return_url is None:
        template, count = re.subn(
            r'<a\b[^>]*href="__CALLBACK_RETURN_URL__"[^>]*>.*?</a>',
            "",
            template,
            flags=re.DOTALL,
        )
        if count != 1:
            raise ValueError("Sign-in page has no optional return link")
    values = {
        "__CALLBACK_HEADING__": heading,
        "__CALLBACK_MESSAGE__": message,
        "__CALLBACK_RETURN_LABEL__": "Return to Dinkster",
        "__CALLBACK_RETURN_URL__": return_url or "",
    }
    body = re.sub(
        r"__CALLBACK_[A-Z_]+__", lambda match: html.escape(values[match[0]], quote=True), template
    )
    return body.encode("utf-8"), {
        "Content-Type": "text/html; charset=utf-8",
        "Cache-Control": "no-store",
        "Referrer-Policy": "no-referrer",
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": csp + "; frame-ancestors 'none'",
    }
