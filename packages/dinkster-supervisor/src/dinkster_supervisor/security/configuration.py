"""Startup authentication options shared by public listeners and engines."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

from .auth import (
    Authenticator,
    AuthError,
    CompositeAuthenticator,
    TokenAuthenticator,
    load_authenticator,
)
from .machine_access import ACCESS_LEVELS


def parse_positive_float(value: str) -> float:
    """Parse one finite positive float for an argparse option."""
    try:
        parsed = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a number") from None
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return parsed


def add_entry_arguments(parser: argparse.ArgumentParser) -> None:
    # Entry and engine parsers have different option sets, so abbreviations
    # would let the same command select different authentication settings.
    parser.allow_abbrev = False
    parser.add_argument(
        "--auth",
        metavar="PATH",
        help="accept static Bearer credentials from PATH for inbound API access "
        "(default: off; <library-root>/auth.toml is the conventional location)",
    )
    parser.add_argument(
        "--machine-access",
        choices=sorted(ACCESS_LEVELS),
        help="save who may hold machine permissions (default: stored level, "
        "or this-computer-only on first use); "
        "ordinary project use remains separate; open is not recommended",
    )
    parser.add_argument(
        "--identity-jwks-url",
        default=os.environ.get("DINKSTER_IDENTITY_JWKS_URL", ""),
        metavar="URL",
        help="identity-service JWKS endpoint (default: $DINKSTER_IDENTITY_JWKS_URL)",
    )
    parser.add_argument(
        "--user-session-freshness-seconds",
        type=parse_positive_float,
        default=600,
        help="how long a verified human JWT keeps delegations usable (default: 600 seconds)",
    )
    parser.add_argument(
        "--identity-issuer",
        default=os.environ.get("DINKSTER_IDENTITY_ISSUER", ""),
        metavar="URL",
        help="expected identity-service token issuer (default: $DINKSTER_IDENTITY_ISSUER)",
    )
    parser.add_argument(
        "--identity-audience",
        default=os.environ.get("DINKSTER_IDENTITY_AUDIENCE", ""),
        metavar="AUDIENCE",
        help="expected identity-service token audience (default: $DINKSTER_IDENTITY_AUDIENCE)",
    )
    parser.add_argument(
        "--identity-owner-scope",
        default=os.environ.get("DINKSTER_IDENTITY_OWNER_SCOPE", ""),
        metavar="SCOPE",
        help="identity scope this engine belongs to, such as project:<id>; only its "
        "administrators change settings and deployment secrets "
        "(default: $DINKSTER_IDENTITY_OWNER_SCOPE; unset means no identity account does)",
    )


def configured_authenticator(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> Authenticator | None:
    identity_values = (args.identity_jwks_url, args.identity_issuer, args.identity_audience)
    if any(identity_values) and not all(identity_values):
        parser.error(
            "identity token authentication requires --identity-jwks-url, "
            "--identity-issuer, and --identity-audience"
        )
    if args.identity_owner_scope and not all(identity_values):
        parser.error("--identity-owner-scope requires identity token authentication")
    try:
        static = load_authenticator(Path(args.auth)) if args.auth else None
    except AuthError as exc:
        raise SystemExit(str(exc)) from exc
    token = (
        TokenAuthenticator(*identity_values, owner_scope=args.identity_owner_scope or None)
        if all(identity_values)
        else None
    )
    return (
        CompositeAuthenticator(static, token)
        if static is not None and token is not None
        else static or token
    )
