"""Local-only R2 handoff. Run with python -I and the independently verified transfer digest."""

import argparse
import base64
import getpass
import hashlib
import hmac
import http.client
import json
import logging
import re
import sys
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path

from botocore.auth import S3SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials

PREFIX = "dev/v1/"
PUBLIC = "releases.dinkster.org"
TTL = 900


class TransferError(Exception):
    """Public diagnostic without request or credential material."""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def scoped(account, bucket, access, secret, key, now):
    # Cloudflare R2 local signing: one action, one exact object, one shared expiry.
    if not re.fullmatch(
        r"dev/v1/(?:objects|versions|indexes|snapshots)/"
        r"(?:[A-Za-z0-9][A-Za-z0-9_.-]*/)*[A-Za-z0-9][A-Za-z0-9_.-]*/?",
        key,
    ):
        raise ValueError("invalid staging key")
    claims = {
        "sub": account,
        "iss": access,
        "aud": account + ".r2.cloudflarestorage.com",
        "iat": now,
        "exp": now + TTL,
        "bucket": bucket,
        "actions": ["PutObject"],
        "paths": {"prefixPaths": [], "objectPaths": [key]},
    }

    def encode(value):
        return base64.urlsafe_b64encode(value).rstrip(b"=")

    unsigned = (
        encode(b'{"alg":"HS256","typ":"JWT"}')
        + b"."
        + encode(json.dumps(claims, separators=(",", ":")).encode())
    )
    jwt = unsigned + b"." + encode(hmac.digest(secret.encode(), unsigned, "sha256"))
    return Credentials(access, digest(jwt), base64.b64encode(b"jwt/" + jwt).decode())


def put(account, bucket, key, body, media, credentials):
    host = account + ".r2.cloudflarestorage.com"
    path = f"/{bucket}/{key}"
    request = AWSRequest(
        method="PUT",
        url=f"https://{host}{path}",
        data=body,
        headers={"Content-Type": media, "If-None-Match": "*"},
    )
    S3SigV4Auth(credentials, "s3", "auto").add_auth(request)
    conn = http.client.HTTPSConnection(host, timeout=90)
    try:
        conn.request("PUT", path, body, dict(request.headers))
        response = conn.getresponse()
        if response.status not in (200, 412):
            raise TransferError(f"conditional create failed: HTTP {response.status}")
    finally:
        conn.close()


def readback(key, row):
    conn = http.client.HTTPSConnection(PUBLIC, timeout=90)
    try:
        conn.request("GET", "/" + key, headers={"Cache-Control": "no-cache"})
        response = conn.getresponse()
        if response.status != 200 or response.headers.get_content_type() != row["media"]:
            raise TransferError(f"public readback status or type mismatch: HTTP {response.status}")
        body = response.read(row["size"] + 1)
        if len(body) != row["size"] or digest(body) != row["sha256"]:
            raise TransferError("public bytes conflict with approved selection")
        return body
    finally:
        conn.close()


def transfer(root, approved):
    raw = (root / "transfer.json").read_bytes()
    if digest(raw) != approved:
        raise ValueError("transfer differs from the independently verified receipt")
    result = []
    for item in json.loads(raw):
        key = PREFIX + item["key"]
        if not re.fullmatch("[a-f0-9]{64}", item["sha256"]):
            raise ValueError("invalid digest")
        body = (root / "objects" / item["sha256"]).read_bytes()
        if digest(body) != item["sha256"] or len(body) != item["size"]:
            raise ValueError(f"local bytes changed: {key}")
        result.append((key, item, body))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("digest")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--check-public", action="store_true")
    args = parser.parse_args()
    items = transfer(args.directory, args.digest)
    print(f"{len(items)} exact keys under https://{PUBLIC}/{PREFIX}, PutObject only, {TTL}s")
    for key, row, _ in items:
        print(key, row["size"], row["sha256"])
    if args.upload:
        if not sys.stdin.isatty() or not sys.flags.isolated:
            raise ValueError("use an interactive terminal and python -I")
        warnings.simplefilter("error", getpass.GetPassWarning)
        logging.disable(logging.CRITICAL)
        account = getpass.getpass("Cloudflare account ID: ").strip()
        bucket = getpass.getpass("Existing releases bucket: ").strip()
        access = getpass.getpass("R2 access key ID: ").strip()
        secret = getpass.getpass("R2 secret access key: ").strip()
        if not (
            re.fullmatch("[a-f0-9]{32}", account)
            and re.fullmatch("[a-z0-9-]{3,63}", bucket)
            and re.fullmatch("[a-f0-9]{32}", access)
            and re.fullmatch("[a-f0-9]{64}", secret)
        ):
            raise ValueError("invalid account, bucket or key format")
        now = int(time.time())
        sessions = [scoped(account, bucket, access, secret, key, now) for key, _, _ in items]
        del secret
        print("Sessions expire", datetime.fromtimestamp(now + TTL, UTC).isoformat())
        for (key, row, body), session in zip(items, sessions, strict=True):
            if time.time() >= now + TTL:
                raise TransferError("session expired")
            put(account, bucket, key, body, row["media"], session)
            readback(key, row)
            print("Verified", key, flush=True)
    elif args.check_public:
        for key, row, _ in items:
            readback(key, row)
            print("Verified", key, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Never print an SDK exception, request headers or a provider response body.
        sys.exit(str(exc) if isinstance(exc, TransferError) else f"Stopped: {type(exc).__name__}")
