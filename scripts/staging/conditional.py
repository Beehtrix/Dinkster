"""Create only the reviewed development objects. No channel, index alias or signing access."""

import logging
import os
import re
import sys
import time
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from scripts.staging import upload


def publish(root: Path, expected: str) -> None:
    items = upload.transfer(root, expected)
    if len(items) != 38 or len({key for key, _, _ in items}) != len(items):
        raise ValueError("expected the complete set of distinct development objects")
    account, bucket, access, secret = (
        os.environ.pop("R2_" + name)
        for name in ("ACCOUNT_ID", "BUCKET", "ACCESS_KEY_ID", "SECRET_ACCESS_KEY")
    )
    if not re.fullmatch("[a-f0-9]{32}", account) or not re.fullmatch("[a-z0-9-]{3,63}", bucket):
        raise ValueError("invalid account or bucket")
    reader = boto3.client(
        "s3",
        endpoint_url=f"https://{account}.r2.cloudflarestorage.com",
        region_name="auto",
        aws_access_key_id=access,
        aws_secret_access_key=secret,
        config=Config(
            retries={"total_max_attempts": 1}, response_checksum_validation="when_required"
        ),
    )

    def matches(key, row, body):
        try:
            response = reader.get_object(Bucket=bucket, Key=key)
        except ClientError as error:
            if error.response["Error"]["Code"] == "NoSuchKey":
                return False
            raise
        stream = response["Body"]
        try:
            if response["ContentType"] != row["media"] or stream.read(len(body) + 1) != body:
                raise upload.TransferError(f"origin conflict: {key}")
        finally:
            stream.close()
        return True

    now = int(time.time())
    sessions = {
        key: upload.scoped(account, bucket, access, secret, key, now) for key, _, _ in items
    }
    del secret
    missing = {key for key, row, body in items if not matches(key, row, body)}
    for key, row, body in items:
        if key in missing:
            if time.time() >= now + upload.TTL:
                raise upload.TransferError("upload session expired")
            upload.put(account, bucket, key, body, row["media"], sessions[key])
            if not matches(key, row, body):
                raise upload.TransferError(f"origin missing after create: {key}")
        upload.readback(key, row)
        print("Verified", key, flush=True)


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    try:
        publish(Path("receipt"), os.environ["REVIEWED_TRANSFER"])
    except Exception as error:
        sys.exit(
            str(error)
            if isinstance(error, upload.TransferError)
            else f"Stopped: {type(error).__name__}"
        )
