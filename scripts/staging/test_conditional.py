"""A conflict anywhere must stop the transfer before creating missing keys."""

from io import BytesIO
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from scripts.staging import conditional, upload


def test_resume_requires_origin_and_public_identity(tmp_path: Path, monkeypatch):
    items = [
        (f"dev/v1/objects/{index}", {"media": "application/octet-stream"}, bytes([index]))
        for index in range(38)
    ]
    objects = {key: data for key, _, data in items[1:]}
    writes = []
    reads = []

    class Origin:
        def get_object(self, *, Bucket, Key):
            assert Bucket == "bucket"
            if Key not in objects:
                raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
            return {"Body": BytesIO(objects[Key]), "ContentType": "application/octet-stream"}

    def put(account, bucket, key, body, media, session):
        assert key not in objects and session.token
        writes.append(key)
        objects[key] = body

    def run():
        monkeypatch.setenv("R2_ACCOUNT_ID", "a" * 32)
        monkeypatch.setenv("R2_BUCKET", "bucket")
        monkeypatch.setenv("R2_ACCESS_KEY_ID", "access")
        monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "secret")
        conditional.publish(tmp_path, "approved")

    monkeypatch.setattr(conditional.boto3, "client", lambda *args, **kwargs: Origin())
    monkeypatch.setattr(upload, "transfer", lambda root, expected: items)
    monkeypatch.setattr(upload, "put", put)
    monkeypatch.setattr(upload, "readback", lambda key, row: reads.append(key))
    last, _, data = items[-1]
    objects[last] = b"changed"
    with pytest.raises(upload.TransferError, match="origin conflict"):
        run()
    assert not writes
    objects[last] = data
    run()
    run()
    assert writes == [items[0][0]]
    assert reads == [key for key, _, _ in items] * 2
