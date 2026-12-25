"""Exercise the operator command without credentials or network access."""

import base64
import hashlib
import hmac
import json
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import MagicMock, patch

from scripts.staging import upload


class TransferTests(unittest.TestCase):
    def test_single_object_session(self):
        key = "dev/v1/indexes/1/simple/dinkster/"
        credentials = upload.scoped("account", "bucket", "access", "secret", key, 100)
        assert credentials.token is not None
        token = base64.b64decode(credentials.token)
        self.assertTrue(token.startswith(b"jwt/"))
        jwt = token[4:]
        unsigned, signature = jwt.rsplit(b".", 1)
        self.assertEqual(
            base64.urlsafe_b64decode(signature + b"=="),
            hmac.digest(b"secret", unsigned, "sha256"),
        )
        self.assertEqual(credentials.secret_key, hashlib.sha256(jwt).hexdigest())
        self.assertEqual(
            json.loads(base64.urlsafe_b64decode(unsigned.split(b".")[1] + b"==")),
            {
                "sub": "account",
                "iss": "access",
                "aud": "account.r2.cloudflarestorage.com",
                "iat": 100,
                "exp": 1000,
                "actions": ["PutObject"],
                "bucket": "bucket",
                "paths": {"objectPaths": [key], "prefixPaths": []},
            },
        )
        for invalid in ("channels/live", key + "../x", key + "%2e", key + "?acl"):
            with self.assertRaises(ValueError):
                upload.scoped("account", "bucket", "access", "secret", invalid, 100)

    def test_create_conflict_requires_identical_public_bytes(self):
        key = "dev/v1/objects/example"
        row = {"size": 3, "sha256": upload.digest(b"abc"), "media": "application/json"}
        account, access, secret = "a" * 32, "b" * 32, "c" * 64
        output = StringIO()
        with (
            patch.object(sys, "argv", ["upload", "cache", "digest", "--upload"]),
            patch.object(sys.stdin, "isatty", return_value=True),
            patch.object(sys, "flags", wraps=sys.flags) as flags,
            patch.object(upload, "transfer", return_value=[(key, row, b"abc")]),
            patch.object(upload.getpass, "getpass") as prompt,
            patch.object(upload.http.client, "HTTPSConnection") as connection,
            patch.object(upload.logging, "disable"),
            redirect_stdout(output),
        ):
            flags.isolated = True
            conn = connection.return_value
            put, get = MagicMock(), MagicMock()
            get.headers.get_content_type.return_value = row["media"]
            for status, read, body in [
                (200, 200, b"abc"),
                (412, 200, b"abc"),
                (412, 200, b"xyz"),
                (200, 302, b"abc"),
                (403, 200, b"abc"),
            ]:
                prompt.side_effect = [account, "bucket", access, secret]
                put.status, get.status = status, read
                get.read.return_value = body
                conn.getresponse.side_effect = [put, get]
                conn.request.reset_mock()
                if status == 403 or read != 200 or body != b"abc":
                    with self.assertRaises(upload.TransferError):
                        upload.main()
                else:
                    upload.main()
                method, path, sent, headers = conn.request.call_args_list[0].args
                self.assertEqual((method, path, sent), ("PUT", "/bucket/" + key, b"abc"))
                self.assertEqual(headers["If-None-Match"], "*")
                self.assertIn("if-none-match", headers["Authorization"])
                self.assertIn("x-amz-security-token", headers["Authorization"])
                if status != 403:
                    self.assertEqual(connection.call_args.args, ("releases.dinkster.org",))
                    conn.request.assert_called_with(
                        "GET", "/" + key, headers={"Cache-Control": "no-cache"}
                    )
                for value in (account, access, secret, headers["X-Amz-Security-Token"]):
                    self.assertNotIn(value, output.getvalue())
