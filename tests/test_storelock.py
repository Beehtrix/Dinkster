"""The store writer lock: one mutating process per content store.

What this proves, with real subprocesses: the lock excludes across
process boundaries, a held lock turns installer mutations into loud
timeouts instead of corruption, and two processes applying against one
shared store concurrently leave exactly one copy of the content and two
independently activated roots.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from dinkster_store.primitives import LockIdentityError

from dinkster.installer import Installer, InstallError
from dinkster.storelock import hold_lock

MANIFEST_TEMPLATE = '[pack]\nname = "{name}"\n\n[pack.entry]\nnodes = "{name}:NODES"\n'

HOLDER = """
import sys
from pathlib import Path
from dinkster.storelock import hold_lock
with hold_lock(Path(sys.argv[1]), timeout=10):
    print("held", flush=True)
    sys.stdin.readline()  # hold until the parent closes stdin
"""

APPLIER = """
import sys
from pathlib import Path
from dinkster_registry import Lockfile
from dinkster.installer import Installer, lock_local_pack
root, shared, pack = (Path(arg) for arg in sys.argv[1:4])
installer = Installer(root, accelerator="cpu", shared_store=shared)
entry, _ = lock_local_pack(pack, installer.artifacts_dir)
installer.apply(Lockfile.of([entry]), venvs=False)
print("ok", flush=True)
"""


def write_pack(directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "dinkster-pack.toml").write_text(MANIFEST_TEMPLATE.format(name=name))
    package = directory / name
    package.mkdir()
    (package / "__init__.py").write_text("NODES = []\n")
    return directory


def hold_in_subprocess(lock_path: Path) -> subprocess.Popen[str]:
    """A child process holding the lock; release by closing its stdin."""
    child = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(lock_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=os.environ.copy(),
    )
    assert child.stdout is not None
    assert child.stdout.readline().strip() == "held"
    return child


def release(child: subprocess.Popen[str]) -> None:
    assert child.stdin is not None
    child.stdin.close()
    child.wait(timeout=10)


def test_installer_mutation_times_out_loudly_while_lock_is_held(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    installer = Installer(
        tmp_path / "root", accelerator="cpu", shared_store=shared, lock_timeout=0.3
    )
    child = hold_in_subprocess(shared / ".lock")
    try:
        with pytest.raises(InstallError, match="store lock held"):
            installer.gc()
    finally:
        release(child)
    assert installer.gc() == ()  # lock released: gc runs (and finds nothing)


def test_store_lock_rejects_a_shared_inode(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.write_bytes(b"unrelated")
    lock = tmp_path / ".lock"
    lock.hardlink_to(outside)
    with pytest.raises(
        OSError, match="it is not an ordinary file, is a link, or has a second name"
    ) as refusal:
        with hold_lock(lock, timeout=0):
            pytest.fail("a store lock must not borrow another file's inode")
    assert isinstance(refusal.value, LockIdentityError)
    assert refusal.value.path == lock
    assert str(lock) in str(refusal.value)
    assert outside.read_bytes() == b"unrelated"


def test_installer_explains_a_linked_store_lock_without_a_traceback(tmp_path: Path) -> None:
    root = tmp_path / "install"
    orphan = root / "store/orphan"
    orphan.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.write_bytes(b"unrelated")
    lock = root / ".lock"
    lock.hardlink_to(outside)
    expected = (
        f"Cannot lock {lock}: it is not an ordinary file, is a link, "
        "or has a second name. Close Dinkster, delete that file, and try again."
    )
    with pytest.raises(InstallError) as refusal:
        Installer(root, accelerator="cpu").gc()
    assert str(refusal.value) == expected
    result = subprocess.run(
        [sys.executable, "-m", "dinkster", "pack", "--root", str(root), "gc", "--yes"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 1
    assert result.stderr.strip() == f"error: {expected}"
    assert "Traceback" not in result.stdout + result.stderr
    assert outside.read_bytes() == b"unrelated" and orphan.is_dir()


def test_concurrent_cross_process_applies_share_the_store(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    pack_dir = write_pack(tmp_path / "demo", "demo")
    children = [
        subprocess.Popen(
            [sys.executable, "-c", APPLIER, str(tmp_path / name), str(shared), str(pack_dir)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=os.environ.copy(),
        )
        for name in ("root-a", "root-b")
    ]
    for child in children:
        out, err = child.communicate(timeout=60)
        assert child.returncode == 0, err
        assert out.strip() == "ok"
    # exactly one copy of the content in the shared store
    store_dirs = [path.parent for path in (shared / "store").rglob("dinkster-pack.toml")]
    assert len(store_dirs) == 1
    archives = list((shared / "artifacts").rglob("*.zip"))
    assert len(archives) == 1
    assert not list((shared / "artifacts").rglob("*.tmp"))  # no staging leftovers
    # both roots activated their own generation 1
    for name in ("root-a", "root-b"):
        root = tmp_path / name
        assert (root / "current").read_text().strip() == "1"
        assert (root / "generations" / "1.json").is_file()
