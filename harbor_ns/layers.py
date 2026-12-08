"""Task images persisted as deltas on their base (#704).

Almost every task image is ``FROM`` a shared base plus a small task layer, so persisting the full flattened rootfs
(``<shared>/images/<key>.sqfs``) stores the base once per task (M1 and TB-Sci-lite images are >90% base bytes).
With the delta layout (the default; ``HARBOR_NS_IMAGE_LAYOUT=flat`` turns it off) the builder diffs the built rootfs
against the base rootfs it started from and persists only the difference:

* ``<key>.delta.sqfs``: every added or changed entry (content, mode, mtime, user xattrs, symlinks, hardlinks, empty
  directories, fifos/sockets) plus the directories above them, as a squashfs rooted at ``/``;
* ``<key>.json``: the image meta plus ``"layout": {"format": "delta-v1", "base": <ref>, "base_sha256": ...,
  "deleted": [...], "replaced": [...], "dirs": {...}, "sha256": <delta sha256>, ...}``.

The delta lives under its own name (not ``<key>.sqfs``) so that a builder from an older checkout, which unpacks
``<key>.sqfs`` as a complete rootfs, never mistakes a delta for an image: it finds no ``<key>.sqfs`` and rebuilds.

Unpacking (``apply_delta``) is: a copy of the base rootfs, the ``deleted`` and ``replaced`` paths removed, the delta
unsquashed over it (``unsquashfs -f``), and the ``dirs`` metadata (mode, mtime) put back on the directories whose
entries were removed. The result is the same flat rootfs a flat image gives, compared at the precision squashfs keeps
(see ``scan``). Before a delta is persisted it is reconstructed in local scratch and the whole tree compared with the
built rootfs (``make_delta``); any mismatch, or a delta that is not clearly smaller than the image, means a flat image.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

FORMAT = "delta-v1"
LAYOUT_ENV = "HARBOR_NS_IMAGE_LAYOUT"
# A delta is kept only if its files hold at most this share of the image's bytes (uncompressed), i.e. it saves at
# least a fifth: otherwise the image shares too little with its base (built on another version of a moving tag, or a
# task layer that dwarfs or replaces the base) for the saving to be worth depending on the base.
MAX_FRACTION_ENV = "HARBOR_NS_DELTA_MAX_FRACTION"
DEFAULT_MAX_FRACTION = 0.8
MANIFEST_VERSION = 1
SHA_SUFFIX = ".sha256"   # <shared>/bases/<name>.sqfs.sha256: {"sha256", "size", "mtime_ns"} of that squashfs

# Entry = (kind, mode, size, mtime, data, xattrs, link)
#   kind   'd' dir, 'f' regular, 'l' symlink, 'p' fifo, 's' socket, 'c'/'b' device
#   mode   permission bits incl. set-id/sticky (S_IMODE)
#   size   bytes for regular files, else 0 (a directory's st_size depends on the filesystem)
#   mtime  whole seconds (squashfs keeps no more)
#   data   sha256 of a regular file's content (None when not hashed), a symlink's target, a device's rdev
#   xattrs sorted ((name, hex value), ...) of the user.* xattrs (nsfake's owner records live there)
#   link   (first path, count) of a hardlink group inside the tree, None for a single link
# Ownership is not compared: a rootless unpack owns every file, flat or delta.
KIND, MODE, SIZE, MTIME, DATA, XATTRS, LINK = range(7)
# A rootless unsquashfs drops set-user-id and set-group-id bits (and keeps the sticky bit), for flat and delta images
# alike: trees are compared as an unpack delivers them. The delta itself stores full modes, as a flat image does.
UNPACK_MODE_MASK = 0o1777


class DeltaError(Exception):
    """No delta for this image (it is persisted flat); the message says why."""


def image_layout() -> str:
    """'delta' (default) or 'flat' (HARBOR_NS_IMAGE_LAYOUT=flat)."""
    v = os.environ.get(LAYOUT_ENV, "").strip().lower()
    return "flat" if v == "flat" else "delta"


def max_fraction() -> float:
    try:
        return float(os.environ.get(MAX_FRACTION_ENV) or DEFAULT_MAX_FRACTION)
    except ValueError:
        return DEFAULT_MAX_FRACTION


# ---------------------------------------------------------------- tree manifests

def _kind(m: int) -> str:
    if stat.S_ISDIR(m):
        return "d"
    if stat.S_ISREG(m):
        return "f"
    if stat.S_ISLNK(m):
        return "l"
    if stat.S_ISFIFO(m):
        return "p"
    if stat.S_ISSOCK(m):
        return "s"
    if stat.S_ISCHR(m):
        return "c"
    if stat.S_ISBLK(m):
        return "b"
    return "?"


def user_xattrs(path: str) -> tuple:
    try:
        names = os.listxattr(path, follow_symlinks=False)
    except OSError as e:
        if e.errno in (errno.ENOTSUP, errno.ENODATA, errno.EPERM):
            return ()
        raise
    out = []
    for n in names:
        if n.startswith("user."):
            try:
                out.append((n, os.getxattr(path, n, follow_symlinks=False).hex()))
            except OSError as e:
                if e.errno != errno.ENODATA:
                    raise
    return tuple(sorted(out))


def sha256_file(path: Path | str) -> str:
    return _sha256_file(os.fspath(path))


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb", buffering=0) as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                return h.hexdigest()
            h.update(b)


def scan(root: Path | str, hashes: bool = True, workers: int | None = None, xattrs: dict | None = None) -> dict:
    """{"/path": Entry} of every entry under root (root itself is "/"). xattrs: {"/path": user xattrs} to use instead
    of the ones on disk (a tree unpacked with -no-xattrs). Raises DeltaError on an unreadable file or directory."""
    root = os.fspath(root)
    out: dict[str, list] = {}
    inodes: dict[tuple, list[str]] = {}
    to_hash: list[tuple[str, str]] = []

    def add(rel: str, path: str, st: os.stat_result) -> str:
        k = _kind(st.st_mode)
        data = None
        if k == "l":
            data = os.readlink(path)
        elif k in ("c", "b"):
            data = st.st_rdev
        elif k == "f" and hashes:
            to_hash.append((rel, path))
        xa = xattrs.get(rel, ()) if xattrs is not None else user_xattrs(path)
        out[rel] = [k, stat.S_IMODE(st.st_mode), st.st_size if k == "f" else 0, st.st_mtime_ns // 1_000_000_000,
                    data, xa, None]
        if k != "d" and st.st_nlink > 1:
            inodes.setdefault((st.st_dev, st.st_ino), []).append(rel)
        return k

    try:
        add("/", root, os.lstat(root))
        stack = [("", root)]
        while stack:
            rel, path = stack.pop()
            with os.scandir(path) as it:
                for e in it:
                    r = f"{rel}/{e.name}"
                    if add(r, e.path, e.stat(follow_symlinks=False)) == "d":
                        stack.append((r, e.path))
        if to_hash:
            # a few threads over strided batches: hashing releases the GIL, but a task per file (most are small)
            # costs more in pool overhead than it gains (30k files: 4 s with 8 per-file workers, 0.9 s like this)
            n = max(1, workers or min(4, os.cpu_count() or 1))
            batches = [to_hash[i::n * 4] for i in range(n * 4)]
            with ThreadPoolExecutor(max_workers=n) as ex:
                for batch, digests in zip(batches, ex.map(lambda b: [_sha256_file(p) for _, p in b], batches)):
                    for (rel, _), h in zip(batch, digests):
                        out[rel][DATA] = h
    except OSError as e:
        raise DeltaError(f"cannot read {e.filename}: {e.strerror}") from e
    for paths in inodes.values():
        if len(paths) > 1:
            grp = (min(paths), len(paths))
            for p in paths:
                out[p][LINK] = grp
    return {p: tuple(v) for p, v in out.items()}


def _tuplify(v: list) -> tuple:
    xa = tuple(tuple(x) for x in v[XATTRS])
    link = tuple(v[LINK]) if v[LINK] is not None else None
    return (v[KIND], v[MODE], v[SIZE], v[MTIME], v[DATA], xa, link)


def save_manifest(path: Path, manifest: dict, **info) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps({"version": MANIFEST_VERSION, **info, "entries": manifest}))
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)


def load_manifest(path: Path, **info) -> dict | None:
    """A manifest saved with the same info (and version), else None."""
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if d.get("version") != MANIFEST_VERSION or any(d.get(k) != v for k, v in info.items()):
        return None
    return {p: _tuplify(v) for p, v in d["entries"].items()}


def _describe(e: tuple | None) -> str:
    if e is None:
        return "absent"
    return (f"{e[KIND]} {e[MODE]:o} size={e[SIZE]} mtime={e[MTIME]} data={str(e[DATA])[:16]} "
            f"xattrs={len(e[XATTRS])} link={e[LINK]}")


def _unpacked(e: tuple | None) -> tuple | None:
    return e if e is None or not e[MODE] & ~UNPACK_MODE_MASK else (e[KIND], e[MODE] & UNPACK_MODE_MASK, *e[SIZE:])


def compare(expected: dict, actual: dict, limit: int = 20) -> list[str]:
    """Differences between two manifests as unpacked trees (set-id bits ignored, see UNPACK_MODE_MASK): at most
    `limit`, then a count."""
    out, n = [], 0
    for p in sorted(expected.keys() | actual.keys()):
        a, b = _unpacked(expected.get(p)), _unpacked(actual.get(p))
        if a != b:
            n += 1
            if len(out) < limit:
                if a is not None and b is not None:
                    fields = [name for i, name in enumerate(("kind", "mode", "size", "mtime", "data", "xattrs", "link"))
                              if a[i] != b[i]]
                    out.append(f"{p}: {','.join(fields)} differ ({_describe(a)} | {_describe(b)})")
                else:
                    out.append(f"{p}: {_describe(a)} | {_describe(b)}")
    if n > len(out):
        out.append(f"... {n - len(out)} more")
    return out


# ---------------------------------------------------------------- the diff

def _parent(p: str) -> str:
    return p.rsplit("/", 1)[0] or "/"


def _deepest_first(p: str) -> int:
    return 0 if p == "/" else -p.count("/")


def _ancestors(p: str):
    while p != "/":
        p = _parent(p)
        yield p


@dataclass
class Plan:
    staged: list[str]                       # paths in the delta, parents first ("/" is the delta's root)
    deleted: list[str]                      # base paths the image does not have (top-most only)
    replaced: list[str]                     # base paths removed before unpacking because the delta overwrites them
    dirs: dict[str, list[int]]              # directory -> [mode, mtime] to restore after removals
    delta_bytes: int = 0                    # regular-file bytes in the delta (each inode once)
    image_bytes: int = 0                    # regular-file bytes in the image (each inode once)
    changed: set[str] = field(default_factory=set)


def diff(base: dict, image: dict) -> Plan:
    """What turns the base tree into the image tree. Every entry that is new or differs in any compared field goes
    into the delta (a hardlink group whole: the members' shared inode changes together). A base entry the delta
    overwrites is `replaced` unless both are directories: unsquashfs -f would truncate the existing file in place
    (breaking a base hardlink, or failing on a read-only one), and cannot turn a directory into a file or back."""
    changed: set[str] = set()
    replaced: list[str] = []
    groups: dict[str, list[str]] = {}
    for p, e in image.items():
        if e[LINK] is not None:
            groups.setdefault(e[LINK][0], []).append(p)
        b = base.get(p)
        if b == e:
            continue
        changed.add(p)
        if b is not None and not (b[KIND] == "d" and e[KIND] == "d"):
            replaced.append(p)
    for p in list(changed):
        link = image[p][LINK]
        if link is not None:
            for q in groups[link[0]]:
                if q not in changed:
                    changed.add(q)
                    if q in base:
                        replaced.append(q)
    changed.discard("/")
    gone = {p for p in base if p not in image}
    # only the top-most removals: a removed or replaced directory takes its subtree with it
    removed_dirs = {p for p in gone if base[p][KIND] == "d"} | {p for p in replaced if base[p][KIND] == "d"}
    deleted = sorted(p for p in gone if not any(a in removed_dirs for a in _ancestors(p)))
    replaced = sorted(set(replaced))
    dirs = {}
    for p in deleted + replaced:
        q = _parent(p)
        dirs[q] = [image[q][MODE], image[q][MTIME]]
    staged = set(changed)
    for p in changed:
        for a in _ancestors(p):
            if a in staged or a == "/":
                break
            staged.add(a)
    seen: set = set()
    delta_bytes = image_bytes = 0
    for p, e in image.items():
        if e[KIND] != "f" or (e[LINK] is not None and e[LINK][0] in seen):
            continue
        if e[LINK] is not None:
            seen.add(e[LINK][0])
        image_bytes += e[SIZE]
        if p in changed:
            delta_bytes += e[SIZE]
    return Plan(sorted(staged), deleted, replaced, dirs, delta_bytes, image_bytes, changed)


# ---------------------------------------------------------------- writing and applying a delta

def remove_tree(path: Path) -> None:
    """rm -rf that makes directories writable but never chmods anything else (a staging tree hardlinks the image's
    own files)."""
    path = Path(path)
    if not os.path.lexists(path):
        return
    if not path.is_dir() or path.is_symlink():
        path.unlink()
        return
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    for root, dirs, _ in os.walk(path):   # top-down: each directory is opened up before the walk enters it
        for d in dirs:
            p = os.path.join(root, d)
            if not os.path.islink(p):
                try:
                    os.chmod(p, 0o700)
                except OSError:
                    pass
    shutil.rmtree(path, ignore_errors=True)


def write_delta(image_root: Path, image: dict, plan: Plan, out: Path, staging: Path, processors: int = 8) -> None:
    """mksquashfs of the plan's entries: a staging tree of hardlinks to the image's own inodes (content, mode, mtime,
    xattrs and hardlink groups as mksquashfs would read them for a flat image) and directories carrying the image's
    directory metadata."""
    image_root = Path(image_root)
    remove_tree(staging)
    staging.mkdir(parents=True)
    try:
        for p in plan.staged:
            dst = str(staging) + p
            if image[p][KIND] == "d":
                os.mkdir(dst, 0o700)
            else:
                os.link(str(image_root) + p, dst, follow_symlinks=False)
        for p in sorted([*(q for q in plan.staged if image[q][KIND] == "d"), "/"], key=_deepest_first):
            src = str(image_root) + ("" if p == "/" else p)
            dst = str(staging) + ("" if p == "/" else p)
            st = os.lstat(src)
            for name, value in image[p][XATTRS]:
                os.setxattr(dst, name, bytes.fromhex(value))
            os.chmod(dst, stat.S_IMODE(st.st_mode))
            os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))
        out.unlink(missing_ok=True)
        r = subprocess.run(["mksquashfs", str(staging), str(out), "-comp", "zstd", "-quiet", "-no-progress",
                            "-processors", str(processors)], capture_output=True, text=True)
        if r.returncode != 0:
            raise DeltaError(f"mksquashfs failed ({r.returncode}): {(r.stderr or r.stdout)[-500:]}")
    except OSError as e:
        raise DeltaError(f"staging the delta failed: {e}") from e
    finally:
        remove_tree(staging)


def _inside(root: str, p: str) -> str:
    """root + p for a layout path, refusing one that could leave the tree: not absolute, `..`/`.` components, or a
    symlink above its last component (the layout comes from the shared cache: never act outside the rootfs)."""
    parts = p.split("/")[1:] if p != "/" else []
    if not p.startswith("/") or any(c in ("", ".", "..") for c in parts):
        raise RuntimeError(f"bad path in the delta layout: {p!r}")
    cur = root
    for c in parts[:-1]:
        cur = os.path.join(cur, c)
        if os.path.islink(cur):
            raise RuntimeError(f"delta layout path {p!r} goes through a symlink")
    return root + ("" if p == "/" else p)


def _remove(root: Path, p: str) -> None:
    path = _inside(str(root), p)
    if path == str(root):
        raise RuntimeError("the delta layout removes the root")
    parent = os.path.dirname(path)
    try:
        st = os.lstat(parent)
        if (st.st_mode & 0o700) != 0o700:
            os.chmod(parent, stat.S_IMODE(st.st_mode) | 0o700)   # put back from layout["dirs"]
    except FileNotFoundError:
        return
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(st.st_mode):
        subprocess.run(["chmod", "-R", "u+rwX", path], check=False, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        shutil.rmtree(path)
    else:
        os.unlink(path)


def apply_delta(root: Path, delta: Path, layout: dict, log: Path | None = None) -> None:
    """Turn `root` (a copy of the base rootfs) into the image: removals, unsquashfs -f of the delta, directory
    metadata. Raises OSError/RuntimeError on failure (the caller discards `root`)."""
    root = Path(root)
    for p in [*layout.get("deleted", []), *layout.get("replaced", [])]:
        _remove(root, p)
    argv = ["unsquashfs", "-q", "-n", "-f", "-no-xattrs", "-d", str(root), str(delta)]
    r = subprocess.run(argv, capture_output=True, text=True)
    if log is not None:
        with open(log, "a") as f:
            f.write(f"\n$ {' '.join(argv)}\n{r.stdout}{r.stderr}")
    if r.returncode != 0:
        raise RuntimeError(f"unsquashfs of the delta failed ({r.returncode}): {(r.stderr or r.stdout)[-800:]}")
    for p, (mode, mtime) in sorted(layout.get("dirs", {}).items(), key=lambda kv: _deepest_first(kv[0])):
        path = _inside(str(root), p)
        if os.path.islink(path):
            raise RuntimeError(f"delta layout directory {p!r} is a symlink")
        os.chmod(path, mode)
        os.utime(path, (mtime, mtime), follow_symlinks=False)


# ---------------------------------------------------------------- squashfs helpers

@contextmanager
def mounted(sqfs: Path, parent: Path):
    """Read-only squashfuse mount of `sqfs` in a fresh directory under `parent` (OSError if it fails)."""
    Path(parent).mkdir(parents=True, exist_ok=True)
    mnt = Path(tempfile.mkdtemp(prefix="sqfs-mnt-", dir=parent))
    try:
        r = subprocess.run(["squashfuse", str(sqfs), str(mnt)], capture_output=True, text=True)
        if r.returncode != 0:
            raise OSError(f"squashfuse {sqfs} failed: {r.stderr.strip()[:300]}")
        try:
            yield mnt
        finally:
            subprocess.run(["fusermount", "-u", str(mnt)], capture_output=True)
    finally:
        try:
            mnt.rmdir()
        except OSError:
            pass


def sqfs_xattrs(sqfs: Path, parent: Path) -> dict[str, tuple]:
    """{"/path": user xattrs} of every entry of a squashfs (an unpack with -no-xattrs loses them)."""
    out: dict[str, tuple] = {}
    with mounted(sqfs, parent) as mnt:
        top = str(mnt)
        out["/"] = user_xattrs(top)
        for dirpath, dirs, files in os.walk(top):
            rel = dirpath[len(top):]
            for name in (*dirs, *files):
                out[f"{rel}/{name}"] = user_xattrs(os.path.join(dirpath, name))
    return out


def restore_xattrs(root: Path, xattrs: dict[str, tuple]) -> int:
    """Set the user xattrs of a tree unpacked with -no-xattrs (from sqfs_xattrs), making a read-only file or directory
    briefly writable (user xattrs need write permission). Symlinks cannot carry user xattrs. Returns entries set."""
    n = 0
    for p, xa in xattrs.items():
        if not xa:
            continue
        path = str(root) + ("" if p == "/" else p)
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode):
            continue
        mode = stat.S_IMODE(st.st_mode)
        if not mode & 0o200:
            os.chmod(path, mode | 0o200)
        try:
            for name, value in xa:
                os.setxattr(path, name, bytes.fromhex(value), follow_symlinks=False)
        finally:
            if not mode & 0o200:
                os.chmod(path, mode)
            os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns), follow_symlinks=False)
        n += 1
    return n


_SHA_MEMO: dict[tuple, str] = {}
_SHA_LOCKS: dict[str, threading.Lock] = {}
_SHA_LOCKS_LOCK = threading.Lock()


def sqfs_sha256(path: Path, sidecar: bool = True) -> str:
    """sha256 of a (base) squashfs, cached in `<path>.sha256` next to it (valid while size and mtime match) so each
    base is hashed once; the sidecar is best effort (a read-only shared root just hashes again). One thread per path
    hashes at a time (a worker unpacking many images on one new base reads it once)."""
    path = Path(path)
    with _SHA_LOCKS_LOCK:
        lock = _SHA_LOCKS.setdefault(str(path), threading.Lock())
    with lock:
        return _sqfs_sha256(path, sidecar)


def _sqfs_sha256(path: Path, sidecar: bool) -> str:
    st = os.stat(path)
    memo = (str(path), st.st_size, st.st_mtime_ns)
    if memo in _SHA_MEMO:
        return _SHA_MEMO[memo]
    side = path.with_name(path.name + SHA_SUFFIX)
    if sidecar:
        try:
            d = json.loads(side.read_text())
            if d.get("size") == st.st_size and d.get("mtime_ns") == st.st_mtime_ns and len(d.get("sha256", "")) == 64:
                _SHA_MEMO[memo] = d["sha256"]
                return d["sha256"]
        except (OSError, ValueError, AttributeError):
            pass
    h = _sha256_file(str(path))
    st2 = os.stat(path)
    if (st2.st_size, st2.st_mtime_ns) != (st.st_size, st.st_mtime_ns):
        raise OSError(f"{path} changed while it was hashed")
    _SHA_MEMO[memo] = h
    if sidecar:
        tmp = side.with_name(f".{side.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps({"sha256": h, "size": st.st_size, "mtime_ns": st.st_mtime_ns}))
            os.replace(tmp, side)
        except OSError:
            try:
                tmp.unlink()
            except OSError:
                pass
    return h


# ---------------------------------------------------------------- make + verify

def reflink_copy(src: Path, dst: Path) -> None:
    r = subprocess.run(["cp", "-a", "--reflink=auto", str(src), str(dst)], capture_output=True)
    if r.returncode != 0:
        raise OSError(f"copy of {src} failed: {r.stderr.decode(errors='replace')[-500:]}")


def overlay_xattrs(manifest: dict, xattrs: dict[str, tuple], paths) -> dict:
    """The manifest with the xattrs of `paths` taken from `xattrs` (the delta's, as squashfuse reads them)."""
    out = dict(manifest)
    for p in paths:
        e = out.get(p)
        if e is not None:
            out[p] = (*e[:XATTRS], xattrs.get(p, ()), e[LINK])
    return out


def make_delta(base_root: Path, base: dict, image_root: Path, image: dict, work: Path, *, processors: int = 8,
               fraction: float | None = None) -> tuple[Path, dict]:
    """Write `work/delta.sqfs` (the image minus the base) and verify it: a copy of the base with the delta applied
    must have exactly the image's manifest (paths, types, sizes, modes, mtimes, link targets, hardlinks, user xattrs,
    content hashes). Returns (delta path, layout fields); raises DeltaError for a flat image instead."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    plan = diff(base, image)
    fraction = max_fraction() if fraction is None else fraction
    if plan.image_bytes and plan.delta_bytes > fraction * plan.image_bytes:
        raise DeltaError(f"delta not clearly smaller: {plan.delta_bytes} of {plan.image_bytes} bytes "
                         f"(> {fraction:.0%})")
    devices = [p for p in plan.changed if image[p][KIND] in ("c", "b")]
    if devices:
        raise DeltaError(f"device nodes cannot be unpacked rootless: {devices[:3]}")
    out = work / "delta.sqfs"
    write_delta(image_root, image, plan, out, work / "staging", processors)
    layout = {"format": FORMAT, "deleted": plan.deleted, "replaced": plan.replaced, "dirs": plan.dirs,
              "entries": len(plan.staged), "delta_bytes": plan.delta_bytes, "image_bytes": plan.image_bytes}
    recon = work / "recon"
    remove_tree(recon)
    try:
        reflink_copy(base_root, recon)
        apply_delta(recon, out, layout, work / "apply.log")
        delta_xattrs = sqfs_xattrs(out, work)
        got = overlay_xattrs(scan(recon), delta_xattrs, delta_xattrs.keys())
    except (OSError, RuntimeError) as e:
        raise DeltaError(f"reconstruction failed: {e}") from e
    finally:
        remove_tree(recon)
    bad = compare(image, got)
    if bad:
        raise DeltaError("reconstruction differs from the image: " + "; ".join(bad))
    layout["sha256"] = _sha256_file(str(out))
    layout["bytes"] = out.stat().st_size
    return out, layout
