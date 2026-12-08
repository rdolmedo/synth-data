"""Packed runs (#706): the fastpack Level-2 on-disk format, its packer, and one reader API over loose files and zip
members, so a finished run can be packed without any reader silently seeing an empty tree.

On-disk format (byte-compatible with /home/user/fast_cleanup/2026-12-01/fastpack.py, which packed 1,708 runs
on 2026-12-01, and with the swepack format nanoanalysis/evalstore.py reads):

  RUN/_packed.zip        the complete tree, lossless: bytes, modes, ns mtimes (manifest), empty dirs, symlinks; a
                         hardlinked file is stored once. Members with compressed extensions (.gz, .zip, .png, ...) are
                         stored, not deflated, so a member opens as a seekable file object (tarfile.open(fileobj=...),
                         zipfile.ZipFile(...) work on it without a copy).
  .swepack.json          (a member) {'entries': {rel: [mtime_ns, mode, size]}, 'hardlinks': {rel: rel}, 'kept_loose',
                         'keep_regex', 'unit': [mtime_ns, mode], 'packer', ...}
  RUN/_outcomes.json     one row per *.traj.json (empty for harbor runs)
  RUN/_done.jsonl        every queue/done/<key>.json as {"file", "record"} (queue runs)
  RUN/.swepack.done      the commit marker: from then on only the kept-loose files are on disk
  RUN/PACKED-README.txt  what happened and how to restore

Kept loose (Level 2, by family; the regex is recorded in the manifest): queue = top-level files + jobs/res.*.jsonl;
gdpval = queue + matches/ + attempts/*/outcome.json; rounds = top-level files. A kept-loose file may be newer than its
zip copy (summary.json re-written after packing): the loose file wins everywhere.

Reading (every reader of attempts/ goes through these; a packed run then reads exactly as the loose one did):

  RunTree(run)                          .is_packed, .manifest, .glob(pat), .exists/.isfile/.isdir(rel), .listdir(rel),
                                        .open(rel) (binary, seekable), .read_bytes/.read_text/.read_json(rel)
  glob(pattern), exists(p), isfile(p), isdir(p), islink(p), listdir(p), getsize(p), getmtime(p), open(p),
  open_text(p), read_bytes(p), read_text(p), read_json(p[, default]), open_tar(p)   the same on any path (a path inside a
                                        packed run, e.g. outcome.json's trial_archive, resolves into its zip)
  attempt_files(runs, name)             <run>/attempts/*/<name> over run dirs or run globs, loose or packed
  is_packed(p), packed_unit(p)          whether p is (inside) a packed run
  refuse_packed(p, what)                PackedRunError naming the unpack command (writers, scorers, resumes)

Packing:  pack_run(run, family) = pack -> verify (O_DIRECT re-read of the zip) -> commit, rolled back on any failure
before the commit; unpack(run) restores the tree in place (never overwrites a loose file) and removes the pack files.
Automatic packing (on_finish): the place that sees a run finish (pi_eval's last worker, eval_q35's scorer) submits a
small CPU job that waits until the run is quiet, then packs it. Opt-outs: config.json {"runpack": {"auto": false}},
RUNPACK_AUTO=0 in the hook's environment, or the file AUTO_OFF_FILE (stops it for every running campaign at once).
The sweeper (`sweep`) packs finished runs whose hook never ran, after an idle window.

  python -m tbshared.runpack ls RUN [PATTERN]
  python -m tbshared.runpack pack RUN [RUN ...] [--family queue|gdpval|rounds] [--min-idle-hours H]
                                    [--wait-quiet-min M --max-wait-hours W]
  python -m tbshared.runpack unpack RUN [--dest DIR]
  python -m tbshared.runpack sweep ROOT [ROOT ...] --min-idle-hours N [--apply] [--jobs J] [--log LOG.tsv]

stdlib only (frozen code copies run it; aa_evals/common/runpack.py is its byte-identical alias, tbshared/ALIASES).
"""
from __future__ import annotations

import argparse
import builtins
import fnmatch
import glob as _glob
import io
import json
import os
import posixpath
import re
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
import zlib
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

# ------------------------------------------------------------------------------------------------ format (fastpack)
ZIP, META, OUTCOMES = '_packed.zip', '.swepack.json', '_outcomes.json'
PENDING, VERIFIED, DONE = '.swepack.pending', '.swepack.verified', '.swepack.done'
REQUEST = '.swepack.request'   # on_finish: a pack job was submitted (a .swepack.* name: never packed itself)
DONE_INDEX, README = '_done.jsonl', 'PACKED-README.txt'
OWN = frozenset({ZIP, OUTCOMES, PENDING, VERIFIED, DONE, DONE_INDEX, README})
PACKER = 'runpack-706'
FAMILY_KEEP = {
    'queue': r'^[^/]+$|^jobs/res\.[^/]+\.jsonl$',
    'gdpval': r'^[^/]+$|^jobs/res\.[^/]+\.jsonl$|^matches/|^attempts/[^/]+/outcome\.json$',
    'rounds': r'^[^/]+$',
}
STORED_EXT = ('.gz', '.tgz', '.zip', '.png', '.jpg', '.jpeg', '.webp', '.gif', '.npz', '.xz', '.zst', '.bz2', '.sqfs',
              '.whl', '.mp4', '.mp3', '.pdf', '.xlsx', '.docx', '.pptx', '.7z', '.parquet')
DONE_RE = re.compile(r'^queue/done/[^/]+\.json$')
STREAM_MIN, CHUNK = 64 << 20, 8 << 20   # files >= STREAM_MIN (non-trajectory) are streamed in CHUNK pieces
BIG_TRAJ, BIG_HEAD, BIG_TAIL = 1 << 30, 64 << 20, 1 << 20   # verify: trajectories >= BIG_TRAJ are streamed
MIN_IDLE_SEC = 3 * 86400  # pack's default idle guard (fastpack's); on_finish's job uses its quiet window instead
STAGE_MAX = 8 << 30       # zips up to this many bytes are built in node-local scratch, bigger ones written in place
READ_THREADS, READ_WINDOW_BYTES, READ_WINDOW_N = 16, 512 << 20, 256
DEL_THREADS = 16

# The v0.4 GDPval leaderboard runs (aa_evals/gdpval/closematch.py LEADERBOARD): the close-match judge reads their
# render/ whenever it places a model. Never packed, by the hook or the sweeper (test_runpack checks the two agree).
NEVER_PACK = frozenset({'c30n-ds-max-gdpval', 'c30n-qwen38-xhigh-gdpval', 'c30n-qwen38-medium-gdpval',
                        'c30n-super-vl-gdpval', 'c30n-qwen36-gdpval', 'c30n-lightning-gdpval', 'c30n-gemma26-gdpval',
                        'c30n-qwen35-4b-gdpval'})
GDPVAL_PARENTS = ('gdpval', 'gdpval_pi')   # aa_evals/runs/gdpval/<id>, runs_fallback/gdpval_pi/<id>: family gdpval
AUTO_ENV = 'RUNPACK_AUTO'
AUTO_OFF_FILE = Path(os.environ.get('RUNPACK_AUTO_OFF_FILE', '/data/aai/tbench/shared/runpack/AUTO_OFF'))
JOBS_DIR = Path(os.environ.get('RUNPACK_JOBS_DIR', '/data/aai/tbench/shared/runpack/jobs'))
QUIET_MIN = 15          # on_finish's job: the run's newest entry must be this old (its workers gone) before packing
MAX_WAIT_HOURS = 12     # ... and gives up after this long (the sweeper packs it later)
REQUEST_TTL = 24 * 3600


class PackedRunError(RuntimeError):
    """An operation that needs the loose tree (resume, re-score, a writer, a reader not made zip-aware) on a packed run."""

    def __init__(self, unit, what='this'):
        self.unit = str(unit)
        super().__init__(f'{self.unit} is a packed run (_packed.zip, #706): {what} needs its loose tree. '
                         f'Restore it first: {unpack_command(self.unit)}')


def unpack_command(unit) -> str:
    return f'python -m tbshared.runpack unpack {unit}'


# ------------------------------------------------------------------------------------------------ member reading
_LOCAL_HEADER = struct.Struct('<4s2B4HL2L2H')   # zipfile's local file header (30 bytes)


class _MemberIO(io.RawIOBase):
    """One zip member as a seekable raw file, read with os.pread on the unit's descriptor (safe across threads and
    forked workers: no shared file offset). Stored members seek in O(1); deflated ones re-inflate from the start on a
    backward seek. The CRC is checked when a member is read through from its start."""

    def __init__(self, fd, offset, csize, size, method, crc, name, owner=None):
        super().__init__()
        if method not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise NotImplementedError(f'{name}: zip compression method {method}')
        self.fd, self.offset, self.csize, self.size, self.method, self.crc = fd, offset, csize, size, method, crc
        self.name = name
        self._owner = owner   # the _Unit that owns fd: kept alive (its fd open) while this member is open
        self._reset()

    def _reset(self):
        self.pos = 0
        self._cpos = 0                      # deflated: compressed bytes consumed
        self._z = zlib.decompressobj(-15) if self.method == zipfile.ZIP_DEFLATED else None
        self._buf = b''                     # deflated: inflated bytes not returned yet
        self._crc, self._crc_ok = 0, True   # running CRC while reading contiguously from 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, pos, whence=io.SEEK_SET):
        target = pos if whence == io.SEEK_SET else self.pos + pos if whence == io.SEEK_CUR else self.size + pos
        if target < 0:
            raise ValueError('negative seek position')
        if target != self.pos:
            self._crc_ok = False
        if self.method == zipfile.ZIP_STORED:
            self.pos = target
            return self.pos
        if target < self.pos:
            self._reset()
            self._crc_ok = False
        while self.pos < target:            # inflate forward and discard
            if not self._fill(min(CHUNK, target - self.pos)):
                break
            n = min(len(self._buf), target - self.pos)
            self._buf, self.pos = self._buf[n:], self.pos + n
        return self.pos

    def _fill(self, want):
        while len(self._buf) < want and self._cpos < self.csize:
            n = min(1 << 20, self.csize - self._cpos)
            data = os.pread(self.fd, n, self.offset + self._cpos)
            if not data:
                raise zipfile.BadZipFile(f'{self.name}: truncated member')
            self._cpos += len(data)
            self._buf += self._z.decompress(data)
            if self._cpos >= self.csize:
                self._buf += self._z.flush()
        return bool(self._buf)

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            self._check_crc()
            return 0
        if self.method == zipfile.ZIP_STORED:
            data = os.pread(self.fd, n, self.offset + self.pos)
            if not data:
                raise zipfile.BadZipFile(f'{self.name}: truncated member')
        else:
            if not self._fill(n):
                raise zipfile.BadZipFile(f'{self.name}: truncated member')
            data, self._buf = self._buf[:n], self._buf[n:]
        k = len(data)
        b[:k] = data
        if self._crc_ok:
            self._crc = zlib.crc32(data, self._crc)
        self.pos += k
        if self.pos >= self.size:
            self._check_crc()
        return k

    def _check_crc(self):
        if self._crc_ok and self.pos >= self.size:
            self._crc_ok = False   # checked once per read-through
            if self._crc != self.crc:
                raise zipfile.BadZipFile(f'{self.name}: CRC mismatch')


class _Unit:
    """One committed packed run: manifest and zip index, read once per process and kept while the zip is unchanged."""

    def __init__(self, root: str, sig):
        self.root, self.sig = root, sig
        self.zip_path = os.path.join(root, ZIP)
        with zipfile.ZipFile(self.zip_path) as z:
            self.meta = json.loads(z.read(META))
            self.index = {i.filename: (i.header_offset, i.compress_type, i.compress_size, i.file_size, i.CRC)
                          for i in z.infolist() if i.filename != META}
        self.entries = self.meta['entries']
        self.hardlinks = self.meta.get('hardlinks') or {}
        self._fd = None
        self._lock = threading.Lock()
        self._dirs = self._children = None
        self.checked = time.time()

    def __del__(self):
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass

    def fd(self):
        with self._lock:
            if self._fd is None:
                self._fd = os.open(self.zip_path, os.O_RDONLY)
            return self._fd

    def _tree(self):
        if self._dirs is None:
            dirs, children = {''}, {}
            for rel, rec in self.entries.items():
                if stat.S_ISDIR(rec[1]):
                    dirs.add(rel)
            for rel in self.entries:
                child, parent = rel, posixpath.dirname(rel)
                while True:
                    children.setdefault(parent, set()).add(child)
                    if parent in dirs and parent != '':
                        break
                    dirs.add(parent)
                    if parent == '':
                        break
                    child, parent = parent, posixpath.dirname(parent)
            self._dirs, self._children = dirs, children
        return self._dirs, self._children

    def kind(self, rel):
        """'file', 'link', 'dir' or None (not in the original tree)."""
        rec = self.entries.get(rel)
        if rec is not None:
            return 'dir' if stat.S_ISDIR(rec[1]) else 'link' if stat.S_ISLNK(rec[1]) else 'file'
        return 'dir' if rel in self._tree()[0] else None

    def children(self, rel):
        return self._tree()[1].get(rel, ())

    def member_io(self, member, display):
        off, method, csize, size, crc = self.index[member]
        fd = self.fd()
        hdr = os.pread(fd, _LOCAL_HEADER.size, off)
        if len(hdr) != _LOCAL_HEADER.size or hdr[:4] != b'PK\x03\x04':
            raise zipfile.BadZipFile(f'{self.zip_path}: bad local header for {member}')
        f = _LOCAL_HEADER.unpack(hdr)
        data = off + _LOCAL_HEADER.size + f[10] + f[11]   # + file name length + extra field length
        return _MemberIO(fd, data, csize, size, method, crc, display, owner=self)

    def resolve(self, rel, depth=0):
        """(unit-relative member, None) of the file rel names (hardlinks, relative symlinks inside the unit), or
        (None, absolute path) when a symlink leaves the unit."""
        if depth > 16:
            raise OSError(f'{self.root}/{rel}: too many levels of symbolic links')
        rel = self.hardlinks.get(rel, rel)
        rec = self.entries.get(rel)
        if rec is not None and stat.S_ISLNK(rec[1]):
            with self.member_io(rel, rel) as m:
                target = m.read().decode()
            base = posixpath.dirname(rel)
            if target.startswith('/'):
                return None, target
            joined = posixpath.normpath(posixpath.join(base, target))
            if joined == '..' or joined.startswith('../'):
                return None, os.path.normpath(os.path.join(self.root, base, target))
            return self.resolve(joined, depth + 1)
        return rel, None


_lock = threading.RLock()
_units: OrderedDict = OrderedDict()   # unit root -> _Unit (bounded: a reader may walk thousands of runs)
MAX_UNITS = 32
REVALIDATE_SEC = 30.0                 # a cached unit's zip is re-stat'ed after this long (re-packed, unpacked)
# No negative cache: a run found loose may be committed a moment later (its originals then disappear), and a reader
# must see that at once. A lookup costs one stat of <dir>/.swepack.done per directory; glob skips the attempt dirs of
# loose runs (_loose_run), and paths inside a known packed run resolve without any stat (_locate).


def _unit_at(d: str, fresh=False):
    """The committed packed unit rooted at directory d (absolute, normalized), or None. fresh: re-check the marker and
    the zip now (guards), not within REVALIDATE_SEC of the last check."""
    now = time.time()
    with _lock:
        u = _units.get(d)
        if u is not None and now - u.checked < REVALIDATE_SEC and not fresh:
            _units.move_to_end(d)
            return u
    try:
        os.stat(os.path.join(d, DONE))
        st = os.stat(os.path.join(d, ZIP))
    except OSError:   # not packed, not committed (the loose tree is authoritative before the commit), or not a dir
        if u is not None:
            with _lock:
                _units.pop(d, None)
        return None
    sig = (st.st_size, st.st_mtime_ns, st.st_ino)
    if u is not None and u.sig == sig:
        u.checked = now
        return u
    u = _Unit(d, sig)
    with _lock:
        _units[d] = u
        _units.move_to_end(d)
        while len(_units) > MAX_UNITS:
            _units.popitem(last=False)
    return u


def _forget(d) -> None:
    with _lock:
        _units.pop(os.path.abspath(os.fspath(d)), None)


def _abs(path) -> str:
    return os.path.abspath(os.fspath(path))


def _locate(path, fresh=False):
    """(unit, rel) when path is a packed unit's root (rel '') or lies inside one, else (None, None)."""
    p = _abs(path)
    now = time.time()
    if not fresh:
        with _lock:   # inside a packed run read recently: no stat per parent directory
            for root, u in _units.items():
                if (p == root or p.startswith(root + '/')) and now - u.checked < REVALIDATE_SEC:
                    return u, ('' if p == root else p[len(root) + 1:])
    d = p
    while True:
        u = _unit_at(d, fresh)
        if u is not None:
            rel = '' if d == p else os.path.relpath(p, d).replace(os.sep, '/')
            return u, rel
        parent = os.path.dirname(d)
        if parent == d:
            return None, None
        d = parent


def packed_unit(path) -> str | None:
    """The root of the packed run that path is or lies in, else None (checked now: guards rely on it)."""
    u, _ = _locate(path, fresh=True)
    return u.root if u is not None else None


def is_packed(path) -> bool:
    return packed_unit(path) is not None


def refuse_packed(path, what='this') -> None:
    """Raise PackedRunError (naming the unpack command) when path is or lies inside a packed run."""
    unit = packed_unit(path)
    if unit is not None:
        raise PackedRunError(unit, what)


# ------------------------------------------------------------------------------------------------ path API
def open(path, mode='rb'):   # noqa: A001 - mirrors builtins.open for binary reads
    """A binary, seekable file object: the loose file when it exists, else the zip member of the packed run that holds
    the path. FileNotFoundError when neither has it."""
    if mode not in ('r', 'rb'):
        raise ValueError('runpack.open reads binary only')
    try:
        return builtins.open(path, 'rb')
    except (FileNotFoundError, NotADirectoryError):
        u, rel = _locate(path)
        if u is None or not rel:
            raise
    return _open_member(u, rel, _abs(path))


def _open_member(u, rel, display, depth=0):
    member, outside = u.resolve(rel)
    if outside is not None:
        if depth > 16:
            raise OSError(f'{display}: too many levels of symbolic links')
        try:
            return builtins.open(outside, 'rb')
        except FileNotFoundError:
            u2, rel2 = _locate(outside)
            if u2 is None or not rel2:
                raise
            return _open_member(u2, rel2, outside, depth + 1)
    if member not in u.index:
        if u.kind(member) == 'dir':
            raise IsADirectoryError(display)
        raise FileNotFoundError(display)
    return io.BufferedReader(u.member_io(member, display), buffer_size=1 << 20)


def open_text(path, encoding='utf-8', errors='strict', newline=None):
    """open(path) as text (e.g. to iterate a JSONL file's lines)."""
    return io.TextIOWrapper(open(path), encoding=encoding, errors=errors, newline=newline)


def read_bytes(path) -> bytes:
    with open(path) as f:
        return f.read()


def read_text(path, encoding='utf-8', errors='strict') -> str:
    return read_bytes(path).decode(encoding, errors)


_MISSING = object()


def read_json(path, default=_MISSING):
    """json.loads of the file; `default` (when given) for a missing or unparseable file."""
    try:
        return json.loads(read_bytes(path))
    except (OSError, ValueError):
        if default is _MISSING:
            raise
        return default


def exists(path) -> bool:
    if os.path.lexists(path):
        p = _abs(path)
        name = os.path.basename(p)
        if name in OWN or name.startswith('.swepack.'):   # a packed run's own files are not part of its tree
            return _unit_at(os.path.dirname(p)) is None
        return True
    u, rel = _locate(path)
    return u is not None and u.kind(rel) is not None


def isfile(path) -> bool:
    if os.path.isfile(path):
        return True
    u, rel = _locate(path)
    if u is None or not rel:
        return False
    k = u.kind(rel)
    if k == 'file':
        return True
    if k == 'link':
        try:
            member, outside = u.resolve(rel)
        except OSError:
            return False
        return isfile(outside) if outside is not None else u.kind(member) == 'file'
    return False


def islink(path) -> bool:
    if os.path.lexists(path):
        return os.path.islink(path)
    u, rel = _locate(path)
    return u is not None and bool(rel) and u.kind(rel) == 'link'


def isdir(path) -> bool:
    if os.path.isdir(path):
        return True
    u, rel = _locate(path)
    return u is not None and u.kind(rel) == 'dir'


def listdir(path) -> list:
    """Names in a directory, loose and packed (a packed run's own files are not part of its tree)."""
    names, found = set(), False
    p = _abs(path)
    try:
        names |= set(os.listdir(p))
        found = True
    except (FileNotFoundError, NotADirectoryError):
        pass
    u, rel = _locate(p)
    if u is not None:
        if u.kind(rel) == 'dir':
            found = True
            names |= {posixpath.basename(c) for c in u.children(rel)}
        if rel == '':
            names = {n for n in names if not (n in OWN or n.startswith('.swepack.'))}
    if not found:
        raise FileNotFoundError(p)
    return sorted(names)


def _entry(path, depth=0):
    """The manifest record [mtime_ns, mode, size] of a path inside a packed run (symlinks followed)."""
    u, rel = _locate(path)
    if u is None or depth > 16:
        raise FileNotFoundError(_abs(path))
    member, outside = u.resolve(rel)
    if outside is not None:
        try:
            st = os.stat(outside)
            return [st.st_mtime_ns, st.st_mode, st.st_size]
        except FileNotFoundError:
            return _entry(outside, depth + 1)
    rec = u.entries.get(member)
    if rec is None:
        raise FileNotFoundError(_abs(path))
    return rec


def getsize(path) -> int:
    try:
        return os.path.getsize(path)
    except FileNotFoundError:
        return _entry(path)[2]


def getmtime(path) -> float:
    try:
        return os.path.getmtime(path)
    except FileNotFoundError:
        return _entry(path)[0] / 1e9


@contextmanager
def open_tar(path):
    """tarfile.open on a loose archive or a member of a packed run (closed with the context)."""
    f = open(path)
    try:
        with tarfile.open(fileobj=f, mode='r:*') as tf:
            yield tf
    finally:
        f.close()


def _hidden_ok(name, pat):
    return pat.startswith('.') or not name.startswith('.')


def _match_unit(u, parts, recursive) -> list:
    """Unit-relative paths of u matching pattern components `parts` (glob.glob semantics: '*' never matches a leading
    dot; symlinks are leaves)."""
    out = []
    seen = set()

    def add(rel):
        if rel not in seen:
            seen.add(rel)
            out.append(rel)

    def everything(node):
        for c in sorted(u.children(node)):
            if posixpath.basename(c).startswith('.'):
                continue
            add(c)
            if u.kind(c) == 'dir':
                everything(c)

    def walk(node, i):
        if i == len(parts):
            if node:
                add(node)
            return
        p = parts[i]
        last = i + 1 == len(parts)
        if recursive and p == '**':
            if last:
                everything(node)
                return
            walk(node, i + 1)
            for c in sorted(u.children(node)):
                if u.kind(c) == 'dir' and not posixpath.basename(c).startswith('.'):
                    walk(c, i)
            return
        if not _glob.has_magic(p):
            c = posixpath.join(node, p) if node else p
            k = u.kind(c)
            if k is not None and (last or k == 'dir'):
                walk(c, i + 1)
            return
        for c in sorted(u.children(node)):
            name = posixpath.basename(c)
            if _hidden_ok(name, p) and fnmatch.fnmatchcase(name, p) and (last or u.kind(c) == 'dir'):
                walk(c, i + 1)

    walk('', 0)
    return out


def _loose_run(d) -> bool:
    """d is a run dir that is not packed (attempts/ next to config.json or queue/): nothing below it is a packed run,
    so glob does not look for one in its (possibly 10k) attempt dirs."""
    return os.path.isdir(os.path.join(d, 'attempts')) and (os.path.isfile(os.path.join(d, 'config.json'))
                                                           or os.path.isdir(os.path.join(d, 'queue')))


def glob(pattern, recursive=False) -> list:
    """glob.glob over loose files plus the original trees of packed runs (sorted; same form as the pattern: relative
    patterns give relative paths). A packed run's own files (_packed.zip, _done.jsonl, ...) are not listed."""
    pattern = os.fspath(pattern)
    found = set()
    for p in _glob.glob(pattern, recursive=recursive):
        name = os.path.basename(p)
        if (name in OWN or name.startswith('.swepack.')) and _unit_at(_abs(os.path.dirname(p) or '.')) is not None:
            continue
        found.add(p)
    absolute = os.path.isabs(pattern)
    cwd = '' if absolute else os.getcwd()
    pat = os.path.normpath(pattern if absolute else os.path.join(cwd, pattern))
    parts = pat.split('/')[1:]

    def emit(d, rels):
        for rel in rels:
            full = os.path.join(d, rel)
            found.add(full if absolute else os.path.relpath(full, cwd))

    def walk(d, i):
        u = _unit_at(d)
        if u is not None:
            emit(d, _match_unit(u, parts[i:], recursive))
            return
        if i >= len(parts) - 1 or _loose_run(d):
            return   # the last component's loose matches came from glob.glob; a loose run holds no packed run
        p = parts[i]
        if recursive and p == '**':
            walk(d, i + 1)
            for sub, dirs, _ in os.walk(d):
                dirs[:] = sorted(x for x in dirs if not x.startswith('.'))
                for x in list(dirs):
                    full = os.path.join(sub, x)
                    if _unit_at(full) is not None:
                        dirs.remove(x)
                    walk(full, i + 1)
            return
        if not _glob.has_magic(p):
            nd = os.path.join(d, p)
            if os.path.isdir(nd):
                walk(nd, i + 1)
            return
        try:
            with os.scandir(d) as it:
                names = sorted(e.name for e in it if _hidden_ok(e.name, p) and fnmatch.fnmatchcase(e.name, p)
                               and e.is_dir())
        except OSError:
            return
        for name in names:
            walk(os.path.join(d, name), i + 1)

    walk('/', 0)
    return sorted(found)


def attempt_files(runs, name='trial.tar.gz') -> list:
    """Every <run>/attempts/*/<name> (absolute or as given) of the runs: run dirs or glob patterns of run dirs, loose
    or packed. The helper for 'all attempt archives of these runs'."""
    if isinstance(runs, (str, os.PathLike)):
        runs = [runs]
    out = set()
    for r in runs:
        out.update(glob(os.path.join(os.fspath(r), 'attempts', '*', name)))
    return sorted(out)


def extract(run, dest, prefixes=('',)) -> int:
    """Copy the original files of a packed run under the given unit-relative prefixes (e.g. 'queue/') into dest, as
    unpack would (modes, mtimes, empty dirs, symlinks; hardlinks as copies); the run itself is not touched. For code
    that must run unchanged on a tree (a run's frozen queue State) without unpacking the run. Returns the number of
    files written."""
    u = _unit_at(_abs(run))
    if u is None:
        raise ValueError(f'{run}: not a packed run')
    dest = Path(dest)
    n = 0
    for rel, rec in sorted(u.entries.items()):
        if not any(rel == p.rstrip('/') or rel.startswith(p) for p in prefixes):
            continue
        t = dest / rel
        if stat.S_ISDIR(rec[1]):
            t.mkdir(parents=True, exist_ok=True)
            continue
        t.parent.mkdir(parents=True, exist_ok=True)
        if stat.S_ISLNK(rec[1]):
            with u.member_io(rel, rel) as m:
                os.symlink(m.read().decode(), t)
            continue
        with _open_member(u, rel, str(t)) as r, builtins.open(t, 'wb') as w:
            shutil.copyfileobj(r, w, 1 << 20)
        os.chmod(t, stat.S_IMODE(rec[1]) | 0o600)
        os.utime(t, ns=(rec[0], rec[0]))
        n += 1
    return n


class RunTree:
    """One run directory, loose or packed: the reader API on run-relative paths (absolute paths inside it work too).
    The manifest and zip index are read once per process (bounded cache) and re-checked when the zip changes."""

    def __init__(self, root):
        self.root = Path(_abs(root))

    def __repr__(self):
        return f'RunTree({str(self.root)!r}, packed={self.is_packed})'

    def path(self, rel='') -> Path:
        rel = os.fspath(rel)
        return Path(rel) if os.path.isabs(rel) else self.root / rel

    @property
    def unit(self):
        return _unit_at(str(self.root), fresh=True)

    @property
    def is_packed(self) -> bool:
        return self.unit is not None

    @property
    def manifest(self) -> dict | None:
        u = self.unit
        return u.meta if u is not None else None

    def refuse_packed(self, what='this') -> None:
        if self.is_packed:
            raise PackedRunError(self.root, what)

    def glob(self, pattern, recursive=False) -> list:
        return [Path(p) for p in glob(str(self.path(pattern)), recursive=recursive)]

    def exists(self, rel) -> bool:
        return exists(self.path(rel))

    def isfile(self, rel) -> bool:
        return isfile(self.path(rel))

    def isdir(self, rel='') -> bool:
        return isdir(self.path(rel))

    def listdir(self, rel='') -> list:
        return listdir(self.path(rel))

    def open(self, rel):
        return open(self.path(rel))

    def read_bytes(self, rel) -> bytes:
        return read_bytes(self.path(rel))

    def read_text(self, rel, encoding='utf-8', errors='strict') -> str:
        return read_text(self.path(rel), encoding, errors)

    def read_json(self, rel, default=_MISSING):
        return read_json(self.path(rel), default)

    def getsize(self, rel) -> int:
        return getsize(self.path(rel))

    def open_tar(self, rel):
        return open_tar(self.path(rel))

    def done_records(self) -> list:
        """Every queue/done/<key>.json record, in file-name order: the packed run's loose _done.jsonl index (no zip
        read), else the files."""
        idx = self.root / DONE_INDEX
        if self.is_packed and idx.exists():
            rows = [json.loads(line) for line in idx.read_text().splitlines() if line.strip()]
            return [r['record'] for r in sorted(rows, key=lambda r: r['file'])]
        return [read_json(f) for f in self.glob('queue/done/*.json')]


# ------------------------------------------------------------------------------------------------ packing (fastpack)
def zip_time(t):
    return time.localtime(min(max(t, 315705600), 4354819200))[:6]


def is_traj(rel):
    return rel.endswith('.traj.json')


def keep_loose(rel, size, keep_re=None):
    """Kept as a file (and in the zip): the files whose unit-relative path matches keep_re; without one, swepack's
    rule (top-level regular files and non-trajectory files directly in a shard*/ dir, up to 256 MB)."""
    if keep_re is not None:
        return bool(keep_re.search(rel))
    if is_traj(rel) or size > 256 << 20:
        return False
    parts = rel.split('/')
    return len(parts) == 1 or (len(parts) == 2 and parts[0].startswith('shard'))


def owner_access(top):
    for dirpath, dirnames, filenames in os.walk(top):
        for d in dirnames:
            p = os.path.join(dirpath, d)
            st = os.lstat(p)
            if stat.S_ISDIR(st.st_mode) and (st.st_mode & 0o700) != 0o700:
                os.chmod(p, stat.S_IMODE(st.st_mode) | 0o700)
        for f in filenames:
            p = os.path.join(dirpath, f)
            st = os.lstat(p)
            if stat.S_ISREG(st.st_mode) and not st.st_mode & 0o400:
                os.chmod(p, stat.S_IMODE(st.st_mode) | 0o400)


def walk(unit):
    """(rel, kind, path) under unit (kind: file, link, emptydir, dir, skip), excluding the packer's own files at the top."""
    out = []
    for dirpath, dirnames, filenames in os.walk(unit):
        dirnames.sort()
        rel_dir = os.path.relpath(dirpath, unit)
        rel_dir = '' if rel_dir == '.' else rel_dir.replace(os.sep, '/')
        entries = []
        for d in list(dirnames):
            if os.path.islink(os.path.join(dirpath, d)):
                dirnames.remove(d)
                entries.append(d)
        entries += [f for f in filenames if not (rel_dir == '' and (f in OWN or f.startswith('.swepack.')))]
        if rel_dir:
            out.append((rel_dir, 'emptydir' if not dirnames and not entries else 'dir', dirpath))
        for name in sorted(entries):
            p = os.path.join(dirpath, name)
            st = os.lstat(p)
            kind = 'link' if stat.S_ISLNK(st.st_mode) else 'file' if stat.S_ISREG(st.st_mode) else 'skip'
            out.append((f'{rel_dir}/{name}' if rel_dir else name, kind, p))
    return out


def outcome_row(rel, data, st):
    try:
        d = json.loads(data)
    except ValueError as e:
        return {'error': f'unparseable: {e}'[:200], 'size': st.st_size, 'mtime_ns': st.st_mtime_ns}
    if not isinstance(d, dict):
        return {'error': 'not an object', 'size': st.st_size, 'mtime_ns': st.st_mtime_ns}
    info = d.get('info') if isinstance(d.get('info'), dict) else {}
    cfg = ((info.get('config') or {}).get('model') or {}).get('model_kwargs') or {}
    sub = info.get('submission')
    return {'instance_id': d.get('instance_id'), 'exit_status': info.get('exit_status'),
            'grading': info.get('grading'), 'top_grading': d.get('grading'),
            'submission_len': len(sub) if isinstance(sub, str) else None, 'model_stats': info.get('model_stats'),
            'temperature': cfg.get('temperature') if isinstance(cfg, dict) else None,
            'n_messages': len(d['messages']) if isinstance(d.get('messages'), list) else None,
            'size': st.st_size, 'mtime_ns': st.st_mtime_ns}


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    tmp.write_text(json.dumps(obj, separators=(',', ':'), ensure_ascii=False))
    os.replace(tmp, path)


def zip_sig(path):
    st = os.stat(path)
    return {'size': st.st_size, 'mtime_ns': st.st_mtime_ns}


def _stat_all(entries):
    with ThreadPoolExecutor(READ_THREADS) as ex:
        return list(ex.map(lambda e: os.lstat(e[2]), entries))


def _read_file(p):
    with builtins.open(p, 'rb') as f:
        return f.read()


def _compile(keep_regex):
    return re.compile(keep_regex) if isinstance(keep_regex, str) else keep_regex


def pack_unit(unit, keep_regex=None, tmp_dir=None, level=1, min_idle_sec=MIN_IDLE_SEC):
    """Write UNIT/_packed.zip (+ _outcomes.json, _done.jsonl, .swepack.pending); the originals are not touched.
    Refuses a unit with an entry newer than min_idle_sec (0: no idle guard), or a file that changes while packed."""
    t0 = time.time()
    unit = Path(unit)
    keep_re = _compile(keep_regex)
    if (unit / DONE).exists():
        return {'status': 'already done'}
    if (unit / ZIP).exists() and (unit / PENDING).exists():
        return {'status': 'already packed (pending verify)'}
    if (unit / ZIP).exists():
        raise FileExistsError(f'{unit / ZIP} exists without a pending marker')
    clash = [n for n in OWN if (unit / n).exists()]
    if clash:   # a run that already has a file with one of our names: never shadow it
        raise FileExistsError(f'{unit}: has {clash} before packing')
    owner_access(unit)
    entries = walk(unit)
    stats = _stat_all(entries)
    if min_idle_sec:
        cutoff = time.time() - min_idle_sec
        newest = max([os.lstat(unit).st_mtime] + [st.st_mtime for st in stats])
        if newest > cutoff:
            raise RuntimeError(f'active: newest entry {time.strftime("%Y-%m-%dT%H:%M", time.localtime(newest))} '
                               f'is within the idle window')
    total = sum(st.st_size for (rel, kind, p), st in zip(entries, stats) if kind == 'file')
    stage = bool(tmp_dir) and total <= STAGE_MAX
    tmp_parent = Path(tmp_dir) if stage else unit
    tmp_parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.swepack.', suffix='.tmp', dir=tmp_parent)
    os.close(fd)
    ust = os.lstat(unit)
    meta = {'version': 1, 'packer': PACKER, 'packed_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'source': str(unit), 'keep_regex': keep_re.pattern if keep_re is not None else None,
            'unit': [ust.st_mtime_ns, ust.st_mode], 'entries': {}, 'hardlinks': {}, 'skipped': [], 'kept_loose': []}
    outcomes, seen_inode, expect, done_rows = {}, {}, {}, []
    nbytes = nfiles = 0
    staged = None
    # files read whole (small, not a hardlink to an earlier file): prefetched by threads in order, bounded window
    first_of_inode, readlist = {}, []
    for i, ((rel, kind, p), st) in enumerate(zip(entries, stats)):
        if kind != 'file':
            continue
        k = (st.st_dev, st.st_ino)
        if st.st_nlink > 1:
            if k in first_of_inode:
                continue
            first_of_inode[k] = i
        if is_traj(rel) or st.st_size < STREAM_MIN:
            readlist.append(i)
    pending, nxt, inflight = {}, 0, 0
    ex = ThreadPoolExecutor(READ_THREADS)

    def fill():
        nonlocal nxt, inflight
        while nxt < len(readlist) and len(pending) < READ_WINDOW_N and (inflight < READ_WINDOW_BYTES or not pending):
            j = readlist[nxt]
            pending[j] = ex.submit(_read_file, entries[j][2])
            inflight += stats[j].st_size
            nxt += 1
    try:
        fill()
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=level, strict_timestamps=False) as z:
            for i, (rel, kind, p) in enumerate(entries):
                st = stats[i]
                if kind == 'file':
                    nfiles += 1
                    if keep_loose(rel, st.st_size, keep_re):
                        meta['kept_loose'].append(rel)
                    key = (st.st_dev, st.st_ino)
                    if st.st_nlink > 1 and key in seen_inode:   # a hardlink to a file already stored
                        meta['hardlinks'][rel] = seen_inode[key]
                        meta['entries'][rel] = [st.st_mtime_ns, st.st_mode, st.st_size]
                        if is_traj(rel):
                            outcomes[rel] = dict(outcomes.get(seen_inode[key]) or {})
                        continue
                    info = zipfile.ZipInfo(rel, zip_time(st.st_mtime))
                    info.create_system = 3
                    info.external_attr = (stat.S_IFREG | stat.S_IMODE(st.st_mode)) << 16
                    stored = rel.lower().endswith(STORED_EXT)
                    info.compress_type = zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED
                    data = None
                    if i in pending:
                        data = pending.pop(i).result()
                        inflight -= st.st_size
                        fill()
                        n = len(data)
                        if stored:
                            z.writestr(info, data)
                        else:
                            z.writestr(info, data, compresslevel=level)
                    else:   # large files: streamed in chunks, never whole in memory
                        info.file_size = st.st_size   # lets zipfile pick zip64 up front
                        if not stored:
                            info._compresslevel = level
                        n = 0
                        with builtins.open(p, 'rb') as f, z.open(info, 'w') as w:
                            while True:
                                b = f.read(CHUNK)
                                if not b:
                                    break
                                w.write(b)
                                n += len(b)
                    st2 = os.lstat(p)
                    if n != st.st_size or st2.st_mtime_ns != st.st_mtime_ns or st2.st_size != st.st_size:
                        raise RuntimeError(f'{p}: changed while packing')
                    expect[rel] = n
                    nbytes += n
                    if st.st_nlink > 1:
                        seen_inode[key] = rel
                    if is_traj(rel):
                        outcomes[rel] = outcome_row(rel, data, st)
                    if data is not None and DONE_RE.match(rel):
                        try:
                            rec = json.loads(data)
                        except ValueError:
                            rec = {'_unparseable': data.decode('utf-8', 'replace')[:2000]}
                        done_rows.append({'file': rel, 'record': rec})
                    meta['entries'][rel] = [st.st_mtime_ns, st.st_mode, st.st_size]
                elif kind == 'link':
                    info = zipfile.ZipInfo(rel, zip_time(st.st_mtime))
                    info.create_system = 3
                    info.external_attr = (stat.S_IFLNK | 0o777) << 16
                    target = os.readlink(p)
                    z.writestr(info, target)
                    expect[rel] = len(target.encode())
                    meta['entries'][rel] = [st.st_mtime_ns, st.st_mode, len(target.encode())]
                elif kind == 'emptydir':
                    info = zipfile.ZipInfo(rel + '/', zip_time(st.st_mtime))
                    info.create_system = 3
                    info.external_attr = (stat.S_IFDIR | stat.S_IMODE(st.st_mode)) << 16 | 0x10
                    z.writestr(info, b'')
                    expect[rel + '/'] = 0
                    meta['entries'][rel] = [st.st_mtime_ns, st.st_mode, 0]
                elif kind == 'dir':
                    meta['entries'][rel] = [st.st_mtime_ns, st.st_mode, 0]
                else:
                    meta['skipped'].append(rel)
            for rel, target in meta['hardlinks'].items():
                if target not in expect:
                    raise RuntimeError(f'{unit}: hardlink {rel} -> {target} not stored')
            z.writestr(META, json.dumps(meta, separators=(',', ':')))
        ex.shutdown(wait=True)
        with zipfile.ZipFile(tmp) as z:   # structural check before anything is placed next to the originals
            got = {i.filename: i.file_size for i in z.infolist() if i.filename != META}
            if got != expect:
                raise RuntimeError(f'{unit}: zip members differ from the tree')
        if stage:
            fd, staged = tempfile.mkstemp(prefix='.swepack.', suffix='.tmp', dir=unit)
            os.close(fd)
            # O_DIRECT write: a page-cache copy to Lustre crawls (~20 MB/s per stream, many in parallel)
            r = subprocess.run(['dd', f'if={tmp}', f'of={staged}', 'bs=64M', 'oflag=direct', 'status=none'],
                               capture_output=True, text=True)
            if r.returncode != 0:
                shutil.copyfile(tmp, staged)
            if os.path.getsize(staged) != os.path.getsize(tmp):
                raise RuntimeError(f'{staged}: incomplete copy')
            os.unlink(tmp)
            tmp = None
            os.replace(staged, unit / ZIP)
            staged = None
        else:
            os.replace(tmp, unit / ZIP)
            tmp = None
        os.chmod(unit / ZIP, 0o644)
        atomic_json(unit / OUTCOMES, {'version': 1, 'unit': str(unit), 'generated_at': meta['packed_at'],
                                      'n_trajs': len(outcomes), 'trajs': outcomes})
        if done_rows:
            t = unit / f'.{DONE_INDEX}.{os.getpid()}.tmp'
            with builtins.open(t, 'w') as f:
                for r in done_rows:
                    f.write(json.dumps(r, separators=(',', ':'), ensure_ascii=False) + '\n')
            os.replace(t, unit / DONE_INDEX)
        atomic_json(unit / PENDING, {**zip_sig(unit / ZIP), 'files': nfiles, 'bytes': nbytes, 'done_rows': len(done_rows),
                                     'hardlinks': len(meta['hardlinks']), 'kept_loose': len(meta['kept_loose'])})
    except BaseException:
        ex.shutdown(wait=True, cancel_futures=True)
        for p in (tmp, staged):
            if p:
                try:
                    os.unlink(p)
                except OSError:
                    pass
        if (unit / ZIP).exists() and not (unit / PENDING).exists():
            os.unlink(unit / ZIP)
        raise
    return {'status': 'packed', 'files': nfiles, 'bytes': nbytes, 'zip_bytes': os.path.getsize(unit / ZIP),
            'done_rows': len(done_rows), 'kept_loose': len(meta['kept_loose']), 'staged': stage,
            'hardlinks': len(meta['hardlinks']), 'sec': round(time.time() - t0, 1)}


def direct_read(path):
    """The bytes of a (small) file as the storage servers hold them: an O_DIRECT read, never this node's cache."""
    r = subprocess.run(['dd', f'if={path}', 'bs=8M', 'iflag=direct', 'status=none'], capture_output=True)
    if r.returncode != 0 or len(r.stdout) != os.path.getsize(path):
        raise RuntimeError(f'direct read of {path} failed: rc={r.returncode} {r.stderr[-300:]!r}')
    return r.stdout


def direct_copy(src, tmp_dir):
    """Copy src to node-local tmp_dir with O_DIRECT reads (dd iflag=direct): the bytes come from the storage servers,
    not this node's page cache, so a write this node lost cannot hide behind its own cache."""
    Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    fd, dst = tempfile.mkstemp(prefix='.swepack.verify.', suffix='.zip', dir=tmp_dir)
    os.close(fd)
    r = subprocess.run(['dd', f'if={src}', f'of={dst}', 'bs=8M', 'iflag=direct', 'status=none'], capture_output=True,
                       text=True)
    if r.returncode != 0 or os.path.getsize(dst) != os.path.getsize(src):
        os.unlink(dst)
        raise RuntimeError(f'direct read of {src} failed: rc={r.returncode} {r.stderr[-300:]}')
    return dst


def verify_unit(unit, direct_tmp=None):
    """Re-read every member (CRC), check members, sizes and hardlinks against the manifest and the originals still on
    disk; writes .swepack.verified. direct_tmp (node-local): the zip is first copied there with O_DIRECT reads."""
    unit = Path(unit)
    if (unit / DONE).exists():
        return {'status': 'already done'}
    pend = json.loads(direct_read(unit / PENDING) if direct_tmp else (unit / PENDING).read_text())
    if zip_sig(unit / ZIP) != {k: pend[k] for k in ('size', 'mtime_ns')}:
        raise RuntimeError('zip changed since pack')
    out = json.loads(direct_read(unit / OUTCOMES) if direct_tmp else (unit / OUTCOMES).read_text())
    direct = bool(direct_tmp) and os.path.getsize(unit / ZIP) <= STAGE_MAX
    src = direct_copy(unit / ZIP, direct_tmp) if direct else unit / ZIP
    try:
        res = _verify(unit, src, out)
    finally:
        if direct:
            os.unlink(src)
    atomic_json(unit / VERIFIED, {**zip_sig(unit / ZIP), 'verified_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                  'host': os.uname().nodename, 'direct': direct})
    return res


def _verify(unit, src, out):
    nbig = 0
    with zipfile.ZipFile(src) as z:
        meta = json.loads(z.read(META))
        infos = {i.filename: i for i in z.infolist() if i.filename != META}
        # every manifest entry is a member (or a hardlink to one) with its recorded size
        for rel, (mtime_ns, mode, size) in meta['entries'].items():
            if stat.S_ISREG(mode):
                m = meta['hardlinks'].get(rel, rel)
                if m not in infos or infos[m].file_size != size:
                    raise RuntimeError(f'member {rel}: missing or size differs')
            elif stat.S_ISLNK(mode):
                if rel not in infos:
                    raise RuntimeError(f'symlink {rel} missing')
        # the originals still on disk match the manifest (same files, sizes, mtimes)
        for rel, kind, p in walk(unit):
            if kind == 'file':
                st = os.lstat(p)
                rec = meta['entries'].get(rel)
                if rec is None or rec[2] != st.st_size or rec[0] != st.st_mtime_ns:
                    raise RuntimeError(f'original {rel} not in the manifest or changed')
        # outcomes cover exactly the trajectories, and agree with the stored bytes (CRC checked while reading)
        trajs = [r for r, rec in meta['entries'].items() if stat.S_ISREG(rec[1]) and is_traj(r)]
        if sorted(trajs) != sorted(out['trajs']):
            raise RuntimeError('_outcomes.json rows differ from the trajectories')
        for name in infos:
            if not is_traj(name):
                with z.open(infos[name]) as f:   # reads and CRC-checks every member (CRC raised at EOF), in chunks
                    while f.read(CHUNK):
                        pass
                continue
            ref = out['trajs'][name]
            if infos[name].file_size >= BIG_TRAJ:   # runaway trajectories (up to 20 GB): never parsed whole
                row = _big_traj_row(z, infos[name], unit / name)
                nbig += 1
            else:
                with z.open(infos[name]) as f:
                    data = f.read()
                row = outcome_row(name, data, SimpleNamespace(st_size=0, st_mtime_ns=0))
            for k in ('instance_id', 'exit_status', 'grading', 'submission_len'):
                if row.get(k) != ref.get(k):
                    raise RuntimeError(f'_outcomes.json {name}: {k} differs from the zip')
    return {'status': 'verified', 'members': len(infos), **({'big_trajs': nbig} if nbig else {})}


def _big_traj_row(z, info, orig):
    """Outcome fields of a huge trajectory without loading it: the member is streamed (CRC) and compared byte for byte
    with the original still on disk; info (the first key) is decoded from the head, instance_id from the tail."""
    head, tail = bytearray(), b''
    with z.open(info) as f, builtins.open(orig, 'rb') as o:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            if o.read(len(b)) != b:
                raise RuntimeError(f'{info.filename}: zip bytes differ from the original')
            if len(head) < BIG_HEAD:
                head += b[:BIG_HEAD - len(head)]
            tail = (tail + b)[-BIG_TAIL:]
        if o.read(1):
            raise RuntimeError(f'{info.filename}: original is longer than the zip member')
    txt = bytes(head).decode('utf-8', 'ignore')
    m = re.match(r'\s*\{\s*"info"\s*:\s*', txt)
    if not m:
        raise RuntimeError(f'{info.filename}: "info" is not the first key, cannot check its outcome row')
    d, _ = json.JSONDecoder().raw_decode(txt, m.end())
    sub = d.get('submission')
    row = {'exit_status': d.get('exit_status'), 'grading': d.get('grading'),
           'submission_len': len(sub) if isinstance(sub, str) else None}
    ids = re.findall(rb'"instance_id"\s*:\s*("(?:[^"\\]|\\.)*")\s*[,}]', tail)
    row['instance_id'] = json.loads(ids[-1]) if ids else None
    return row


def commit_unit(unit, apply=True):
    """For a unit whose .swepack.verified matches the zip as it is now: remove every original except the kept-loose
    files, then empty directories; .swepack.pending/.verified become .swepack.done (+ PACKED-README.txt)."""
    unit = Path(unit)
    if (unit / DONE).exists() and not (unit / PENDING).exists():
        return {'status': 'already done'}
    ver = json.loads((unit / VERIFIED).read_text())
    pend = json.loads((unit / PENDING).read_text())
    sig = zip_sig(unit / ZIP)
    if sig != {k: ver[k] for k in ('size', 'mtime_ns')} or sig != {k: pend[k] for k in ('size', 'mtime_ns')}:
        raise RuntimeError('zip differs from the verified one')
    with zipfile.ZipFile(unit / ZIP) as z:
        meta = json.loads(z.read(META))
    kept = set(meta['kept_loose'])
    entries = walk(unit)
    for rel, kind, p in entries:   # last guard: nothing on disk that the verified manifest does not have
        if kind == 'file':
            rec = meta['entries'].get(rel)
            st = os.lstat(p)
            if rec is None or rec[2] != st.st_size or rec[0] != st.st_mtime_ns:
                raise RuntimeError(f'original {rel} not in the manifest or changed since verify')
    if not apply:
        return {'status': 'would commit', 'remove': sum(1 for r, k, _ in entries if k in ('file', 'link') and r not in kept)}
    files = [p for rel, kind, p in entries if kind in ('file', 'link') and rel not in kept]
    dirs = sorted((p for rel, kind, p in entries if kind in ('dir', 'emptydir')), key=lambda p: -p.count('/'))
    # The marker goes first: from here on readers take the zip for every path that is not loose, so a reader never
    # sees the originals half removed (fastpack wrote it last). A commit killed while removing resumes (above).
    if not (unit / DONE).exists():
        atomic_json(unit / DONE, {**sig, 'committing_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    _forget(unit)
    (unit / README).write_text(
        f"Packed {time.strftime('%Y-%m-%d', time.gmtime())} (tbshared/runpack.py, #706): every file of this dir is in\n"
        f"_packed.zip (lossless: bytes, modes, mtimes, symlinks, hardlinks; manifest member .swepack.json).\n"
        f"Loose: the files matching {meta.get('keep_regex')!r}"
        + ("; _done.jsonl = every queue/done record" if (unit / DONE_INDEX).exists() else '') + ".\n"
        "Readers: tbshared.runpack (RunTree, glob, open, read_json) read loose files and zip members alike.\n"
        "Resume / re-score (the queue code writes loose files): restore first:\n"
        f"  {unpack_command(unit)}\n")

    def _rm(p):
        try:
            os.unlink(p)
            return 1
        except OSError:
            return 0
    with ThreadPoolExecutor(DEL_THREADS) as ex:
        removed = sum(ex.map(_rm, files))
    failed = len(files) - removed
    for p in dirs:
        try:
            os.rmdir(p)
        except OSError:
            pass
    atomic_json(unit / DONE, {**sig, 'committed_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                              'removed': removed, 'failed': failed, 'kept_loose': len(kept)})
    for m in (PENDING, VERIFIED):
        os.unlink(unit / m)
    _forget(unit)
    return {'status': 'committed', 'removed': removed, 'failed': failed}


def abort_unit(unit) -> list:
    """Undo a pack that was not committed: remove the zip and the packer's markers and indexes (the originals were
    never touched). Returns the removed names."""
    unit = Path(unit)
    if (unit / DONE).exists():
        raise RuntimeError(f'{unit}: committed; restore it with unpack')
    removed = []
    if (unit / ZIP).exists() and not (unit / PENDING).exists():
        raise RuntimeError(f'{unit}: {ZIP} without a pending marker: not ours to remove')
    for n in (ZIP, OUTCOMES, DONE_INDEX, PENDING, VERIFIED):
        try:
            os.unlink(unit / n)
            removed.append(n)
        except FileNotFoundError:
            pass
    return removed


def unpack(unit, dest=None):
    """Restore the full original tree of UNIT/_packed.zip under DEST (default: in place). A loose file is never
    overwritten (a kept-loose file may be newer than its zip copy). In place, the restored tree is checked against the
    manifest and the pack files (zip, .swepack.done, _done.jsonl, ...) are removed: the run is loose again."""
    unit = Path(unit)
    in_place = dest is None or Path(_abs(dest)) == Path(_abs(unit))
    dest = unit if dest is None else Path(dest)
    with zipfile.ZipFile(unit / ZIP) as z:
        meta = json.loads(z.read(META))
        for info in z.infolist():
            if info.filename == META:
                continue
            rel = info.filename.rstrip('/')
            t = dest / rel
            mode = info.external_attr >> 16
            if info.filename.endswith('/'):
                t.mkdir(parents=True, exist_ok=True)
                continue
            t.parent.mkdir(parents=True, exist_ok=True)
            if os.path.lexists(t):   # a kept-loose file (possibly newer than the zip): never overwritten
                continue
            rec = meta['entries'].get(rel)
            if stat.S_ISLNK(mode):
                os.symlink(z.read(info).decode(), t)
                if rec:
                    os.utime(t, ns=(rec[0], rec[0]), follow_symlinks=False)
                continue
            with z.open(info) as r, builtins.open(t, 'wb') as w:
                shutil.copyfileobj(r, w, 1 << 20)
            if rec:
                os.chmod(t, stat.S_IMODE(rec[1]))
                os.utime(t, ns=(rec[0], rec[0]))
        for rel, src in meta['hardlinks'].items():
            t = dest / rel
            t.parent.mkdir(parents=True, exist_ok=True)
            if not os.path.lexists(t):
                os.link(dest / src, t)
        for rel, rec in sorted(meta['entries'].items(), key=lambda kv: -kv[0].count('/')):
            if stat.S_ISDIR(rec[1]):
                t = dest / rel
                t.mkdir(parents=True, exist_ok=True)
                os.chmod(t, stat.S_IMODE(rec[1]) | 0o700)
                os.utime(t, ns=(rec[0], rec[0]))
        dest.mkdir(parents=True, exist_ok=True)
        os.utime(dest, ns=(meta['unit'][0], meta['unit'][0]))
    if not in_place:
        return {'status': 'restored', 'dest': str(dest)}
    missing = [rel for rel, rec in meta['entries'].items()
               if (stat.S_ISREG(rec[1]) and not os.path.isfile(unit / rel))
               or (stat.S_ISLNK(rec[1]) and not os.path.islink(unit / rel))]
    if missing:
        raise RuntimeError(f'{unit}: {len(missing)} entries not restored (e.g. {missing[:3]}); pack files kept')
    for n in (DONE, README, DONE_INDEX, OUTCOMES, REQUEST, ZIP):   # the zip last: until then the run reads as packed
        try:
            os.unlink(unit / n)
        except FileNotFoundError:
            pass
    os.utime(unit, ns=(meta['unit'][0], meta['unit'][0]))
    _forget(unit)
    return {'status': 'unpacked', 'entries': len(meta['entries'])}


def family_of(run) -> str:
    """The keep family of a run dir: gdpval for GDPval runs (aa_evals runs/gdpval/<id>, runs_fallback/gdpval_pi/<id>),
    else queue."""
    return 'gdpval' if Path(run).parent.name in GDPVAL_PARENTS else 'queue'


def pack_run(run, family=None, keep_regex=None, tmp_dir=None, level=1, min_idle_sec=MIN_IDLE_SEC, log=None):
    """pack -> verify -> commit in one pass. Any failure before the commit rolls the pack back (the run stays loose,
    exactly as before); the error is raised."""
    run = Path(run)
    if run.name in NEVER_PACK:
        raise RuntimeError(f'{run}: a GDPval leaderboard run (closematch LEADERBOARD): never packed')
    family = family or family_of(run)
    keep = keep_regex if keep_regex is not None else FAMILY_KEEP[family]
    tmp_dir = tmp_dir or os.environ.get('_CONDOR_SCRATCH_DIR') or None
    t0 = time.time()
    r = {'family': family, 'pack': None}
    started = not (run / ZIP).exists()
    try:
        r['pack'] = pack_unit(run, keep, Path(tmp_dir) / 'runpack' if tmp_dir else None, level, min_idle_sec)
        if r['pack'].get('status') == 'already done':
            return r
        r['verify'] = verify_unit(run, (Path(tmp_dir) / 'runpack-verify') if tmp_dir else None)
        r['commit'] = commit_unit(run, True)
    except BaseException:
        if started and not (run / DONE).exists():
            try:
                abort_unit(run)
            except Exception as e:   # noqa: BLE001 - the original error matters more
                if log:
                    log(f'{run}: rollback failed: {e!r}')
        raise
    r['sec'] = round(time.time() - t0, 1)
    return r


# ------------------------------------------------------------------------------------------------ finished runs
def _names(d: Path, suffix='') -> set:
    try:
        return {p.name.removesuffix(suffix) for p in d.iterdir() if not p.name.startswith('.')}
    except (FileNotFoundError, NotADirectoryError):
        return set()


def queue_state(run) -> dict:
    """A loose queue run's state without its frozen code: items, done, live claims, queued retries, newest heartbeat."""
    run = Path(run)
    q = run / 'queue'
    done = _names(q / 'done', '.json')
    try:
        items = [tuple(line.split()[:2]) for line in (q / 'items.txt').read_text().splitlines() if line.strip()]
    except OSError:
        items = []
    first = {f'{t}__a{a}__r0' for t, a in items}
    beats = [p.stat().st_mtime for p in (run / 'workers').glob('*.json')] if (run / 'workers').is_dir() else []
    return {'items': len(items), 'unstarted': len(first - done), 'claims': sorted(_names(q / 'claims') - done),
            'retries': sorted(_names(q / 'retry', '.json') - done), 'newest_heartbeat': max(beats, default=None)}


def finished(run) -> tuple:
    """(True, '') when every queue item has an outcome, no claim is live and no retry is queued; else (False, why)."""
    s = queue_state(run)
    if not s['items']:
        return False, 'no queue/items.txt'
    if s['unstarted']:
        return False, f"{s['unstarted']} items never ran"
    if s['claims']:
        return False, f"{len(s['claims'])} live claims"
    if s['retries']:
        return False, f"{len(s['retries'])} queued retries"
    return True, ''


def newest_mtime(run) -> float:
    """Newest mtime over the run's top-level entries, jobs/, workers/ and the queue's dirs (cheap; pack's own idle guard
    checks every entry)."""
    run = Path(run)
    t = os.lstat(run).st_mtime
    for d in (run, run / 'jobs', run / 'workers'):
        try:
            with os.scandir(d) as it:
                for e in it:
                    if d == run and (e.name in OWN or e.name.startswith('.swepack.')):
                        continue
                    try:
                        t = max(t, e.stat(follow_symlinks=False).st_mtime)
                    except OSError:
                        pass
        except OSError:
            pass
    for sub in ('queue/done', 'queue/claims', 'queue/retry', 'attempts', 'serve'):
        try:
            t = max(t, os.lstat(run / sub).st_mtime)
        except OSError:
            pass
    return t


def opted_out(run, cfg=None) -> bool:
    """The run's config says never pack it automatically: {"runpack": {"auto": false}} (launchers' --no-auto-pack)."""
    if cfg is None:
        try:
            cfg = json.loads((Path(run) / 'config.json').read_text())
        except (OSError, ValueError):
            cfg = {}
    rp = cfg.get('runpack') if isinstance(cfg, dict) else None
    return isinstance(rp, dict) and rp.get('auto') is False


def env_opt_out() -> bool:
    return os.environ.get(AUTO_ENV, '1').strip().lower() in ('0', 'off', 'no', 'false')


def auto_disabled(run, cfg=None) -> str | None:
    """Why automatic packing is off for this run, or None: the global AUTO_OFF file, RUNPACK_AUTO=0, the run's config
    ({"runpack": {"auto": false}}), a GDPval leaderboard run."""
    if AUTO_OFF_FILE.exists():
        return f'{AUTO_OFF_FILE} exists'
    if env_opt_out():
        return f'{AUTO_ENV}={os.environ[AUTO_ENV]}'
    if Path(run).name in NEVER_PACK:
        return 'GDPval leaderboard run (closematch LEADERBOARD)'
    if opted_out(run, cfg):
        return 'config.json runpack.auto = false'
    return None


def _module_and_root():
    """(module name, code root) of this file: tbshared.runpack in a full checkout, aa_evals.common.runpack in a copy
    that only carries aa_evals/ (GDPval's frozen copies)."""
    here = Path(__file__).resolve()
    if here.parent.name == 'tbshared':
        return 'tbshared.runpack', here.parents[1]
    return 'aa_evals.common.runpack', here.parents[2]


def _condor_cost():
    """The CPU-job submitter next to this file (tbshared/condor_cost.py, or its aa_evals/common alias)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('_runpack_condor_cost', Path(__file__).resolve().with_name('condor_cost.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pack_job_text(run, family, python=None, quiet_min=QUIET_MIN, max_wait_h=MAX_WAIT_HOURS, jobs_dir=None) -> str:
    """The submit file of a run's pack job (on_finish): 2 CPUs / 8 GB, scratch for the staged zip and its verify copy."""
    mod, root = _module_and_root()
    jobs_dir = Path(jobs_dir or JOBS_DIR)
    run = Path(run)
    tag = re.sub(r'[^A-Za-z0-9_.-]', '_', f'{run.parent.name}-{run.name}')[-80:]
    py = python or (sys.executable if sys.executable and os.path.exists(sys.executable) else '/usr/bin/python3')
    try:
        bad = _condor_cost().bad_nodes()
    except Exception:   # noqa: BLE001 - a missing list never blocks the pack job
        bad = ()
    req = ' && '.join(f'(TARGET.UtsnameNodename != "{n}")' for n in bad) or 'True'
    return f'''universe = vanilla
executable = {py}
arguments = -m {mod} pack {run} --family {family} --wait-quiet-min {quiet_min} --max-wait-hours {max_wait_h} --request
initialdir = {root}
request_cpus = 2
request_memory = 8192
request_disk = 24G
+BypassLXCfs = "true"
+JobBatchName = "runpack-{tag}"
getenv = false
environment = "HOME=/home/user USER=user PATH=/usr/local/bin:/usr/bin:/bin PYTHONPATH={root} PYTHONNOUSERSITE=1"
requirements = {req}
output = {jobs_dir}/{tag}.$(Cluster).out
error = {jobs_dir}/{tag}.$(Cluster).err
log = {jobs_dir}/runpack.log
queue 1
'''


def on_finish(run, family=None, log=print, submit=None, cfg=None) -> dict:
    """Automatic Level-2 packing of a finished run (call it where the run is seen to finish: every queue item resolved,
    no live claim). Submits one small CPU job that waits until the run is quiet (its workers and their condor logs
    gone), then packs it (pack -> verify -> commit, rolled back on failure). Never raises: the run's own result is
    already written; a skipped or failed request leaves the run loose for the sweeper.
    submit(sub_path) -> cluster id (tests); default: tbshared.condor_cost.submit on the CPU bid ladder."""
    run = Path(run)
    try:
        why = auto_disabled(run, cfg)
        if why:
            return {'status': 'disabled', 'why': why}
        if is_packed(run):
            return {'status': 'skipped', 'why': 'already packed'}
        if (run / ZIP).exists():
            return {'status': 'skipped', 'why': 'a pack is in progress'}
        ok, why = finished(run)
        if not ok:
            return {'status': 'skipped', 'why': why}
        family = family or family_of(run)
        req = run / REQUEST
        try:   # one request per run (several workers may see it finish at once)
            fd = os.open(req, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            try:
                if time.time() - req.stat().st_mtime < REQUEST_TTL:
                    return {'status': 'skipped', 'why': 'already requested'}
            except FileNotFoundError:
                pass
            req.unlink(missing_ok=True)
            fd = os.open(req, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(fd, 'w') as f:
            f.write(json.dumps({'requested_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                'host': os.uname().nodename, 'pid': os.getpid(), 'family': family}) + '\n')
        try:
            JOBS_DIR.mkdir(parents=True, exist_ok=True)
            sub = JOBS_DIR / f'pack-{run.parent.name}-{run.name}-{time.strftime("%Y%m%dT%H%M%S")}.sub'
            sub.write_text(pack_job_text(run, family))
            if submit is not None:
                cluster = submit(sub)
            else:
                cluster = _condor_cost().submit(sub, None)[-1]['cluster']
        except Exception:
            req.unlink(missing_ok=True)
            raise
        log(f'{run}: finished; pack job {cluster} submitted (runpack, #706; opt out: config runpack.auto=false)')
        return {'status': 'requested', 'cluster': cluster, 'submit_file': str(sub), 'family': family}
    except Exception as e:   # noqa: BLE001
        log(f'{run}: automatic packing not requested: {e!r}')
        return {'status': 'error', 'error': repr(e)}


def pack_when_quiet(run, family=None, quiet_min=QUIET_MIN, max_wait_h=MAX_WAIT_HOURS, tmp_dir=None, log=print,
                    sleep=time.sleep, request=False) -> dict:
    """The pack job: wait until the run is finished and quiet (no entry newer than quiet_min), then pack_run with that
    idle window. Gives up (run left loose) after max_wait_h."""
    run = Path(run)
    deadline = time.time() + max_wait_h * 3600
    try:
        while True:
            why = auto_disabled(run) if request else None
            if why:
                return {'status': 'disabled', 'why': why}
            if is_packed(run):
                return {'status': 'already packed'}
            ok, why = finished(run)
            age = time.time() - newest_mtime(run)
            if ok and age >= quiet_min * 60:
                try:
                    return {'status': 'packed', **pack_run(run, family, tmp_dir=tmp_dir, min_idle_sec=quiet_min * 60,
                                                          log=log)}
                except RuntimeError as e:
                    if not str(e).startswith('active'):
                        raise
                    why = str(e)
            if time.time() > deadline:
                return {'status': 'gave up', 'why': why or f'newest entry {age / 60:.0f} min old'}
            log(f'{run}: waiting ({why or f"newest entry {age / 60:.0f} min old"})')
            sleep(60)
    finally:
        if request:
            try:
                (run / REQUEST).unlink()
            except FileNotFoundError:
                pass


# ------------------------------------------------------------------------------------------------ sweeper
PRUNE = {'attempts', 'queue', 'transcripts', 'code', 'node_modules', '.git', 'site-packages', 'render', 'deliverables',
         'raw', 'chunks', 'records', 'pool', 'data', 'envs', 'venvs', 'sif', 'bpb_data', 'export', 'sft'}


def find_runs(root, depth=0, out=None, max_depth=6) -> list:
    """Queue runs (a dir with queue/ and attempts/), GDPval runs (attempts/ under a gdpval/ or gdpval_pi/ dir) and
    packed runs below root, not descending into a run."""
    out = [] if out is None else out
    root = str(root)
    try:
        with os.scandir(root) as it:
            ents = [(e.name, e.is_dir(follow_symlinks=False)) for e in it]
    except OSError:
        return out
    names = {n for n, d in ents if d}
    files = {n for n, d in ents if not d}
    if 'attempts' in names and ('queue' in names or os.path.basename(os.path.dirname(root)) in GDPVAL_PARENTS):
        out.append(root)
        return out
    if ZIP in files:   # packed (or a pack in progress): listed, never descended into
        out.append(root)
        return out
    if depth >= max_depth:
        return out
    for n in sorted(names):
        if n in PRUNE or n.startswith('.'):
            continue
        find_runs(os.path.join(root, n), depth + 1, out, max_depth)
    return out


def live_job_paths(runner=subprocess.run) -> list | None:
    """Paths our live condor jobs name (Iwd, Args, Cmd, logs): a run one of them references is never swept. None
    when condor_q fails (the sweeper then refuses to --apply)."""
    try:
        r = runner(['condor_q', os.environ.get('USER', 'user'), '-af', 'Iwd', 'Args', 'Arguments', 'Cmd', 'UserLog',
                    'Out', 'Err'], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode:
        return None
    return sorted({tok for line in r.stdout.splitlines() for tok in line.split() if tok.startswith('/')})


def sweep_plan(roots, min_idle_hours, live=None, include_claims=False) -> list:
    """[(run, family, verdict)] for every run below roots: verdict 'pack' or why it is skipped."""
    now = time.time()
    rows = []
    for root in roots:
        for run in find_runs(root):
            p = Path(run)
            fam = family_of(p)
            if (p / DONE).exists() or (p / ZIP).exists():
                why = 'packed'
            elif p.name in NEVER_PACK:
                why = 'leaderboard'
            elif opted_out(p):
                why = 'opted out'
            elif (p / 'attempts' / 'index.json').exists() or (p / 'ops' / 'campaign.json').exists():
                why = 'synth campaign'   # synth/ campaigns archive themselves (synth/archive.py): never packed here
            elif live is not None and any(x == run or x.startswith(run + '/') for x in live):
                why = 'live job'
            elif now - newest_mtime(p) < min_idle_hours * 3600:
                why = 'active'
            elif fam == 'queue' and not include_claims and queue_state(p)['claims']:
                why = 'live claims'
            else:
                why = 'pack'
            rows.append((run, fam, why))
    return rows


def _sweep_job(row, tmp_dir, min_idle_sec):
    run, fam, _ = row
    return pack_run(run, fam, tmp_dir=tmp_dir, min_idle_sec=min_idle_sec)


def sweep(roots, min_idle_hours, apply=False, jobs=4, logpath=None, tmp_dir=None, include_claims=False,
          log=print, runner=subprocess.run) -> dict:
    """The safety net: pack (Level 2) every finished run below roots idle for min_idle_hours (dry run unless apply)."""
    live = live_job_paths(runner)
    if live is None and apply:
        raise SystemExit('condor_q failed: cannot rule out live jobs, nothing packed')
    rows = sweep_plan(roots, min_idle_hours, live, include_claims)
    todo = [r for r in rows if r[2] == 'pack']
    counts = {}
    for _, _, why in rows:
        counts[why] = counts.get(why, 0) + 1
    log(json.dumps({'runs': len(rows), **counts}))
    if not apply:
        for run, fam, why in rows:
            log(f'{why}\t{fam}\t{run}')
        return {'runs': len(rows), 'counts': counts, 'packed': 0, 'errors': 0}
    ok = err = 0
    out = builtins.open(logpath, 'a') if logpath else None
    try:
        with ProcessPoolExecutor(max(1, jobs)) as ex:
            futs = {ex.submit(_sweep_job, r, tmp_dir, min_idle_hours * 3600): r for r in todo}
            for fut in as_completed(futs):
                run, fam, _ = futs[fut]
                try:
                    res = fut.result()
                    line = f'{fam}\t{run}\tok\t{json.dumps(res)}'
                    ok += 1
                except Exception as e:   # noqa: BLE001 - one bad run never stops the others
                    line = f'{fam}\t{run}\terror\t{e!r}'
                    err += 1
                log(line)
                if out:
                    out.write(line + '\n')
                    out.flush()
    finally:
        if out:
            out.close()
    return {'runs': len(rows), 'counts': counts, 'packed': ok, 'errors': err}


# ------------------------------------------------------------------------------------------------ CLI
def _ls(run, pattern=None):
    t = RunTree(run)
    u = t.unit
    if u is None:
        print(f'{t.root}: loose' + (' (pack pending)' if (t.root / ZIP).exists() else ''))
    else:
        m = u.meta
        print(f"{t.root}: packed {m.get('packed_at')} by {m.get('packer')}; {len(m['entries'])} entries, "
              f"{len(m.get('kept_loose') or [])} kept loose ({m.get('keep_regex')!r}); zip {u.sig[0] / 2**30:.2f} GiB")
    if pattern:
        for p in t.glob(pattern, recursive=True):
            print(('L ' if os.path.lexists(p) else 'Z ') + str(p))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('ls', help='a run: loose or packed; matching paths (L = loose file, Z = zip member)')
    p.add_argument('run')
    p.add_argument('pattern', nargs='?')
    p = sub.add_parser('pack', help='pack -> verify -> commit (rolled back on failure)')
    p.add_argument('runs', nargs='+')
    p.add_argument('--family', choices=sorted(FAMILY_KEEP), default=None, help='default: gdpval or queue by location')
    p.add_argument('--keep-regex', default=None, help='instead of the family rule')
    p.add_argument('--min-idle-hours', type=float, default=MIN_IDLE_SEC / 3600)
    p.add_argument('--wait-quiet-min', type=float, default=None,
                   help='wait until the run is finished and quiet this long (on_finish jobs), instead of the idle guard')
    p.add_argument('--max-wait-hours', type=float, default=MAX_WAIT_HOURS)
    p.add_argument('--request', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--tmp-dir', default=os.environ.get('_CONDOR_SCRATCH_DIR') or None)
    p = sub.add_parser('unpack', help='restore the loose tree (in place: then remove the pack files)')
    p.add_argument('run')
    p.add_argument('--dest', default=None, help='restore under DEST instead (the packed run is left as it is)')
    p = sub.add_parser('sweep', help='pack every finished, idle run below the roots (dry run without --apply)')
    p.add_argument('roots', nargs='+')
    p.add_argument('--min-idle-hours', type=float, required=True)
    p.add_argument('--apply', action='store_true')
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--log', default=None)
    p.add_argument('--include-claims', action='store_true', help='also runs with claims that never finished (dead workers)')
    p.add_argument('--tmp-dir', default=os.environ.get('_CONDOR_SCRATCH_DIR') or None)
    a = ap.parse_args(argv)
    if a.cmd == 'ls':
        _ls(a.run, a.pattern)
        return 0
    if a.cmd == 'unpack':
        print(json.dumps(unpack(a.run, a.dest)))
        return 0
    if a.cmd == 'sweep':
        r = sweep(a.roots, a.min_idle_hours, a.apply, a.jobs, a.log, a.tmp_dir, a.include_claims)
        return 1 if r['errors'] else 0
    rc = 0
    for run in a.runs:
        try:
            if a.wait_quiet_min is not None:
                r = pack_when_quiet(run, a.family, a.wait_quiet_min, a.max_wait_hours, a.tmp_dir, request=a.request)
            else:
                fam = a.family or family_of(run)
                r = pack_run(run, fam, a.keep_regex, a.tmp_dir, min_idle_sec=a.min_idle_hours * 3600)
            print(f'{run}\tok\t{json.dumps(r)}', flush=True)
        except Exception as e:   # noqa: BLE001
            print(f'{run}\terror\t{e!r}', flush=True)
            rc = 1
    return rc


if __name__ == '__main__':
    sys.exit(main())
