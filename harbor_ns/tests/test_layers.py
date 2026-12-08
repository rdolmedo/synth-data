"""Delta images (#704, harbor_ns/layers.py): the diff, the delta squashfs, its verification and unpacking.

Uses the real squashfs tools (mksquashfs, unsquashfs, squashfuse), like the builder."""
import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from harbor_ns import layers, owners

pytestmark = pytest.mark.skipif(not (shutil.which('mksquashfs') and shutil.which('unsquashfs')
                                     and shutil.which('squashfuse') and os.path.exists('/dev/fuse')),
                                reason='needs mksquashfs, unsquashfs and squashfuse')

T0 = 1_600_000_000
OWNER = 'user.harborns.owner'


def put(root, rel, data=b'', mode=0o644, mtime=T0):
    p = Path(os.fsdecode(os.path.join(os.fsencode(root), os.fsencode(rel).lstrip(b'/'))))
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        os.chmod(p, 0o644)
    p.write_bytes(data)
    os.chmod(p, mode)
    os.utime(p, (mtime, mtime))
    return p


def settle_dirs(root, mtime=T0):
    """Fixed directory mtimes (deepest first), so only the edits below show up in a directory's mtime."""
    dirs = [r for r, _, _ in os.walk(root)]
    for d in sorted(dirs, key=lambda x: -x.count('/')):
        os.utime(d, (mtime, mtime))


def make_base(root: Path) -> Path:
    root.mkdir()
    put(root, 'etc/hosts', b'127.0.0.1 localhost\n')
    put(root, 'etc/os-release', b'ID=test\n')
    put(root, 'usr/bin/tool', b'#!/bin/sh\necho tool\n', 0o755)
    put(root, 'usr/bin/tool2', b'#!/bin/sh\necho tool2\n', 0o755)
    put(root, 'usr/bin/su', b'ELF-su', 0o4755)
    put(root, 'usr/lib/libx.so', os.urandom(65536), 0o755)
    put(root, 'usr/share/doc.txt', b'version one\n')
    put(root, 'usr/share/ro.txt', b'read only\n', 0o444)
    put(root, 'usr/share/rodir/x', b'x\n')
    put(root, 'usr/share/sp ace', b'space\n')
    put(root, b'usr/share/\xff-bytes', b'not utf-8\n')
    put(root, 'opt/gone/sub/file', b'deleted with its directory\n')
    put(root, 'opt/todir', b'a file that becomes a directory\n')
    put(root, 'opt/tofile/child', b'a directory that becomes a file\n')
    for a, b in (('a', 'b'), ('c', 'd'), ('e', 'f')):   # hardlink pairs: broken, modified in place, one removed
        put(root, f'usr/bin/{a}', f'linked {a}{b}\n'.encode(), 0o755)
        os.link(root / f'usr/bin/{a}', root / f'usr/bin/{b}')
    os.symlink('tool', root / 'usr/bin/link')
    os.symlink('/etc/hosts', root / 'etc/alt')
    os.symlink('usr/lib', root / 'lib')
    (root / 'var/empty').mkdir(parents=True)
    (root / 'var/run').mkdir(parents=True)
    os.mkfifo(root / 'var/run/base.fifo')
    (root / 'tmp').mkdir()
    os.chmod(root / 'tmp', 0o1777)
    os.chmod(root / 'usr/share/rodir', 0o555)
    settle_dirs(root)
    return root


def make_image(base: Path, root: Path) -> Path:
    """base + every kind of change a Dockerfile can make."""
    subprocess.run(['cp', '-a', '--reflink=auto', str(base), str(root)], check=True)
    t1 = T0 + 1000
    os.unlink(root / 'usr/share/sp ace')                                    # deletion
    shutil.rmtree(root / 'opt/gone')                                        # a directory subtree
    os.rmdir(root / 'var/empty')                                            # an empty directory
    os.chmod(root / 'etc/hosts', 0o600)                                     # mode only
    os.utime(root / 'usr/bin/tool', (t1, t1))                               # mtime only
    os.setxattr(root / 'usr/lib/libx.so', OWNER, b'1000:1000')              # owner record only (nsfake chown)
    p = root / 'usr/share/doc.txt'                                          # same size and mtime, new content
    p.write_bytes(b'version two\n')
    os.utime(p, (T0, T0))
    os.unlink(root / 'usr/bin/link')                                        # symlink retargeted
    os.symlink('tool2', root / 'usr/bin/link')
    os.unlink(root / 'etc/alt')                                             # symlink -> file
    put(root, 'etc/alt', b'now a file\n', mtime=t1)
    os.unlink(root / 'opt/todir')                                           # file -> directory
    put(root, 'opt/todir/inside', b'in the new directory\n', mtime=t1)
    shutil.rmtree(root / 'opt/tofile')                                      # directory -> file
    put(root, 'opt/tofile', b'now a file\n', mtime=t1)
    os.unlink(root / 'usr/bin/a')                                           # base hardlink broken (b unchanged)
    put(root, 'usr/bin/a', b'replaced a\n', 0o755, t1)
    with open(root / 'usr/bin/c', 'ab') as f:                               # hardlinked pair modified in place
        f.write(b'more\n')
    os.unlink(root / 'usr/bin/f')                                           # e loses its second link
    (root / 'usr/local/bin').mkdir(parents=True)
    os.link(root / 'usr/bin/tool2', root / 'usr/local/bin/tool2')          # new link to a base file
    put(root, 'app/main.py', b'print("task")\n', 0o644, t1)                 # new files
    put(root, 'app/data.bin', os.urandom(200_000), 0o640, t1)
    os.link(root / 'app/main.py', root / 'app/main-link.py')                # new hardlink pair
    put(root, 'app/suid', b'ELF', 0o4755, t1)                               # set-id bits
    os.symlink('/app/v1', root / 'app/current')                             # new symlink (dangling)
    (root / 'app/empty').mkdir()                                            # new empty directory
    os.mkfifo(root / 'app/new.fifo')                                        # special files
    os.mknod(root / 'app/sock', stat.S_IFSOCK | 0o600)
    os.setxattr(root / 'app', OWNER, b'1001:1001')                          # owner record on a directory
    os.setxattr(root / 'app/main.py', OWNER, b'1001:1001')
    put(root, '.dockerenv', b'', 0o644, t1)                                 # top-level dotfile with an owner
    os.setxattr(root / '.dockerenv', OWNER, b'0:1001')
    put(root, b'usr/share/\xfe-dir/file', b'non-utf-8 directory\n', mtime=t1)
    os.chmod(root / 'usr/share/rodir', 0o755)                               # a file added in a read-only dir
    put(root, 'usr/share/rodir/new', b'new\n', mtime=t1)
    os.chmod(root / 'usr/share/rodir', 0o555)
    os.chmod(root / 'usr/share/ro.txt', 0o644)                              # a read-only base file replaced
    put(root, 'usr/share/ro.txt', b'read only, changed\n', 0o444, t1)
    os.chmod(root / 'tmp', 0o1777)
    os.chmod(root, 0o750)                                                   # the root directory itself
    return root


@pytest.fixture
def trees(tmp_path):
    base = make_base(tmp_path / 'base')
    image = make_image(base, tmp_path / 'image')
    return base, image


def reconstruct(base: Path, delta: Path, layout: dict, dest: Path) -> dict:
    """What an unpack gives: a copy of the base + the delta, with the delta's xattrs (squashfuse)."""
    layers.reflink_copy(base, dest)
    layers.apply_delta(dest, delta, layout)
    xa = layers.sqfs_xattrs(delta, dest.parent)
    return layers.overlay_xattrs(layers.scan(dest), xa, xa.keys())


def test_delta_reconstructs_every_kind_of_change(trees, tmp_path):
    base, image = trees
    A, B = layers.scan(base), layers.scan(image)
    out, layout = layers.make_delta(base, A, image, B, tmp_path / 'work', fraction=1.0)
    assert layout['format'] == layers.FORMAT and layout['sha256'] == layers.sha256_file(out)
    assert layout['bytes'] == out.stat().st_size
    assert set(layout['deleted']) == {'/usr/share/sp ace', '/opt/gone', '/var/empty', '/usr/bin/f'}
    for p in ('/usr/bin/a', '/usr/bin/b', '/usr/bin/c', '/usr/bin/d', '/usr/bin/e', '/etc/alt', '/opt/todir',
              '/opt/tofile', '/usr/bin/link', '/usr/share/ro.txt', '/usr/share/doc.txt', '/etc/hosts',
              '/usr/bin/tool', '/usr/lib/libx.so', '/usr/bin/tool2'):
        assert p in layout['replaced'], p
    assert {'/usr/share', '/opt', '/var', '/usr/bin', '/etc', '/usr/lib'} == set(layout['dirs'])   # parents of removals
    got = reconstruct(base, out, layout, tmp_path / 'recon')
    assert layers.compare(B, got) == []
    # spot checks of the unpacked tree itself
    r = tmp_path / 'recon'
    assert (r / 'usr/share/doc.txt').read_bytes() == b'version two\n'
    assert (r / 'usr/bin/b').read_bytes() == b'linked ab\n' and (r / 'usr/bin/a').read_bytes() == b'replaced a\n'
    assert os.stat(r / 'usr/bin/c').st_ino == os.stat(r / 'usr/bin/d').st_ino
    assert os.stat(r / 'usr/bin/a').st_ino != os.stat(r / 'usr/bin/b').st_ino
    assert os.stat(r / 'usr/local/bin/tool2').st_ino == os.stat(r / 'usr/bin/tool2').st_ino
    assert os.readlink(r / 'usr/bin/link') == 'tool2' and os.readlink(r / 'app/current') == '/app/v1'
    assert stat.S_ISFIFO(os.lstat(r / 'app/new.fifo').st_mode) and stat.S_ISSOCK(os.lstat(r / 'app/sock').st_mode)
    assert stat.S_IMODE(os.lstat(r / 'usr/share/rodir').st_mode) == 0o555
    assert stat.S_IMODE(os.lstat(r / 'app/suid').st_mode) == 0o755   # rootless unsquashfs drops set-id bits (flat too)
    assert stat.S_IMODE(os.lstat(r).st_mode) == 0o750
    assert (r / 'app/empty').is_dir() and not (r / 'var/empty').exists() and not (r / 'opt/gone').exists()
    assert os.path.exists(os.path.join(os.fsencode(r), b'usr/share/\xfe-dir/file'))


def test_owners_of_a_delta_image_are_base_plus_delta_minus_removed(tmp_path):
    base = make_base(tmp_path / 'base')
    for rel, owner in (('etc/os-release', b'7:7'),        # a base record that stays
                       ('usr/share/doc.txt', b'8:8'),     # one the image drops with its new content
                       ('opt/gone/sub/file', b'9:9')):    # one under a removed directory
        os.setxattr(base / rel, OWNER, owner)
        os.utime(base / rel, (T0, T0))
    image = make_image(base, tmp_path / 'image')
    os.removexattr(image / 'usr/share/doc.txt', OWNER)
    A, B = layers.scan(base), layers.scan(image)
    out, layout = layers.make_delta(base, A, image, B, tmp_path / 'work', fraction=1.0)
    rec = tmp_path / 'recon'
    layers.reflink_copy(base, rec)
    layers.apply_delta(rec, out, layout)
    oj = tmp_path / 'owners.json'
    owners.owners_from_delta(out, rec, oj)
    want = sorted((p, ug[0], ug[1]) for p, ug in owners._scan(image).items() if ug)
    got = [tuple(x) for x in json.loads(oj.read_text())]
    assert got == want
    assert ('/etc/os-release', 7, 7) in got and ('/.dockerenv', 0, 1001) in got and ('/app', 1001, 1001) in got
    assert not any(p.startswith('/opt/gone') or p == '/usr/share/doc.txt' for p, _, _ in got)


def test_owners_scan_keeps_top_level_dotfiles(tmp_path):
    put(tmp_path, '.hidden', b'')
    os.setxattr(tmp_path / '.hidden', OWNER, b'1:2')
    assert owners._scan(tmp_path)['/.hidden'] == (1, 2)


def test_a_wrong_reconstruction_is_never_persisted(trees, tmp_path, monkeypatch):
    base, image = trees
    real = layers.apply_delta

    def skips_deletions(root, delta, layout, log=None):
        return real(root, delta, {**layout, 'deleted': []}, log)
    monkeypatch.setattr(layers, 'apply_delta', skips_deletions)
    with pytest.raises(layers.DeltaError, match='reconstruction differs'):
        layers.make_delta(base, layers.scan(base), image, layers.scan(image), tmp_path / 'work', fraction=1.0)
    assert not (tmp_path / 'work/recon').exists() and not (tmp_path / 'work/staging').exists()


def test_a_delta_that_is_not_clearly_smaller_is_refused(trees, tmp_path):
    base, image = trees
    with pytest.raises(layers.DeltaError, match='not clearly smaller'):
        layers.make_delta(base, layers.scan(base), image, layers.scan(image), tmp_path / 'work', fraction=0.01)


def test_staging_never_changes_the_image(trees, tmp_path):
    base, image = trees
    before = layers.scan(image)
    layers.make_delta(base, layers.scan(base), image, before, tmp_path / 'work', fraction=1.0)
    assert layers.compare(before, layers.scan(image)) == []


def test_scan_sees_same_size_same_mtime_content_changes(tmp_path):
    a = put(tmp_path / 'a', 'f', b'one')
    b = put(tmp_path / 'b', 'f', b'two')
    assert os.stat(a).st_mtime == os.stat(b).st_mtime
    settle_dirs(tmp_path)
    plan = layers.diff(layers.scan(tmp_path / 'a'), layers.scan(tmp_path / 'b'))
    assert plan.staged == ['/f'] and plan.replaced == ['/f']


def test_sqfs_sha256_sidecar(tmp_path):
    f = tmp_path / 'b.sqfs'
    f.write_bytes(b'one')
    h = layers.sqfs_sha256(f)
    side = json.loads((tmp_path / 'b.sqfs.sha256').read_text())
    assert side['sha256'] == h and side['size'] == 3
    f.write_bytes(b'two')
    os.utime(f, ns=(1, 2))
    assert layers.sqfs_sha256(f) != h
    g = tmp_path / 'c.sqfs'
    g.write_bytes(b'one')
    assert layers.sqfs_sha256(g, sidecar=False) == h and not (tmp_path / 'c.sqfs.sha256').exists()


def test_image_layout_env(monkeypatch):
    monkeypatch.delenv(layers.LAYOUT_ENV, raising=False)
    assert layers.image_layout() == 'delta'
    monkeypatch.setenv(layers.LAYOUT_ENV, 'flat')
    assert layers.image_layout() == 'flat'
    monkeypatch.setenv(layers.LAYOUT_ENV, 'delta')
    assert layers.image_layout() == 'delta'


def test_layout_paths_never_leave_the_rootfs(tmp_path):
    root = tmp_path / 'root'
    (root / 'etc').mkdir(parents=True)
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'precious').write_text('keep')
    os.symlink(str(outside), root / 'link')
    empty = tmp_path / 'empty.sqfs'
    (tmp_path / 'e').mkdir()
    subprocess.run(['mksquashfs', str(tmp_path / 'e'), str(empty), '-quiet', '-no-progress'], check=True)
    for bad in ({'deleted': ['/../outside/precious']}, {'deleted': ['/link/precious']}, {'replaced': ['etc']},
                {'dirs': {'/link': [0o700, 0]}}, {'dirs': {'/link/x/..': [0o700, 0]}}, {'deleted': ['/']}):
        with pytest.raises(RuntimeError):
            layers.apply_delta(root, empty, bad)
    assert (outside / 'precious').read_text() == 'keep' and stat.S_IMODE(os.stat(outside).st_mode) != 0o700
