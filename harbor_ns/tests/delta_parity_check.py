"""Parity of delta images with the flat images they replace, on real images (#704). Manual check, not a unit test.

  python -m harbor_ns.tests.delta_parity_check --source /data/aai/tbench/harbor_ns --work DIR --keys-file keys.txt

The source shared root is only read: the sample's flat images and their bases are copied to DIR/shared, converted
there with harbor_ns.migrate_delta --apply, and every converted image is unpacked by the builder's own delta path
(ImageStore._unpack_delta, owners.json included) and compared with the original flat image unpacked as the builder
unpacks flat images (unsquashfs -no-xattrs, owners.owners_from_sqfs). The comparison is written independently of
layers.py: every path's type, mode, size, mtime, link target and device number, regular files byte for byte, the
hardlink groups, owners.json, and the user xattrs of every path (squashfuse mounts of the flat image and the delta;
the builder unpacks bases without xattrs, so a path the delta does not carry has none).
Writes DIR/parity.jsonl (one line per image, a summary last) and prints the summary.
"""
import argparse
import asyncio
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harbor_ns import builder, layers, migrate_delta, owners
from harbor_ns.builder import ImageStore
from harbor_ns.sandbox import RuntimeConfig


def tree(root: str) -> tuple[dict, dict]:
    """{relpath bytes: (type, mode, size, mtime, target)} and {(dev, ino): [paths]} of a tree, from os.lstat."""
    out, inodes = {}, {}
    rootb = os.fsencode(root)
    for dirpath, dirs, files in os.walk(rootb):
        for name in [b'', *dirs, *files] if dirpath == rootb else [*dirs, *files]:
            p = os.path.join(dirpath, name) if name else dirpath
            rel = b'/' + os.path.relpath(p, rootb) if name else b'/'
            st = os.lstat(p)
            fmt = st.st_mode & 0o170000
            target = os.readlink(p) if fmt == 0o120000 else (st.st_rdev if fmt in (0o020000, 0o060000) else None)
            out[rel] = (fmt, st.st_mode & 0o7777, st.st_size if fmt == 0o100000 else None, int(st.st_mtime), target)
            if fmt != 0o040000 and st.st_nlink > 1:
                inodes.setdefault((st.st_dev, st.st_ino), []).append(rel)
    return out, inodes


def same_bytes(a: bytes, b: bytes) -> bool:
    with open(a, 'rb') as fa, open(b, 'rb') as fb:
        while True:
            x, y = fa.read(1 << 20), fb.read(1 << 20)
            if x != y:
                return False
            if not x:
                return True


def xattrs(sqfs: Path, parent: Path) -> dict:
    """{relpath bytes: {name: value}} of the user xattrs in a squashfs (squashfuse)."""
    out = {}
    with layers.mounted(sqfs, parent) as mnt:
        top = os.fsencode(mnt)
        for dirpath, dirs, files in os.walk(top):
            for name in [b'', *dirs, *files] if dirpath == top else [*dirs, *files]:
                p = os.path.join(dirpath, name) if name else dirpath
                rel = b'/' + os.path.relpath(p, top) if name else b'/'
                xa = {}
                for n in os.listxattr(p, follow_symlinks=False):
                    if n.startswith('user.'):
                        xa[n] = os.getxattr(p, n, follow_symlinks=False)
                out[rel] = xa
    return out


def compare_trees(ref: str, got: str, limit: int = 20) -> list[str]:
    a, ai = tree(ref)
    b, bi = tree(got)
    bad = []
    for p in sorted(a.keys() | b.keys()):
        if a.get(p) != b.get(p):
            bad.append(f'{p!r}: {a.get(p)} | {b.get(p)}')
        elif a[p][0] == 0o100000 and not same_bytes(os.fsencode(ref) + p, os.fsencode(got) + p):
            bad.append(f'{p!r}: content differs')
    groups = lambda inodes: sorted(sorted(g) for g in inodes.values() if len(g) > 1)  # noqa: E731
    if groups(ai) != groups(bi):
        bad.append(f'hardlink groups differ: {len(groups(ai))} vs {len(groups(bi))}')
    return bad[:limit] + ([f'... {len(bad) - limit} more'] if len(bad) > limit else [])


def copy_sample(source: Path, shared: Path, orig: Path, keys: list[str]) -> list[str]:
    for d in (shared / 'images', shared / 'bases', shared / 'logs', orig):
        d.mkdir(parents=True, exist_ok=True)
    kept, bases = [], set()
    for key in keys:
        src = source / 'images' / key
        if not (src.with_suffix('.sqfs').exists() and src.with_suffix('.json').exists()):
            continue
        shutil.copyfile(src.with_suffix('.sqfs'), orig / f'{key}.sqfs')
        shutil.copyfile(orig / f'{key}.sqfs', shared / 'images' / f'{key}.sqfs')
        shutil.copyfile(src.with_suffix('.json'), shared / 'images' / f'{key}.json')
        ref = json.loads(src.with_suffix('.json').read_text()).get('base')
        if isinstance(ref, str):
            bases |= {ref, builder.debianize_ref(ref)}
        kept.append(key)
    for ref in bases:
        b = source / 'bases' / f'{builder._safe_name(ref)}.sqfs'
        if b.exists() and b.with_suffix('.json').exists() and not (shared / 'bases' / b.name).exists():
            shutil.copyfile(b, shared / 'bases' / b.name)
            shutil.copyfile(b.with_suffix('.json'), shared / 'bases' / b.with_suffix('.json').name)
    return kept


def check_one(work: Path, store: ImageStore, key: str, rec: dict) -> dict:
    shared = store.shared_root
    js = json.loads((shared / 'images' / f'{key}.json').read_text())
    layout = js['layout']
    d = store.image_dir(key)
    layers.remove_tree(d)
    d.mkdir(parents=True)
    t0 = time.time()
    asyncio.run(store._unpack_delta(key, d, layout))       # the builder's delta unpack (owners.json too)
    unpack_s = round(time.time() - t0, 1)
    ref = work / 'ref' / key
    layers.remove_tree(ref)
    ref.mkdir(parents=True)
    orig = work / 'orig' / f'{key}.sqfs'
    t0 = time.time()
    subprocess.run(['unsquashfs', '-q', '-n', '-no-xattrs', '-d', str(ref / 'rootfs'), str(orig)], check=True)
    flat_s = round(time.time() - t0, 1)
    owners.owners_from_sqfs(orig, ref / 'owners.json')
    bad = compare_trees(str(ref / 'rootfs'), str(d / 'rootfs'))
    if json.loads((ref / 'owners.json').read_text()) != json.loads((d / 'owners.json').read_text()):
        bad.append('owners.json differs')
    fx = xattrs(orig, work / 'mnt')
    dx = xattrs(shared / 'images' / f'{key}.delta.sqfs', work / 'mnt')
    xbad = [p for p in fx if fx[p] != dx.get(p, {})] + [p for p in dx if p not in fx]
    if xbad:
        bad.append(f'user xattrs differ on {len(xbad)} paths, e.g. {xbad[:3]}')
    out = {**rec, 'parity': 'ok' if not bad else 'MISMATCH', 'problems': bad, 'paths': len(tree(str(ref / 'rootfs'))[0]),
           'xattr_paths': sum(1 for v in fx.values() if v), 'owners': len(json.loads((d / 'owners.json').read_text())),
           'unpack_delta_s': unpack_s, 'unpack_flat_s': flat_s}
    layers.remove_tree(ref)
    layers.remove_tree(d)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', type=Path, required=True, help='shared root to sample (only read)')
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--keys-file', type=Path, required=True)
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    os.environ['HARBOR_NS_MULTIUID'] = '1'          # owners.json on every unpack
    keys = [k.strip() for k in a.keys_file.read_text().split() if k.strip()]
    shared, orig = a.work / 'shared', a.work / 'orig'
    assert shared.resolve() != a.source.resolve()
    t0 = time.time()
    keys = copy_sample(a.source, shared, orig, keys)
    print(f'copied {len(keys)} images in {time.time() - t0:.0f}s', flush=True)
    man = a.work / 'migrate.jsonl'
    migrate_delta.main(['--shared', str(shared), '--apply', '--keys', *keys, '--jobs', str(a.jobs),
                        '--scratch', str(a.work / 'mig'), '--manifest', str(man)])
    recs = [json.loads(x) for x in man.read_text().splitlines()]
    recs = [r for r in recs if r.get('key')]
    tmp = Path(tempfile.mkdtemp(dir=a.work))
    rt = RuntimeConfig(nsinit=tmp / 'nsinit', work_root=tmp / 'boxes', nsfake=tmp / 'nsfake.so')
    store = ImageStore(local_root=a.work / 'node', shared_root=shared, rt=rt, nsfake=rt.nsfake)
    results = []
    with open(a.work / 'parity.jsonl', 'w') as f:
        def one(rec):
            if rec.get('status') != 'converted':
                return {**rec, 'parity': 'n/a (flat)'}
            try:
                return check_one(a.work, store, rec['key'], rec)
            except Exception as e:  # noqa: BLE001
                return {**rec, 'parity': 'ERROR', 'problems': [repr(e)[:500]]}
        with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
            for r in ex.map(one, recs):
                results.append(r)
                f.write(json.dumps(r) + '\n')
                f.flush()
                print(f"{r['key']} {r.get('base')} {r.get('status')} parity={r['parity']} "
                      f"flat={r.get('flat_bytes')} delta={r.get('delta_bytes')} {r.get('reason', '')[:120]}",
                      flush=True)
        per = {}
        for r in results:
            s = per.setdefault(r.get('base'), {'images': 0, 'converted': 0, 'flat_kept': 0, 'parity_ok': 0,
                                               'mismatch': 0, 'flat': [], 'delta': [], 'flat_kept_reasons': []})
            s['images'] += 1
            if r.get('status') == 'converted':
                s['converted'] += 1
                s['flat'].append(r['flat_bytes'])
                s['delta'].append(r['delta_bytes'])
                s['parity_ok' if r['parity'] == 'ok' else 'mismatch'] += 1
            else:
                s['flat_kept'] += 1
                s['flat_kept_reasons'].append(f"{r['key']}: {r.get('status')}: {r.get('reason', '')[:200]}")
        for s in per.values():
            fl, de = s.pop('flat'), s.pop('delta')
            s.update(flat_total=sum(fl), delta_total=sum(de), flat_median=statistics.median(fl) if fl else None,
                     delta_median=statistics.median(de) if de else None,
                     delta_over_flat=round(sum(de) / sum(fl), 4) if fl else None)
        summary = {'summary': True, 'images': len(results),
                   'parity_ok': sum(r['parity'] == 'ok' for r in results),
                   'mismatch': sum(r['parity'] in ('MISMATCH', 'ERROR') for r in results), 'per_base': per}
        f.write(json.dumps(summary) + '\n')
    print(json.dumps(summary, indent=1))
    return 0 if summary['mismatch'] == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
