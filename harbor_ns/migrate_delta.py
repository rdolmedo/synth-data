"""Convert flat images in a harbor_ns shared cache to deltas on their bases (#704; see layers.py).

  python -m harbor_ns.migrate_delta --shared /data/aai/tbench/harbor_ns                  # dry run: manifest only
  python -m harbor_ns.migrate_delta --shared ROOT --base local/tasksynth-base:2 --apply       # convert in place
  python -m harbor_ns.migrate_delta --shared ROOT --keys-file keys.txt --jobs 4 --manifest m.jsonl

Each flat image (<key>.sqfs whose <key>.json has no delta layout) on a persisted base (<shared>/bases/<ref>.sqfs, ref
from the json's "base") is unpacked in local scratch with its user xattrs (squashfuse), diffed against the base, and
the delta verified exactly as the builder verifies a new one (a copy of the base with the delta applied must be the
same tree: paths, types, sizes, modes, mtimes, link targets, hardlinks, user xattrs, content hashes). Images whose
delta is not clearly smaller (built on another version of a moving tag, or replacing most of the base), whose base
is not persisted, or that fail verification stay flat.

Dry run (default): nothing in the shared root is written, not even the base sha256 sidecars. --apply, per image:
<key>.delta.sqfs written, then <key>.json rewritten with the layout, then <key>.sqfs removed; an image whose
squashfs or json changed while it was converted is skipped. Every image gets one line in the manifest (jsonl), and
a summary goes to stdout and the manifest's last line.

Run it where no builder from a checkout older than #704 reads the cache: such a builder finds no <key>.sqfs, rebuilds
the image and persists it flat again (correct, but the conversion is undone). Never delete a base in <shared>/bases
while a delta references it (the summary lists the bases referenced).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from . import layers
from .builder import _safe_name, _write_meta, debianize_ref


@dataclass
class Base:
    ref: str
    sqfs: Path
    sha256: str
    bytes: int
    root: Path
    manifest: dict


def _stat(p: Path):
    try:
        st = os.stat(p)
    except OSError:
        return None
    return st.st_ino, st.st_size, st.st_mtime_ns


def candidates(shared: Path, keys: set[str] | None, bases: set[str] | None, retry_flat: bool) -> tuple[list, list]:
    """([(key, base ref, meta)], [skip records]) for the flat images of a shared root."""
    images = shared / "images"
    todo, skipped = [], []
    names = keys if keys is not None else [n[:-5] for n in os.listdir(images) if n.endswith(".json")]
    for key in sorted(names):
        js = images / f"{key}.json"
        try:
            meta = json.loads(js.read_text())
        except (OSError, ValueError) as e:
            skipped.append({"key": key, "status": "skipped", "reason": f"unreadable json: {e}"})
            continue
        layout = meta.get("layout") if isinstance(meta.get("layout"), dict) else {}
        fmt = layout.get("format") or "flat"
        ref = meta.get("base")
        if bases is not None and ref not in bases:
            continue
        rec = {"key": key, "base": ref}
        if fmt != "flat":
            skipped.append({**rec, "status": "skipped", "reason": f"already {fmt}"})
            continue
        if layout and not retry_flat:
            skipped.append({**rec, "status": "skipped", "reason": f"persisted flat on purpose: {layout.get('reason')}"})
            continue
        if not (images / f"{key}.sqfs").exists():
            skipped.append({**rec, "status": "skipped", "reason": "no <key>.sqfs"})
            continue
        found = None
        for r in dict.fromkeys(x for x in (ref, debianize_ref(ref) if isinstance(ref, str) else None) if x):
            sq = shared / "bases" / f"{_safe_name(r)}.sqfs"
            if sq.exists() and sq.with_suffix(".json").exists():
                found = r
                break
        if found is None:
            skipped.append({**rec, "status": "flat", "reason": f"base {ref!r} is not persisted in {shared / 'bases'}",
                            "flat_bytes": (images / f"{key}.sqfs").stat().st_size})
            continue
        todo.append((key, found, meta))
    return todo, skipped


def prepare_base(shared: Path, ref: str, scratch: Path, sidecar: bool) -> Base:
    sqfs = shared / "bases" / f"{_safe_name(ref)}.sqfs"
    d = scratch / "bases" / _safe_name(ref)
    root = d / "rootfs"
    sha = layers.sqfs_sha256(sqfs, sidecar=sidecar)
    info = {"sha256": sha}
    if not (d / "ok").exists():
        layers.remove_tree(d)
        d.mkdir(parents=True)
        r = subprocess.run(["unsquashfs", "-q", "-n", "-no-xattrs", "-d", str(root), str(sqfs)], capture_output=True,
                           text=True)
        if r.returncode != 0:
            raise RuntimeError(f"unsquashfs {sqfs} failed: {r.stderr[-500:]}")
        if layers.sqfs_sha256(sqfs, sidecar=sidecar) != sha:
            raise RuntimeError(f"{sqfs} changed while it was unpacked")
        (d / "ok").write_text(sha)
    manifest = layers.load_manifest(d / "manifest.json", **info)
    if manifest is None:
        manifest = layers.scan(root)
        layers.save_manifest(d / "manifest.json", manifest, **info)
    return Base(ref, sqfs, sha, sqfs.stat().st_size, root, manifest)


def convert(shared: Path, key: str, meta: dict, base: Base, scratch: Path, apply: bool, processors: int) -> dict:
    images = shared / "images"
    flat, js, dst = images / f"{key}.sqfs", images / f"{key}.json", images / f"{key}.delta.sqfs"
    rec = {"key": key, "base": base.ref}
    work = scratch / "work" / key
    t0 = time.time()
    try:
        before = (_stat(flat), _stat(js))
        rec["flat_bytes"] = before[0][1]
        layers.remove_tree(work)
        work.mkdir(parents=True)
        img = work / "image"
        r = subprocess.run(["unsquashfs", "-q", "-n", "-no-xattrs", "-d", str(img), str(flat)], capture_output=True,
                           text=True)
        if r.returncode != 0:
            raise layers.DeltaError(f"unsquashfs of the flat image failed ({r.returncode}): {r.stderr[-300:]}")
        layers.restore_xattrs(img, layers.sqfs_xattrs(flat, work))
        image = layers.scan(img)
        out, layout = layers.make_delta(base.root, base.manifest, img, image, work / "delta", processors=processors)
        layout.update(base=base.ref, base_sha256=base.sha256, base_bytes=base.bytes, file=dst.name)
        rec.update(delta_bytes=layout["bytes"], entries=layout["entries"], delta_raw=layout["delta_bytes"],
                   image_raw=layout["image_bytes"], deleted=len(layout["deleted"]), replaced=len(layout["replaced"]))
        if not apply:
            rec["status"] = "would-convert"
        elif (_stat(flat), _stat(js)) != before:
            rec.update(status="skipped", reason="the image changed while it was converted")
        else:
            part = dst.with_name(dst.name + f".partial{os.getpid()}")
            try:
                shutil.copyfile(out, part)
                os.replace(part, dst)
            finally:
                part.unlink(missing_ok=True)
            record = {k: v for k, v in meta.items() if k != "layout"}
            _write_meta(js, {**record, "layout": layout})   # readers follow the json: from here on the delta
            flat.unlink()
            rec["status"] = "converted"
    except layers.DeltaError as e:
        rec.update(status="flat", reason=str(e)[:1000])
    except Exception as e:  # noqa: BLE001  (one bad image never stops a migration)
        rec.update(status="error", reason=repr(e)[:1000])
    finally:
        layers.remove_tree(work)
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def summarize(records: list[dict]) -> dict:
    per: dict[str, dict] = {}
    for r in records:
        s = per.setdefault(str(r.get("base")), {"images": 0, "delta": 0, "flat": 0, "flat_bytes": 0,
                                                "delta_bytes": 0, "converted_flat_bytes": 0, "ratios": []})
        s["images"] += 1
        s["flat_bytes"] += r.get("flat_bytes") or 0
        if r.get("status") in ("converted", "would-convert"):
            s["delta"] += 1
            s["delta_bytes"] += r["delta_bytes"]
            s["converted_flat_bytes"] += r["flat_bytes"]
            s["ratios"].append(r["delta_bytes"] / max(1, r["flat_bytes"]))
        else:
            s["flat"] += 1
    for s in per.values():
        rs = s.pop("ratios")
        s["median_delta_over_flat"] = round(statistics.median(rs), 4) if rs else None
        s["saved_bytes"] = s["converted_flat_bytes"] - s["delta_bytes"]
    total = {k: sum(s[k] for s in per.values()) for k in ("images", "delta", "flat", "flat_bytes", "delta_bytes",
                                                         "saved_bytes")}
    statuses: dict[str, int] = {}
    for r in records:
        statuses[r.get("status", "?")] = statuses.get(r.get("status", "?"), 0) + 1
    return {"summary": True, "total": total, "statuses": statuses, "per_base": per,
            "bases_referenced": sorted({r["base"] for r in records if r.get("status") in ("converted",
                                                                                          "would-convert")})}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shared", required=True, type=Path, help="harbor_ns shared root (images/, bases/)")
    ap.add_argument("--apply", action="store_true", help="convert in place (default: dry run)")
    ap.add_argument("--keys", nargs="*", help="only these image keys")
    ap.add_argument("--keys-file", type=Path, help="only the image keys listed in this file")
    ap.add_argument("--base", action="append", help="only images whose json 'base' is this ref (repeatable)")
    ap.add_argument("--limit", type=int, help="at most this many images")
    ap.add_argument("--jobs", type=int, default=2, help="images converted at once")
    ap.add_argument("--processors", type=int, help="mksquashfs processors per image (default: cpus / jobs)")
    ap.add_argument("--retry-flat", action="store_true", help="also images the builder persisted flat on purpose")
    ap.add_argument("--scratch", type=Path, default=Path(os.environ.get("_CONDOR_SCRATCH_DIR")
                                                         or f"/tmp/{os.environ.get('USER', 'user')}") / "migrate_delta")
    ap.add_argument("--manifest", type=Path, help="jsonl output (default: ./migrate_delta.<time>.jsonl)")
    a = ap.parse_args(argv)
    keys = None
    if a.keys or a.keys_file:
        keys = set(a.keys or [])
        if a.keys_file:
            keys |= {ln.strip() for ln in a.keys_file.read_text().splitlines() if ln.strip()}
    manifest = a.manifest or Path(f"migrate_delta.{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    todo, skipped = candidates(a.shared, keys, set(a.base) if a.base else None, a.retry_flat)
    if a.limit is not None:
        todo = todo[:a.limit]
    processors = a.processors or max(1, (os.cpu_count() or 1) // max(1, a.jobs))
    a.scratch.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    records: list[dict] = []
    with open(manifest, "w") as mf:
        def emit(rec: dict) -> None:
            with lock:
                records.append(rec)
                mf.write(json.dumps(rec) + "\n")
                mf.flush()
        mf.write(json.dumps({"run": True, "shared": str(a.shared), "apply": a.apply, "host": socket.gethostname(),
                             "time": time.time(), "candidates": len(todo), "skipped": len(skipped)}) + "\n")
        for rec in skipped:
            emit(rec)
        by_base: dict[str, list] = {}
        for key, ref, meta in todo:
            by_base.setdefault(ref, []).append((key, meta))
        for ref, items in by_base.items():
            try:
                base = prepare_base(a.shared, ref, a.scratch, sidecar=a.apply)
            except Exception as e:  # noqa: BLE001
                for key, _ in items:
                    emit({"key": key, "base": ref, "status": "error", "reason": f"base: {e!r}"[:1000]})
                continue
            print(f"{time.strftime('%H:%M:%S')} base {ref}: {len(items)} images", flush=True)
            done = [0]

            def one(item, base=base, n=len(items), done=done):
                rec = convert(a.shared, item[0], item[1], base, a.scratch, a.apply, processors)
                emit(rec)
                with lock:
                    done[0] += 1
                    if done[0] % 25 == 0 or done[0] == n:
                        print(f"{time.strftime('%H:%M:%S')}   {done[0]}/{n}", flush=True)
            with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
                list(ex.map(one, items))
            layers.remove_tree(a.scratch / "bases" / _safe_name(ref))
        summary = summarize(records)
        mf.write(json.dumps(summary) + "\n")
    print(json.dumps({k: summary[k] for k in ("total", "statuses", "bases_referenced")}, indent=1))
    print(f"manifest: {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
