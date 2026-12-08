"""The TB bundle for DeepSeek's TB traces: the Harbor task dirs of every TB task in m5l2-full (tasks/tb.txt), copied
from the M1 task streams they were generated from (m1-hero, m1-pilot), with task.toml's [agent] timeout_sec -> 21600
(as the TB finishing bundle, /data/aai/m5/ladder/tb/build_finish_inputs.py; pi_eval's caps then govern: 2 h
environment clock, 12 h wall backstop).
Writes tasks/tb_bundle.tar (tasks/<task>/...) and tasks/tb_bundle.json (task -> stream chunk).

  python -m m5.ds.tb_bundle [--tasks tasks/pilot/tb.txt --out tasks/pilot/tb_bundle.tar]
"""
import argparse
import io
import json
from pathlib import Path
import re
import tarfile

from m5.ds.common import TASKS

STREAM = {'m1-hero': Path('/data/aai/tbench/tasksynth/streams/m1-hero/chunks'),
          'm1-pilot': Path('/data/aai/tbench/tasksynth/streams/m1-pilot/chunks')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', default=str(TASKS / 'tb.txt'))
    ap.add_argument('--out', default=str(TASKS / 'tb_bundle.tar'))
    a = ap.parse_args()
    want = set(Path(a.tasks).read_text().split())
    got, where = set(), {}
    dest = Path(a.out)
    tmp = dest.with_suffix('.tmp')
    with tarfile.open(tmp, 'w') as out:
        for c, stream in STREAM.items():
            for meta in sorted(stream.glob('*.json')):
                if meta.name.endswith('.meta.json') or not want - got:
                    continue
                listed = json.loads(meta.read_text()).get('tasks')
                listed = set(listed) if isinstance(listed, (list, dict)) else set()
                if not (want - got) & listed:
                    continue
                here = set()
                with tarfile.open(meta.with_suffix('.tar')) as src:
                    for m in src:
                        parts = Path(m.name).parts
                        if len(parts) < 2 or parts[0] != 'tasks' or parts[1] not in want or parts[1] in got:
                            continue
                        data = src.extractfile(m).read() if m.isfile() else None
                        if data is not None and len(parts) == 3 and parts[2] == 'task.toml':
                            t = data.decode()
                            t2 = re.sub(r'(\[agent\]\s*\ntimeout_sec\s*=\s*)[0-9.]+', r'\g<1>21600.0', t, count=1)
                            assert t2 != t, m.name
                            data = t2.encode()
                        info = tarfile.TarInfo('/'.join(parts))
                        info.mode, info.mtime, info.type = m.mode, m.mtime, m.type
                        if data is not None:
                            info.size = len(data)
                            out.addfile(info, io.BytesIO(data))
                        else:
                            info.linkname = m.linkname
                            out.addfile(info)
                        here.add(parts[1])
                for t in here:
                    where[t] = f'{c}:{meta.name}'
                got |= here
                print(c, meta.name, len(here), 'tasks;', len(got), '/', len(want), flush=True)
    missing = want - got
    assert not missing, (len(missing), sorted(missing)[:5])
    tmp.replace(dest)
    dest.with_suffix('.json').write_text(json.dumps(where, indent=0, sort_keys=True))
    print('DONE', dest, len(got), 'tasks', flush=True)


if __name__ == '__main__':
    main()
