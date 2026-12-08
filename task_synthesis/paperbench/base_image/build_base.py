"""Build task_synthesis/paperbench/base_image/Dockerfile with harbor_ns and publish it as local/paperbench-base:N.

  python -m task_synthesis.paperbench.base_image.build_base submit   # CPU job (needs the proxy: apt, pip)
  python -m task_synthesis.paperbench.base_image.build_base run      # inside the job

Same flow as task_synthesis.base_image.build_base (harbor_ns build -> squashfs in <shared>/bases + manifest).
Bump VERSION whenever the Dockerfile or limits.sh changes.
"""
import argparse
import asyncio
from pathlib import Path

from task_synthesis.base_image import build_base as tb

VERSION = 3
HERE = Path(__file__).resolve().parent
TOOLS = ['python3', 'python', 'pip3', 'git', 'gcc', 'make', 'jq', 'curl', 'time', 'pdftotext', 'rg']


def configure():
    tb.VERSION, tb.REF, tb.HERE, tb.TOOLS = VERSION, f'local/paperbench-base:{VERSION}', HERE, TOOLS
    tb.JOBS = tb.ROOT / 'paperbench' / 'base_image'


def submit(a):
    """tb.submit with this module as the job's entry point."""
    import os
    import subprocess
    from synth.common import PROXY_ENV, PYTHON
    from task_synthesis.common import frozen_checkout
    tb.JOBS.mkdir(parents=True, exist_ok=True)
    repo = frozen_checkout()
    env = {'USER': os.environ.get('USER', 'user'), 'HOME': os.environ.get('HOME', '/home/user'),
           'PYTHONNOUSERSITE': '1', 'PATH': '/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin', 'PYTHONPATH': str(repo),
           **PROXY_ENV}
    environment = ' '.join(f"{k}='{v}'" for k, v in env.items())
    sub = tb.JOBS / f'build-v{VERSION}.sub'
    sub.write_text(f'''universe = vanilla
executable = /bin/bash
arguments = "-c 'export HARBOR_NS_LOCAL=$_CONDOR_SCRATCH_DIR/harbor_ns TMPDIR=$_CONDOR_SCRATCH_DIR; exec {PYTHON} -u -m task_synthesis.paperbench.base_image.build_base run'"
initialdir = {repo}
output = {tb.JOBS}/build-v{VERSION}.$(Cluster).out
error = {tb.JOBS}/build-v{VERSION}.$(Cluster).err
log = {tb.JOBS}/build.condor.log
request_cpus = 8
request_memory = 32768
request_disk = 100G
+JobBatchName = "paperbench-base-v{VERSION}"
+MaxRuntime = 14400
+BypassLXCfs = "true"
getenv = false
environment = "{environment}"
requirements = (TARGET.UtsnameNodename != "gpu132") && (TARGET.UtsnameNodename != "gpu110")
queue
''')
    r = subprocess.run(['condor_submit_bid', str(a.bid), str(sub)], capture_output=True, text=True, check=True)
    print(r.stdout.strip())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='op', required=True)
    sub.add_parser('run')
    s = sub.add_parser('submit')
    s.add_argument('--bid', type=int, default=35)
    a = ap.parse_args()
    configure()
    if a.op == 'run':
        asyncio.run(tb.build())
    else:
        submit(a)


if __name__ == '__main__':
    main()
