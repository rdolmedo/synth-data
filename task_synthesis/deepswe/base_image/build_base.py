"""Build task_synthesis/deepswe/base_image/Dockerfile with harbor_ns and publish it as local/deepswe-base:N (#708).

  python -m task_synthesis.deepswe.base_image.build_base submit   # CPU job (needs the proxy: apt, go.dev, nodejs.org, rustup)
  python -m task_synthesis.deepswe.base_image.build_base run      # inside the job

Repo environments then start `FROM local/deepswe-base:N`. Same flow as task_synthesis.base_image.build_base; the manifest
next to the squashfs records the toolchain versions. Bump VERSION whenever the Dockerfile changes.
"""
import argparse
import asyncio
from pathlib import Path

from task_synthesis.base_image import build_base as tb
from task_synthesis.common import ROOT

VERSION = 1
REF = f'local/deepswe-base:{VERSION}'
HERE = Path(__file__).resolve().parent
JOBS = ROOT / 'deepswe' / 'base_image'
TOOLS = ['python3', 'pip3', 'uv', 'go', 'gofmt', 'node', 'npm', 'npx', 'corepack', 'bun', 'deno', 'cargo', 'rustc',
         'git', 'gcc', 'make', 'cmake', 'jq', 'rg', 'curl', 'time']


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='op', required=True)
    sub.add_parser('run')
    s = sub.add_parser('submit')
    s.add_argument('--bid', type=int, default=35)
    a = ap.parse_args()
    if a.op == 'run':
        asyncio.run(tb.build(HERE, REF, TOOLS))
    else:
        tb.submit(a, module='task_synthesis.deepswe.base_image.build_base', name=f'deepswe-base-v{VERSION}', jobs=JOBS)


if __name__ == '__main__':
    main()
