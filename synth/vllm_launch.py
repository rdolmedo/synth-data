"""Build one teacher replica's vLLM command line and environment from its spec.

Compile/JIT caches live on node-local scratch: shared /data caches cost
thousands of inodes per job and FlashInfer/Triton locks need real flock.
"""
import json
import os
from pathlib import Path


def cuda_home_from_wheel(venvs, target):
    """Synthetic CUDA_HOME over nvidia/cu13 wheels (+ libcuda stubs); earlier venvs win."""
    roots = [r for v in venvs for r in Path(v).glob('lib/python3*/site-packages/nvidia/cu13')]
    if not roots:
        raise FileNotFoundError(f'No nvidia/cu13 wheel in {venvs}')
    target = Path(target)
    (target / 'lib64' / 'stubs').mkdir(parents=True, exist_ok=True)
    def link(src, dst):
        dst = Path(dst)
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src)
    for name in ('bin', 'include', 'nvvm', 'cccl', 'share'):
        source = next((r / name for r in roots if (r / name).exists()), None)
        if source:
            link(source, target / name)
    libraries = {}
    for root in roots:
        for lib in (root / 'lib').glob('*'):
            libraries.setdefault(lib.name, lib)
    for lib in libraries.values():
        link(lib, target / 'lib64' / lib.name)
        if '.so.' in lib.name:
            link(lib, target / 'lib64' / (lib.name.split('.so.')[0] + '.so'))
    for dst in (target / 'lib64' / 'stubs' / 'libcuda.so', target / 'lib64' / 'libcuda.so'):
        link('/usr/lib/x86_64-linux-gnu/libcuda.so.1', dst)
    if not (target / 'lib').exists():
        (target / 'lib').symlink_to('lib64')
    return target, roots


def fmt(template, values):
    return template.format(**values)


def speculative_configs(argv):
    """Every --speculative-config of argv as a dict: a JSON value (separate or after '='), and the fields of dotted
    options (--speculative-config.method=...) as one more dict. A value that is not JSON raises ValueError."""
    full, dotted = [], {}
    for i, arg in enumerate(argv):
        flag, equals, value = arg.partition('=')
        option, dot, field = flag.partition('.')
        if option.replace('_', '-') != '--speculative-config':
            continue
        raw = value if equals else (argv[i + 1] if i + 1 < len(argv) else '')
        if dot:
            try:
                dotted[field] = json.loads(raw)
            except json.JSONDecodeError:
                dotted[field] = raw
        else:
            full.append(json.loads(raw) or {})
    return full + ([dotted] if dotted else [])


# Tunables that select or shape a draft model in the Mochi specs (sft-mochi-eval's eagle3_draft / mtp_draft, mochi_mtp's
# drafter, mtp_fp8's drafting precision)
DRAFT_TUNABLES = ('eagle3_draft', 'mtp_draft', 'mochi_mtp', 'mtp_fp8')


def switched_on(value, name='mtp_fp8'):
    """A boolean tunable: true/false, 1/0 (or unset); anything else is refused rather than read as off."""
    text = '' if value is None else str(value).strip().lower()
    if text in ('', '0', 'false'):
        return False
    if text in ('1', 'true'):
        return True
    raise ValueError(f'{name} must be true or false (1 or 0), not {value!r}')


def speculative_option(arg):
    """The option name if `arg` is any way vLLM's parser takes speculative settings: --speculative-config / -sc
    (with '=' or underscores), their dotted fields, the --spec-* shorthands, argparse abbreviations (-s for -sc,
    --specu...) and --config files; else None."""
    if not arg.startswith('-'):
        return None
    name = arg.partition('=')[0].replace('_', '-')
    if (name in ('--speculative-config', '-sc') or name.startswith('--spe') or name == '--config'
            or (name.startswith('-s') and not name.startswith('--')) or (len(name) >= 5 and '--config'.startswith(name))):
        return name
    return None


def mtp_fp8_drafting(argv):
    """FP8 drafting for the fused MTP head (mochi_vllm.mtp.fp8_drafting): "quantization": "fp8" on its
    --speculative-config. That must be argv's only speculative setting, in the spec's own two-argument form: vLLM keeps
    the last of several, so another one (in extra_args, in any form) could leave the served head in BF16."""
    argv = list(argv)
    at = [i for i, arg in enumerate(argv) if speculative_option(arg)]
    if len(at) != 1 or argv[at[0]] != '--speculative-config' or at[0] + 1 >= len(argv):
        raise ValueError('mtp_fp8 needs the MTP head\'s --speculative-config as the only speculative setting, found '
                         + (', '.join(repr(argv[i]) for i in at) or 'none'))
    spec = json.loads(argv[at[0] + 1])
    if not isinstance(spec, dict) or spec.get('method') != 'mtp':
        raise ValueError(f'mtp_fp8 applies to the MTP head only, not {argv[at[0] + 1]!r}')
    argv[at[0] + 1] = json.dumps({**spec, 'quantization': 'fp8'}, separators=(',', ':'))
    return argv


def check_speculative_methods(argv, allowed, slug=None):
    """Refuse every way vLLM's parser can be handed a speculative proposer other than `allowed` without a draft model:
    each --speculative-config / -sc value must be a full JSON config with an allowed method and no model; the dotted
    overrides (--speculative-config.method=..., -sc.model=...), the --spec-method / --spec-model / --spec-tokens
    shorthands, argparse abbreviations of any of these (the fork's parser allows them: -s for -sc, --specu...) and a
    --config file are refused outright."""
    for i, arg in enumerate(argv):
        name = speculative_option(arg)
        if name is None:
            continue
        flag, equals, value = arg.partition('=')
        if name in ('--speculative-config', '-sc'):
            raw = value if equals else (argv[i + 1] if i + 1 < len(argv) else '')
            try:
                spec = json.loads(raw)
            except json.JSONDecodeError:
                spec = None
            if not isinstance(spec, dict) or spec.get('method') not in allowed or spec.get('model'):
                raise ValueError(f'{slug} allows only speculative methods {allowed} without a draft model, not {raw!r}')
        else:   # -s abbreviates -sc; dotted forms, shorthands and --config files are refused
            raise ValueError(f'{slug} allows only speculative methods {allowed} as a full --speculative-config; '
                             f'{flag} is refused')


def replica_command(teacher, protocol, *, port, model_dir, tunables, rank_ports=None):
    serving = teacher['serving']
    runtime = teacher['runtime']
    values = {'venv': runtime['venv'], 'model_dir': model_dir, 'served_name': teacher['served_name'],
              'container_image': (runtime.get('container') or {}).get('image'),
              'port': port, 'seed': serving.get('seed', 0), 'max_model_len': protocol['context_tokens'],
              'max_output_tokens': protocol['max_output_tokens'], 'checkpoint': teacher['checkpoint'],
              # the teacher's tunables are defaults under any control file (older ones lack newer keys)
              **(rank_ports or {}), **serving.get('tunables', {}), **tunables}
    argv = [fmt(x, values) for x in serving['entrypoint']] + [fmt(x, values) for x in serving['args']]
    for key, extra in serving.get('optional_args', {}).items():
        if tunables.get(key):
            argv += [fmt(x, values) for x in extra]
    # Per-arm vLLM flags, appended verbatim (as `extra_env` is for the environment): tuning candidates.
    argv += [str(x) for x in tunables.get('extra_args') or []]
    if serving.get('speculative_methods') is not None:   # a spec that pins its proposers (marin-mochi-sft-eval: lookup)
        drafts = [k for k in DRAFT_TUNABLES if (switched_on(tunables.get(k), k) if k == 'mtp_fp8' else tunables.get(k))]
        if drafts:   # e.g. recipes/eval_nvfp4_4gpu_mtp.json: refused loudly, not silently served without a proposer
            raise ValueError(f"{teacher.get('slug')} allows only speculative methods "
                             f"{list(serving['speculative_methods'])}; draft tunables {drafts} are refused")
        check_speculative_methods(argv, list(serving['speculative_methods']), teacher.get('slug'))
    if teacher.get('slug') == 'sft-mochi-eval':
        from mochi_serve.draft.kv_args import draft_server_args

        proposers = [k for k in ('gpu_prompt_lookup', 'eagle3_draft', 'mtp_draft') if tunables.get(k)]
        if len(proposers) > 1:
            raise ValueError(f'Select a single speculative proposer, not {" and ".join(proposers)}')
        if tunables.get('mtp_draft') and str(tunables.get('mochi_mtp')) != '1':
            raise ValueError('mtp_draft needs mochi_mtp = 1 (MOCHI_MTP registers the drafter; recipes/mtp_k3.json)')
        if str(tunables.get('mochi_mtp')) == '1' and not tunables.get('mtp_draft'):
            raise ValueError('mochi_mtp = 1 needs mtp_draft (an exported head); without it nothing drafts')
        if switched_on(tunables.get('mtp_fp8')):
            if not tunables.get('mtp_draft'):
                raise ValueError('mtp_fp8 sets the MTP head drafting precision; it needs mtp_draft')
            argv = mtp_fp8_drafting(argv)

        return draft_server_args(argv, teacher['checkpoint'])
    return argv


def replica_env(teacher, *, gpus, scratch, tunables, base_env=None):
    runtime = teacher['runtime']
    venv = tunables.get('venv') or runtime['venv']   # a tunable venv (an engine-version A/B arm) as in replica_command
    env = dict(base_env if base_env is not None else os.environ)
    env.pop('PYTHONPATH', None)  # the supervisor's repo path must not shadow engine modules
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    visible = list(gpus)
    if runtime.get('cuda_visible_devices') == 'index':   # engines that need integer device ids (vLLM 0.20.1)
        from .gpu import indices
        visible = indices(visible)
        env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'          # CUDA's order = nvidia-smi's
    env.update(PYTHONNOUSERSITE='1', CUDA_VISIBLE_DEVICES=','.join(visible),
               OMP_NUM_THREADS=str(tunables.get('omp_threads', runtime.get('omp_threads', 8))))
    path = [f'{venv}/bin', env.get('PATH', '/usr/bin:/bin')]
    if runtime.get('cuda_home') == 'cu13-wheel':
        cuda_home, roots = cuda_home_from_wheel([venv, *runtime.get('cu13_fallback_venvs', [])], scratch / 'cuda_home')
        env['CUDA_HOME'] = str(cuda_home)
        path.insert(0, str(cuda_home / 'bin'))
        if runtime.get('cu13_ld_library_path'):
            env['LD_LIBRARY_PATH'] = ':'.join(filter(None, [*runtime.get('extra_ld_library_paths', []),
                *(str(r / 'lib') for r in roots), str(cuda_home / 'lib64'), env.get('LD_LIBRARY_PATH')]))
    elif runtime.get('cuda_home'):
        env['CUDA_HOME'] = runtime['cuda_home']
    env['PATH'] = ':'.join(path)
    if runtime.get('nvcc_append_flags'):
        env['NVCC_APPEND_FLAGS'] = ' '.join(filter(None, [env.get('NVCC_APPEND_FLAGS'), runtime['nvcc_append_flags']]))
    for name in runtime.get('cache_env', []):
        env[name] = str(scratch / 'cache' / name.lower())
    for name, value in runtime.get('env', {}).items():
        env[name] = str(value)
    for name, value in teacher['serving'].get('env', {}).items():
        env[name] = str(value).format(**tunables)
    for name, value in (tunables.get('extra_env') or {}).items():  # per-arm env (plugins, feature switches)
        env[name] = str(value)
    no_proxy = 'localhost,127.0.0.1,::1,localnet,.internal.cluster.internal'
    env['no_proxy'] = env['NO_PROXY'] = ','.join(filter(None, [no_proxy, env.get('no_proxy')]))
    return env


def describe(argv, env, keys=('CUDA_VISIBLE_DEVICES', 'CUDA_HOME', 'OMP_NUM_THREADS', 'LD_LIBRARY_PATH')):
    return {'argv': argv, 'env': {k: env.get(k) for k in keys}, 'argv_json': json.dumps(argv)}
