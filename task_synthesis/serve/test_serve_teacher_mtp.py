"""sft-mochi-eval with the fused MTP head (#646 serve-mtp): mochi_serve/recipes/mtp_k3.json + mtp_draft turn it on, off
by default, and a single speculative proposer at a time."""
import json
from pathlib import Path

import pytest

from synth.vllm_launch import replica_command, replica_env, speculative_configs
from task_synthesis.serve import serve_teacher as st

REPO = Path(__file__).resolve().parents[2]
SLUG = 'sft-mochi-eval'


def launch(tunables, tmp_path):
    t = st.load_teacher(SLUG)
    n = iter(range(20000, 30000, 10))
    plan = st.engine_plan(SLUG, t, [str(i) for i in range(4)], pipeline='aa-serving',
                          tunables_json=json.dumps(tunables), ports=lambda k: next(n))
    tun = {**plan['tunables'], **(plan['per_replica'][0] if plan['per_replica'] else {})}
    argv = replica_command(t, plan['protocol'], port=plan['bases'][0], model_dir='/m', tunables=tun,
                           rank_ports=plan['extras'][0])
    env = replica_env(t, gpus=['0', '1', '2', '3'], scratch=tmp_path, tunables=tun, base_env={})
    return argv, env


def specs(argv):
    return [json.loads(argv[i + 1]) for i, a in enumerate(argv) if a == '--speculative-config']


def recipe(*names):
    out = {}
    for name in names:
        out.update(json.loads((REPO / 'mochi_serve' / 'recipes' / f'{name}.json').read_text()))
    return out


def test_mtp_is_off_by_default(tmp_path):
    argv, env = launch(recipe('eval_nvfp4_4gpu', 'lookup_k3'), tmp_path)
    assert [s['method'] for s in specs(argv)] == ['ngram_gpu']
    assert env['MOCHI_MTP'] == '0'


def test_mtp_recipe_serves_the_head_instead_of_lookup(tmp_path):
    head = '/fast/heads/2b-s953'
    argv, env = launch({**recipe('eval_nvfp4_4gpu', 'mtp_k3'), 'mtp_draft': head}, tmp_path)
    assert specs(argv) == [{'method': 'mtp', 'model': head, 'num_speculative_tokens': 3, 'draft_sample_method': 'greedy',
                            'rejection_sample_method': 'standard',
                            'disable_eagle_block_drop': True}]
    assert env['MOCHI_MTP'] == '1'
    assert env['MOCHI_NATIVE_NV4'] == '1' and '--kv-offloading-size' in argv   # the NVFP4 recipe is untouched


@pytest.mark.parametrize('extra', [{'gpu_prompt_lookup': True}, {'mochi_mtp': 0}])
def test_mtp_draft_needs_the_switch_and_no_other_proposer(extra, tmp_path):
    with pytest.raises(ValueError):
        launch({**recipe('eval_nvfp4_4gpu', 'mtp_k3'), 'mtp_draft': '/h', **extra}, tmp_path)


def test_mtp_switch_without_a_head_is_refused(tmp_path):
    # mtp_k3 turns lookup off: without a head nothing would draft
    with pytest.raises(ValueError, match='needs mtp_draft'):
        launch(recipe('eval_nvfp4_4gpu', 'mtp_k3'), tmp_path)


def test_mtp_variant_is_the_nvfp4_recipe_plus_mtp_k3_and_a_head(tmp_path):
    variant = recipe('eval_nvfp4_4gpu_mtp')
    head = variant.pop('mtp_draft')
    assert variant.pop('mtp_fp8') is True
    assert variant == recipe('eval_nvfp4_4gpu', 'mtp_k3')
    assert head.startswith('/fast/') and Path(head).name == '2b-s953-head0'
    argv, env = launch(recipe('eval_nvfp4_4gpu_mtp'), tmp_path)
    assert [(s['method'], s['model'], s['num_speculative_tokens'], s.get('quantization'))
            for s in specs(argv)] == [('mtp', head, 3, 'fp8')]
    base_argv, base_env = launch(recipe('eval_nvfp4_4gpu', 'lookup_k3'), tmp_path)
    i, j = argv.index('--speculative-config'), base_argv.index('--speculative-config')
    assert argv[:i] + argv[i + 2:] == base_argv[:j] + base_argv[j + 2:]   # only the proposer differs from lookup
    assert {k: v for k, v in env.items() if k != 'MOCHI_MTP'} == {k: v for k, v in base_env.items() if k != 'MOCHI_MTP'}


def test_mtp_drafts_in_bf16_unless_mtp_fp8(tmp_path):
    head = '/fast/heads/2b-s953'
    base = {**recipe('eval_nvfp4_4gpu', 'mtp_k3'), 'mtp_draft': head}
    for off in ({}, {'mtp_fp8': False}, {'mtp_fp8': 0}, {'mtp_fp8': 'false'}):
        argv, _ = launch({**base, **off}, tmp_path)
        assert 'quantization' not in specs(argv)[0]
    bf16_argv, bf16_env = launch(base, tmp_path)
    for on in (True, 1, '1', 'true', 'True'):
        argv, env = launch({**base, 'mtp_fp8': on}, tmp_path)
        (spec,) = specs(argv)
        assert speculative_configs(argv) == [spec]
        assert spec == {**specs(bf16_argv)[0], 'quantization': 'fp8'}   # only the drafting precision changes
        i = argv.index('--speculative-config')
        assert argv[:i] + argv[i + 2:] == bf16_argv[:i] + bf16_argv[i + 2:] and env == bf16_env


def test_mtp_fp8_without_the_head_is_refused(tmp_path):
    with pytest.raises(ValueError, match='mtp_fp8'):   # lookup has no MTP head to draft in FP8
        launch({**recipe('eval_nvfp4_4gpu', 'lookup_k3'), 'mtp_fp8': True}, tmp_path)


MTP_OVERRIDE = json.dumps({'method': 'mtp', 'model': '/fast/heads/other', 'num_speculative_tokens': 3})


@pytest.mark.parametrize('extra', [['--speculative-config=' + MTP_OVERRIDE], ['--speculative_config', MTP_OVERRIDE],
                                   ['-sc', MTP_OVERRIDE], ['--speculative-config', MTP_OVERRIDE],
                                   ['--speculative-config.num_speculative_tokens=2'], ['-s.model=/h'],
                                   ['--config', '/tmp/c.yaml']])
def test_mtp_fp8_refuses_a_second_speculative_setting(extra, tmp_path):
    # vLLM keeps the last speculative config: an override in extra_args, in any form, would draft in BF16 unnoticed
    tun = {**recipe('eval_nvfp4_4gpu_mtp'), 'extra_args': extra}
    with pytest.raises(ValueError, match='only speculative setting'):
        launch(tun, tmp_path)
    argv, _ = launch({**tun, 'mtp_fp8': False}, tmp_path)   # without FP8 the override goes through as before
    assert all(a in argv for a in extra)


@pytest.mark.parametrize('value', ['yes', 'on', 2, 'fp8'])
def test_mtp_fp8_takes_only_booleans(value, tmp_path):
    with pytest.raises(ValueError, match='mtp_fp8 must be true or false'):
        launch({**recipe('eval_nvfp4_4gpu_mtp'), 'mtp_fp8': value}, tmp_path)
