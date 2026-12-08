"""serve_teacher's dp_external_lb plan: one engine by default, `dp_group_gpus` engines with disjoint ports otherwise."""
import itertools
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from synth.config import load_teacher
from synth.vllm_launch import replica_command, replica_env
from task_synthesis.serve.serve_teacher import PROFILES, dp_external_plan


def ports_from(*bases):
    it = iter(bases)
    return lambda n: next(it)


class Plan(unittest.TestCase):
    def test_one_engine_without_group_size(self):
        plan = dp_external_plan(['a', 'b', 'c', 'd'], {}, ports_from(20000, 21000, 22000))
        self.assertEqual(plan, [(['a', 'b', 'c', 'd'], 20000, {'dp_size': 4, 'rpc_port': 21000, 'supervisor_port': 22000})])

    def test_two_dp2_engines(self):
        plan = dp_external_plan(['a', 'b', 'c', 'd'], {'dp_group_gpus': 2},
                                ports_from(20000, 21000, 22000, 23000, 24000, 25000))
        self.assertEqual(plan, [(['a', 'b'], 20000, {'dp_size': 2, 'rpc_port': 21000, 'supervisor_port': 22000}),
                                (['c', 'd'], 23000, {'dp_size': 2, 'rpc_port': 24000, 'supervisor_port': 25000})])

    def test_overlapping_ports_are_redrawn(self):
        # engine 2's API block would overlap engine 1's rank ports (20000-20001): redrawn
        plan = dp_external_plan(['a', 'b', 'c', 'd'], {'dp_group_gpus': 2},
                                ports_from(20000, 21000, 22000, 20001, 23000, 24000, 25000))
        self.assertEqual(plan[1], (['c', 'd'], 23000, {'dp_size': 2, 'rpc_port': 24000, 'supervisor_port': 25000}))

    def test_group_size_must_divide(self):
        with self.assertRaises(ValueError):
            dp_external_plan(['a', 'b', 'c', 'd'], {'dp_group_gpus': 3}, itertools.count(20000).__next__)


class GlmEvalTeacher(unittest.TestCase):
    def test_argv_is_the_study_recipe_per_engine(self):
        teacher = load_teacher('glm53-flash-eval')
        self.assertEqual(teacher['serving']['dp_group_gpus'], 2)
        self.assertNotIn('env', teacher['request'])   # module absent from the frozen eval code
        profile = PROFILES['glm53-flash-eval']
        tunables = {**teacher['serving']['tunables'], **profile['tunables']}
        extra = {'dp_size': 2, 'rpc_port': 21000, 'supervisor_port': 22000}
        argv = replica_command(teacher, profile['protocol'], port=20000, model_dir='/tmp/m', tunables=tunables,
                               rank_ports=extra)
        text = ' '.join(argv)
        for want in ('--data-parallel-size 2', '--data-parallel-size-local 2', '--data-parallel-rpc-port 21000',
                     '--data-parallel-supervisor-port 22000', '--max-model-len 131072', '--max-num-seqs 256',
                     '--max-num-batched-tokens 8192', '--gpu-memory-utilization 0.95',
                     '--mamba-ssm-cache-dtype bfloat16', '--kv-offloading-size 64', '--enable-prompt-tokens-details',
                     '"num_speculative_tokens":3', '"max_new_tokens": 131072',
                     '--limit-mm-per-prompt {"image":256,"video":0}'):
            self.assertIn(want, text)


class MochiEvalTeacher(unittest.TestCase):
    def test_packaged_lookup_preserves_each_uniform_target(self):
        teacher = load_teacher('sft-mochi-eval')
        root = Path(__file__).resolve().parents[2]
        lookup = json.loads((root / 'mochi_serve/recipes/lookup_k3.json').read_text())
        for precision, ranks in [('mxfp8', 8), ('nvfp4_per_token', 4)]:
            with self.subTest(precision=precision):
                target = {**teacher['serving']['tunables'], 'moe_quant': precision,
                          'extra_args': ['--no-enable-flashinfer-autotune']}
                def render(tunables):
                    return replica_command(teacher, PROFILES['sft-mochi-eval']['protocol'],
                                           port=20000, model_dir='/model', tunables=tunables,
                                           rank_ports={'dp_size': ranks})
                plain = render(target)
                argv = render({**target, **lookup})
                i = argv.index('--speculative-config')
                self.assertEqual(json.loads(argv[i + 1]), dict(method='ngram_gpu', num_speculative_tokens=3,
                                 prompt_lookup_min=2, prompt_lookup_max=4, rejection_sample_method='standard'))
                self.assertEqual(argv[0], lookup['venv'] + '/bin/vllm')
                self.assertEqual(argv[1:i] + argv[i+2:], plain[1:])
                self.assertEqual(json.loads(argv[argv.index('--quantization-config')+1]), {'moe': precision})
                with self.assertRaisesRegex(ValueError, 'single speculative proposer'):
                    render({**target, **lookup, 'eagle3_draft': '/draft'})

    def test_native_nvfp4_default_differs_from_the_modular_control_only_in_the_expert_backend(self):
        teacher = load_teacher('sft-mochi-eval')
        recipes = Path(__file__).resolve().parents[2] / 'mochi_serve/recipes'
        modular, native, lookup = (json.loads((recipes / name).read_text()) for name in (
            'eval_nvfp4_modular_4gpu.json', 'eval_nvfp4_4gpu.json', 'lookup_k3.json'))
        switches = {k: native['extra_env'][k] for k in ('MOCHI_NATIVE_NV4', 'MOCHI_NATIVE_NV4_PACKAGE')}
        self.assertEqual(switches['MOCHI_NATIVE_NV4'], '1')
        self.assertRegex(switches['MOCHI_NATIVE_NV4_PACKAGE'], r'^/fast/.+/native815/[0-9a-f]{12}$')
        self.assertEqual({**native, 'extra_env': {k: v for k, v in native['extra_env'].items() if k not in switches}},
                         modular)
        argv, env = {}, {}
        with TemporaryDirectory() as tmp:
            for name, recipe in (('modular', modular), ('native', native)):
                tunables = {**teacher['serving']['tunables'], **recipe, **lookup}
                argv[name] = replica_command(teacher, PROFILES['sft-mochi-eval']['protocol'], port=20000,
                                             model_dir='/model', tunables=tunables, rank_ports={'dp_size': 4})
                env[name] = replica_env(teacher, gpus=['GPU-a', 'GPU-b', 'GPU-c', 'GPU-d'], scratch=tmp,
                                        tunables=tunables, base_env={})
        self.assertEqual(argv['native'], argv['modular'])
        self.assertEqual(json.loads(argv['native'][argv['native'].index('--quantization-config') + 1]),
                         {'moe': 'nvfp4_per_token'})
        self.assertEqual(env['native'], {**env['modular'], **switches})

    def test_draft_cache_precision_preserves_target_skip_layers(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            draft = root / 'trained-eagle3'
            draft.mkdir()
            (root / 'config.json').write_text('{"num_hidden_layers":48}')
            (draft / 'config.json').write_text('{"transformer_layer_config":{"num_hidden_layers":1}}')
            teacher = load_teacher('sft-mochi-eval', overrides={'checkpoint': str(root)})
            tunables = {**teacher['serving']['tunables'], 'eagle3_draft': str(draft), 'kv_dtype': 'fp8',
                        'swa_only': True, 'extra_args': ['--kv-cache-dtype-skip-layers', '27', 'sliding_window']}
            argv = replica_command(teacher, PROFILES['sft-mochi-eval']['protocol'], port=20000, model_dir='/model',
                                   tunables=tunables, rank_ports={'dp_size': 8})
            self.assertEqual(argv.count('--kv-cache-dtype-skip-layers'), 1)
            self.assertEqual(argv[argv.index('--kv-cache-dtype-skip-layers') + 1:], ['27', 'sliding_window', '48'])
            spec = json.loads(argv[argv.index('--speculative-config') + 1])
            self.assertEqual((spec['method'], spec['model']), ('eagle3', str(draft)))
            self.assertNotIn('kv_cache_dtype', spec)

            # Older submit files and DSpark recipes can provide the complete spec via extra_args.
            del spec['method']  # The fork infers EAGLE3 from the published model path.
            spec['kv_cache_dtype'] = 'auto'
            tunables.update(eagle3_draft='', extra_args=['--speculative-config=' + json.dumps(spec),
                                                         '--kv_cache_dtype_skip_layers=33'])
            argv = replica_command(teacher, PROFILES['sft-mochi-eval']['protocol'], port=20000, model_dir='/model',
                                   tunables=tunables, rank_ports={'dp_size': 8})
            self.assertEqual(argv[-3:], ['--kv-cache-dtype-skip-layers', '33', '48'])
            inline_spec = next(x.partition('=')[2] for x in argv if x.startswith('--speculative-config='))
            self.assertNotIn('kv_cache_dtype', json.loads(inline_spec))

    def test_three_layer_draft_and_inline_arguments(self):
        from mochi_serve.draft.kv_args import draft_server_args

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            draft = root / 'draft'
            draft.mkdir()
            (root / 'config.json').write_text('{"num_hidden_layers":4}')
            (draft / 'config.json').write_text('{"num_hidden_layers":3}')
            spec = json.dumps({'method': 'dspark', 'model': str(draft)})
            argv = ['--kv-cache-dtype-skip-layers', '1', '--kv_cache_dtype_skip_layers=2',
                    f'--speculative-config={spec}']
            self.assertEqual(draft_server_args(argv, root), [argv[-1], '--kv-cache-dtype-skip-layers', '2', '4', '5', '6'])
            lookup = ['--speculative-config', '{"method":"ngram_gpu"}']
            self.assertEqual(draft_server_args(lookup, '/unused'), lookup)

            dotted = [*lookup, '--speculative_config.method=dspark', '--speculative-config.model', str(draft),
                      '--speculative-config.kv_cache_dtype=auto']
            self.assertEqual(draft_server_args(dotted, root),
                             [*dotted[:-1], '--speculative-config.kv_cache_dtype=null',
                              '--kv-cache-dtype-skip-layers', '4', '5', '6'])


class MarinMochiEvalTeacher(unittest.TestCase):
    """marin-mochi-sft-eval: sft-mochi-eval's lookup recipe on Marin's released SFT, except for its format."""

    def recipe(self):
        recipes = Path(__file__).resolve().parents[2] / 'mochi_serve/recipes'
        return {**json.loads((recipes / 'eval_nvfp4_4gpu.json').read_text()),
                **json.loads((recipes / 'lookup_k3.json').read_text())}

    def render(self, slug, **extra):
        teacher = load_teacher(slug)
        tunables = {**teacher['serving']['tunables'], **self.recipe(), **extra}
        argv = replica_command(teacher, PROFILES[slug]['protocol'], port=20000, model_dir='/model',
                               tunables=tunables, rank_ports={'dp_size': 4})
        with TemporaryDirectory() as tmp:
            env = replica_env(teacher, gpus=['GPU-a', 'GPU-b', 'GPU-c', 'GPU-d'], scratch=tmp, tunables=tunables,
                              base_env={})
        return argv, {k: v for k, v in env.items() if not k.endswith(('_CACHE_ROOT', '_CACHE_DIR', '_BASE', 'HOME'))}

    def test_lookup_recipe_differs_from_sft_mochi_only_in_format(self):
        ours, ours_env = self.render('sft-mochi-eval')
        marin, marin_env = self.render('marin-mochi-sft-eval')
        want = list(ours)
        for flag, value in (('--served-model-name', 'marin-mochi'), ('--reasoning-parser', 'datakit'),
                            ('--tool-call-parser', 'datakit')):
            want[want.index(flag) + 1] = value
        self.assertEqual(marin, want)
        self.assertEqual(marin[marin.index('--chat-template') + 1], '/model/chat_template.jinja')
        self.assertEqual(json.loads(marin[marin.index('--speculative-config') + 1])['method'], 'ngram_gpu')
        self.assertTrue(marin_env['MOCHI_KV_SCALES'].endswith('mochi_serve/kv_scales_marin_s400407.json'))
        # no MTP drafter switch on this spec (draft models are refused); sft-mochi-eval renders MOCHI_MTP=0 (#697)
        self.assertNotIn('MOCHI_MTP', marin_env)
        self.assertEqual(ours_env.pop('MOCHI_MTP'), '0')
        self.assertEqual(marin_env, {**ours_env, 'MOCHI_KV_SCALES': marin_env['MOCHI_KV_SCALES']})

    def test_only_lookup_speculation(self):
        mtp = json.dumps({'method': 'mtp', 'num_speculative_tokens': 3})
        eagle = json.dumps({'model': '/draft', 'num_speculative_tokens': 3})
        lookup_with_model = json.dumps({'method': 'ngram_gpu', 'model': '/draft'})
        for extra in (['--speculative-config', mtp], [f'--speculative-config={eagle}'],
                      ['--speculative_config.method=mtp'], ['--speculative-config', lookup_with_model],
                      ['-sc', eagle], ['-sc.method=mtp'], ['--spec-method', 'mtp', '--spec-tokens', '3'],
                      ['--spec_model', '/draft'], ['--speculative', mtp], ['--config', '/tmp/c.yaml'],
                      ['--conf=/tmp/c.yaml'], ['--speculative-config', 'not json'], ['-s', mtp],
                      ['-s.method=mtp'], ['-s.method', 'mtp', '-s.num_speculative_tokens', '3'], ['-s=' + mtp],
                      ['-sc.model=/draft']):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, 'allows only speculative methods'):
                self.render('marin-mochi-sft-eval', gpu_prompt_lookup=False, extra_args=extra)
        self.assertNotIn('speculative_methods', load_teacher('sft-mochi-eval')['serving'])   # ours may run drafts
        argv, _ = self.render('marin-mochi-sft-eval', gpu_prompt_lookup=False)
        self.assertNotIn('--speculative-config', argv)
        mtp = json.loads((Path(__file__).resolve().parents[2] / 'mochi_serve/recipes/eval_nvfp4_4gpu_mtp.json').read_text())
        for tun in (mtp, {'mtp_draft': '/head'}, {'eagle3_draft': '/draft'}, {'mochi_mtp': 1}, {'mtp_fp8': True},
                    {'mtp_fp8': '1'}):
            with self.subTest(tunables=sorted(tun)), self.assertRaisesRegex(ValueError, 'draft tunables'):
                self.render('marin-mochi-sft-eval', **tun)
        with self.assertRaisesRegex(ValueError, 'allows only speculative methods'):   # a draft after the lookup
            self.render('marin-mochi-sft-eval', extra_args=['-s.model', '/draft'])
        argv, _ = self.render('marin-mochi-sft-eval', extra_args=['-sc', json.dumps({'method': 'ngram_gpu'})])
        self.assertIn('-sc', argv)

    def test_request_and_template_follow_marin(self):
        teacher = load_teacher('marin-mochi-sft-eval')
        self.assertEqual(teacher['request']['overrides']['chat_template_kwargs'], {'enable_thinking': True})
        self.assertEqual(teacher['counting']['render_kwargs']['enable_thinking'], True)
        # the template Marin ships at cfc315a0 is the one datakit-eval admitted for Marin's Snowball releases
        shipped = teacher['checkpoint_checks']['chat_template_sha256']
        self.assertEqual(len(shipped), 1)
        self.assertIn(shipped[0], load_teacher('datakit-eval')['checkpoint_checks']['chat_template_sha256'])
        self.assertNotIn('eagle3_draft', teacher['serving']['optional_args'])

    def test_speculative_configs(self):
        from synth.vllm_launch import speculative_configs

        argv = ['--x', '--speculative-config', '{"method": "ngram_gpu"}', '--speculative-config={"method": "a"}',
                '--speculative_config.method=b', '--speculative-config.model', '/m']
        self.assertEqual(speculative_configs(argv), [{'method': 'ngram_gpu'}, {'method': 'a'},
                                                     {'method': 'b', 'model': '/m'}])
        self.assertEqual(speculative_configs(['--max-num-seqs', '4']), [])



if __name__ == '__main__':
    unittest.main()
