import os
import subprocess
import tempfile
import unittest

from synth import collect_snapshot as cs

TOML = '''[verifier]
[[verifier.collect]]
command = "mkdir -p /logs/artifacts && printf 'a\\\\0b' > /logs/artifacts/model.patch"
[[verifier.collect]]
command = "echo other > /logs/artifacts/other.txt"
'''


class CollectSnapshot(unittest.TestCase):
    def test_protocol_config(self):
        from synth.config import patch_snapshot_config
        rec = patch_snapshot_config({'at_sec': 10800, 'collect_artifacts': ['/logs/artifacts/model.patch']})
        self.assertEqual((rec['at_sec'], rec['collect_artifacts'], rec['timeout_sec']),
                         ([10800.0], ['/logs/artifacts/model.patch'], 600.0))
        self.assertNotIn('command', rec)
        for bad in ({'at_sec': 0, 'collect_artifacts': ['/logs/artifacts/x']},
                    {'at_sec': 5, 'collect_artifacts': ['/tmp/x']},
                    {'at_sec': 5, 'collect_artifacts': ['/logs/artifacts/x'], 'command': 'true'},
                    {'at_sec': 5, 'collect_artifacts': []}):
            with self.assertRaises(ValueError):
                patch_snapshot_config(bad)

    def test_only_hooks_writing_the_artifacts_run_and_nothing_lands_in_logs(self):
        self.assertEqual(len(cs.hooks_writing(TOML, ['/logs/artifacts/model.patch'])), 1)
        self.assertIsNone(cs.command(TOML, ['/logs/artifacts/absent.patch']))
        cmd = cs.command(TOML, ['/logs/artifacts/model.patch', '/logs/artifacts/missing.patch'])
        self.assertNotIn('/logs/artifacts', cmd)
        out = subprocess.run(['bash', '-c', cmd], check=True, capture_output=True).stdout
        self.assertEqual(cs.split(out), {'model.patch': b'a\0b', 'missing.patch': None})

    def test_attempt_env(self):
        from synth.config import patch_snapshot_config
        snap = patch_snapshot_config({'at_sec': [10800, 5400], 'collect_artifacts': ['/logs/artifacts/model.patch']})
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'task.toml')
            with open(path, 'w') as f:
                f.write(TOML)
            env = {'PI_PATCH_SNAPSHOT_AT_SEC': '5400,10800', 'PI_PATCH_SNAPSHOT_TIMEOUT_SEC': '600'}
            self.assertTrue(cs.attempt_env(env, snap, path))
            self.assertIn('model.patch', env['PI_PATCH_SNAPSHOT_CMD'])
            env = {'PI_PATCH_SNAPSHOT_AT_SEC': '5400,10800', 'PI_PATCH_SNAPSHOT_TIMEOUT_SEC': '600'}
            self.assertIsNone(cs.attempt_env(env, snap, os.path.join(d, 'absent.toml')))
            self.assertEqual(env, {})   # no hook: no snapshot
            env = {'PI_PATCH_SNAPSHOT_CMD': 'x'}
            self.assertIsNone(cs.attempt_env(env, {'at_sec': [5.0], 'command': 'x'}, path))
            self.assertEqual(env, {'PI_PATCH_SNAPSHOT_CMD': 'x'})   # a campaign-wide command is left alone

if __name__ == '__main__':
    unittest.main()
