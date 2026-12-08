"""Worker.inbox(): an inbox file the worker cannot read now is skipped and read again on the next scan; one that never
parses is removed after a grace period so the controller re-publishes it. It never ends the worker (2026-12-04: a Lustre
EIO in the unguarded read killed a 48-slot worker and its 46 live attempts)."""
import errno
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from synth import worker as W


def bare_worker(root):
    w = W.Worker.__new__(W.Worker)   # only what inbox() reads: no campaign file, no scratch, no Harbor
    w.home = root / 'ops' / 'workers' / '0'
    (w.home / 'inbox').mkdir(parents=True)
    w.active, w.inbox_errors, w.inbox_bad = {}, {}, {}
    w.campaign = types.SimpleNamespace(root_for=lambda kind: root / kind)
    return w


def put(w, uid, text=None):
    (w.home / 'inbox' / f'{uid}.json').write_text(json.dumps({'id': uid, 'kind': 'eval'}) if text is None else text)


def ids(w):
    return [item['id'] for item in w.inbox()]


class InboxReadErrors(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.w = bare_worker(Path(self.tmp.name))

    def test_eio_on_one_file_skips_it_until_the_next_scan(self):
        for uid in ('a', 'b'):
            put(self.w, uid)
        real = W.read

        def eio_on_a(path, default=None):
            if Path(path).name == 'a.json':
                raise OSError(errno.EIO, 'Input/output error')
            return real(path, default)
        with mock.patch.object(W, 'read', eio_on_a), mock.patch('builtins.print') as log:
            self.assertEqual(ids(self.w), ['b'])
            self.assertEqual(ids(self.w), ['b'])
        self.assertEqual(log.call_count, 1)   # logged once per file per 5 minutes, not every scan
        self.assertIn('a.json', log.call_args.args[0])
        self.assertEqual(ids(self.w), ['a', 'b'])   # readable again: started on the next scan

    def test_eio_on_the_result_check_skips_the_file(self):
        put(self.w, 'a')
        with mock.patch.object(Path, 'exists', side_effect=OSError(errno.EIO, 'Input/output error')), \
                mock.patch('builtins.print'):
            self.assertEqual(ids(self.w), [])
        self.assertEqual(ids(self.w), ['a'])

    def test_unparseable_files_are_skipped_then_removed_for_republishing(self):
        put(self.w, 'a', '')                 # 0 bytes after an EIO between write and rename
        put(self.w, 'b', '{"id": "b", "ki')  # truncated
        put(self.w, 'c', '[1, 2]')           # valid JSON, not an item
        put(self.w, 'd', '{"kind": "eval"}')
        put(self.w, 'e')
        with mock.patch('builtins.print'):
            self.assertEqual(ids(self.w), ['e'])
            self.assertEqual(ids(self.w), ['e'])   # within the grace period: kept
        bad = {'a.json', 'b.json', 'c.json', 'd.json'}
        self.assertEqual(set(self.w.inbox_bad), bad)
        self.assertTrue(all((self.w.home / 'inbox' / n).exists() for n in bad))
        for n in bad:   # the grace period has passed
            self.w.inbox_bad[n] -= W.INBOX_CORRUPT_GRACE_SEC + 1
        with mock.patch('builtins.print') as log:
            self.assertEqual(ids(self.w), ['e'])
        self.assertEqual(sorted(p.name for p in (self.w.home / 'inbox').iterdir()), ['e.json'])
        self.assertEqual(self.w.inbox_bad, {})
        self.assertEqual(sum('removed' in c.args[0] for c in log.call_args_list), 4)
        put(self.w, 'a')   # the controller publishes it again (a live attempt's missing inbox file)
        self.assertEqual(ids(self.w), ['a', 'e'])

    def test_eio_never_removes_a_file(self):
        put(self.w, 'a')
        with mock.patch.object(W, 'read', side_effect=OSError(errno.EIO, 'Input/output error')), \
                mock.patch('builtins.print'), mock.patch.object(W.time, 'time', side_effect=[1000.0, 1000.0, 5000.0, 5000.0]):
            self.assertEqual(ids(self.w), [])
            self.assertEqual(ids(self.w), [])   # an hour later: still there, read again
        self.assertTrue((self.w.home / 'inbox' / 'a.json').exists())
        self.assertEqual(ids(self.w), ['a'])

    def test_a_file_that_parses_again_clears_its_grace_timer(self):
        put(self.w, 'a', '')
        with mock.patch('builtins.print'):
            self.assertEqual(ids(self.w), [])
        put(self.w, 'a')
        self.assertEqual(ids(self.w), ['a'])
        self.assertEqual(self.w.inbox_bad, {})

    def test_eio_listing_the_inbox_yields_nothing(self):
        put(self.w, 'a')
        with mock.patch.object(Path, 'glob', side_effect=OSError(errno.EIO, 'Input/output error')), \
                mock.patch('builtins.print'):
            self.assertEqual(ids(self.w), [])
        self.assertEqual(ids(self.w), ['a'])

    def test_active_and_finished_items_are_not_started_again(self):
        for uid in ('a', 'b', 'c'):
            put(self.w, uid)
        self.w.active = {'a': {}}
        done = Path(self.tmp.name) / 'eval' / 'raw' / 'b'
        done.mkdir(parents=True)
        (done / 'worker-result.json').write_text('{}')
        self.assertEqual(ids(self.w), ['c'])
        self.assertEqual(self.w.inbox_errors, {})

    def test_active_items_are_skipped_by_name_without_a_read(self):
        """A full worker scans every 5 s: its active items' files (<id>.json) are not read again."""
        for uid in ('a', 'b', 'c'):
            put(self.w, uid)
        self.w.active = {'a': {}, 'b': {}}
        with mock.patch.object(W, 'read', wraps=W.read) as reads:
            self.assertEqual(ids(self.w), ['c'])
        self.assertEqual([Path(c.args[0]).name for c in reads.call_args_list], ['c.json'])


if __name__ == '__main__':
    unittest.main()
