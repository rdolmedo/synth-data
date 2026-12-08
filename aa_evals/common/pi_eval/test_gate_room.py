"""Replay of the sftx q38-main stall (11-28): two replicas both report queued new conversations, but replica 1's
engine still has room. The worker must not pause the run (it claims, pinning to the replica with room), and the
dispatcher must not back off its credit. Real /gate/status HTTP endpoints, as the gate serves them."""
import http.server
import json
import threading

from aa_evals.common.dispatch import dispatcher as dsp
from aa_evals.common.pi_eval import worker as W
from aa_evals.common.pi_eval.test_idle_exit import make

STATUS = {'r0': {'queued_new': 4, 'room': 0, 'limit': 31}, 'r1': {'queued_new': 3, 'room': 16, 'limit': 51}}


def serve():
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps(STATUS[self.path.split('/')[1]]).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    srv = http.server.HTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def worker(tmp_path, monkeypatch, urls):
    w = make(tmp_path, max_starts=100, items=[(f't{i}', 0) for i in range(8)])
    w.config = {'agent': 'pi', 'model_spec': 'serving:fake', 'served': 'm', 'max_in_flight': 100}
    w.urls, w.held_urls, w.pinned = [], frozenset(), {}
    monkeypatch.setattr(W.registry, 'alive', lambda *a: (True, {'urls': urls, 'served': 'm'}, ''))
    monkeypatch.setattr(W, 'alive', lambda *a: True)
    return w


def test_replica_with_room_keeps_the_run_claiming(tmp_path, monkeypatch):
    srv = serve()
    base = f'http://127.0.0.1:{srv.server_port}'
    urls = [f'{base}/r0/v1', f'{base}/r1/v1']
    try:
        assert [W.gate_queued_new(u) for u in urls] == [4, 0]   # r1's 3 queued fit its room of 16
        w = worker(tmp_path, monkeypatch, urls)
        w.refresh()
        adm = json.loads((w.run / 'queue' / 'admission.json').read_text())
        assert not adm['paused'] and adm['reason'] is None and adm['gate_held_replicas'] == [0]
        assert w.held_urls == {urls[0]}                          # new attempts pinned to r1, which has room
        # both replicas really held (no room on either): the run pauses as before
        STATUS['r1'] = {'queued_new': 3, 'room': 0}
        w.refresh()
        adm = json.loads((w.run / 'queue' / 'admission.json').read_text())
        assert adm['paused'] and adm['reason'] == 'gate holds 7 new conversation(s)'
    finally:
        STATUS['r1'] = {'queued_new': 3, 'room': 16, 'limit': 51}
        srv.shutdown()


def test_dispatcher_does_not_back_off_with_room(tmp_path, monkeypatch):
    srv = serve()
    base = f'http://127.0.0.1:{srv.server_port}'
    try:
        reg = tmp_path / 'serving' / 'm'
        reg.mkdir(parents=True)
        (reg / 'endpoints.json').write_text(json.dumps({'gate_status_urls': [f'{base}/r0/gate/status',
                                                                             f'{base}/r1/gate/status']}))
        d = object.__new__(dsp.Dispatcher)
        d.cfg = {}
        monkeypatch.setattr(dsp.Dispatcher, 'registry', lambda self: 'm')
        monkeypatch.setattr(dsp.Dispatcher, 'registry_root', lambda self: tmp_path / 'serving')
        assert d.gate_queued() == 0                              # min over replicas of what waits beyond room
        STATUS['r1'] = {'queued_new': 3, 'room': 0}
        assert d.gate_queued() == 3                              # every replica holds: back off as before
    finally:
        STATUS['r1'] = {'queued_new': 3, 'room': 16, 'limit': 51}
        srv.shutdown()
