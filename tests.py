"""Synthetic correctness tests, not training data or accuracy evidence."""
import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import main

ROOT = Path(__file__).resolve().parent
GROWTH = [50, 62, 79, 100, 128, 165, 210, 270, 350, 450, 580, 750, 970, 1250]


def game(ident='g1', **updates):
    g = dict(id=ident, name='QA', creator='QA', visits=7000, favorites=700,
             avg_session_min=20, days_since_release=25, daily_visits=GROWTH[:])
    g.update(updates)
    return g


def snapshot(*games):
    return {'snapshot_date': '2026-01-01', 'games': list(games)}


def rating(g):
    model = json.loads((ROOT / 'model.json').read_text())
    x = main.features(g, 0.)
    assert x is not None
    return model['weights'][0] + sum(w * (v-c)/s for w, v, c, s in zip(
        model['weights'][1:], x, model['center'], model['scale']))


class RadarTests(unittest.TestCase):
    def test_01_organic_growth(self):
        self.assertEqual(main.rank(snapshot(game())), ['g1'])

    def test_02_spike_then_decline(self):
        spike = game(daily_visits=[100] * 10 + [8000, 3000, 500, 100], visits=16000)
        latest = game('g2', daily_visits=[100] * 13 + [9000], visits=16000)
        self.assertEqual(main.rank(snapshot(spike, latest)), [])

    def test_03_increasing_engagement(self):
        # Only aggregate engagement is observable in the task. These sequential
        # QA observations test sensitivity, not an unavailable historical signal.
        scores = [rating(game(favorites=f, avg_session_min=s))
                  for f, s in [(300, 10), (500, 15), (700, 20)]]
        self.assertLess(scores[0], scores[1])
        self.assertLess(scores[1], scores[2])

    def test_04_high_visits_declining(self):
        g = game(visits=24000, daily_visits=list(reversed(GROWTH)))
        self.assertEqual(main.rank(snapshot(g)), [])

    def test_05_new_launch(self):
        g = game(visits=3020, favorites=300, days_since_release=5,
                 daily_visits=[0] * 9 + [200, 320, 500, 800, 1200])
        self.assertEqual(main.rank(snapshot(g)), ['g1'])
        self.assertEqual(main.history(g), [200, 320, 500, 800, 1200])

    def test_06_low_engagement(self):
        low = game(favorites=10, avg_session_min=2)
        self.assertLess(rating(low), rating(game()))
        flat = game(visits=1400, favorites=1, avg_session_min=1,
                    daily_visits=[100] * 14)
        self.assertEqual(main.rank(snapshot(flat)), [])

    def test_07_no_breakouts(self):
        established = [game('e' + str(i), visits=100000, days_since_release=100,
                            daily_visits=[int(1000 * 0.97**j) for j in range(14)])
                       for i in range(20)]
        self.assertEqual(main.rank(snapshot(game(), *established)), [])
        self.assertEqual(main.rank(snapshot(game(daily_visits=[10] * 14))), [])

    def test_08_empty(self):
        for value in (None, {}, [], '', {'games': []}, {'games': None}):
            self.assertEqual(main.rank(value), [])
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            p = Path(directory) / 'empty.in'
            p.write_bytes(b'')
            self.assertEqual(main.read_answer(p), [])

    def test_09_malformed(self):
        records = [None, 'bad', {}, {'id': 'g3', 'visits': '100'},
                   game('g4', daily_visits=None), game('g5', visits=float('nan')),
                   game('g6', visits=True), game('g7', visits=-1),
                   game('g8', visits=10**1000), game('g9', daily_visits=[{}, None]),
                   game('g10', favorites=[], avg_session_min='bad',
                        days_since_release=None)]
        picks = main.rank(snapshot(*records))
        self.assertTrue(set(picks) <= {'g10'})
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            p = Path(directory) / 'bad.in'
            for data in (b'{', b'\xff', b'null', b'[]', b'{"games":[null]}'):
                p.write_bytes(data)
                self.assertEqual(main.read_answer(p), [])

    def test_10_visit_boundary(self):
        data = snapshot(*(game('g' + str(i), visits=v)
                          for i, v in enumerate((24999, 25000, 25001))))
        self.assertEqual(main.rank(data), ['g0'])

    def test_order_duplicates_and_cap(self):
        games = [game('g' + str(i)) for i in range(20)]
        forward = main.rank(snapshot(*games))
        self.assertEqual(len(forward), 10)
        self.assertEqual(forward, main.rank(snapshot(*reversed(games))))
        self.assertEqual(forward, sorted(g['id'] for g in games)[:10])
        self.assertEqual(main.rank(snapshot(game(), game())), [])
        changed = copy.deepcopy(games)
        for g in changed:
            g.update(name='irrelevant', creator='irrelevant')
        self.assertEqual(main.rank({'snapshot_date': '2099-12-31', 'games': changed}), forward)

    def test_default_mount_paths(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            inp, out = root / 'input', root / 'output'
            inp.mkdir()
            (inp / 'case.in').write_text(json.dumps(snapshot(game())))
            calls = []
            def mapped(value):
                calls.append(value)
                return {'/input': inp, '/output': out}.get(value, Path(value))
            # Exercise the no-arguments branch with virtualized mount roots.
            with patch.object(main.sys, 'argv', ['main.py']), patch.object(main, 'Path', mapped):
                main.main()
            self.assertIn('/input', calls)
            self.assertIn('/output', calls)
            self.assertEqual(json.loads((out / 'case.out').read_text()), {'ranked': ['g1']})

    def test_entrypoint_offline_audit(self):
        tree = ast.parse((ROOT / 'main.py').read_text())
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.add(node.module)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotIn(node.func.id, {'eval', 'exec', '__import__', 'compile'})
        self.assertEqual(imports, {'json', 'math', 'pathlib', 'statistics', 'sys'})


if __name__ == '__main__':
    unittest.main()
