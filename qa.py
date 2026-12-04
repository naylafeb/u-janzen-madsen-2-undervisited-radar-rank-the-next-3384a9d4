"""Real mount-path/offline integration checks and official public checker/scorer.
Linux requires bubblewrap; all local artifacts stay under .qa (git-ignored).
"""
import argparse
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
import validate

ROOT = Path(__file__).resolve().parent


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024**2, 1024 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))


def run(kit):
    kit = Path(kit).resolve()
    work = ROOT / '.qa'
    work.mkdir(exist_ok=True)
    outputs = [work / 'output1', work / 'output2']
    for directory in outputs:
        directory.mkdir(exist_ok=True)
        for old in directory.glob('*.out'):
            old.unlink()
    manifest = json.loads((kit / 'examples/reference/manifest.json').read_text())
    bubblewrap = shutil.which('bwrap')
    node = shutil.which('node')
    if not bubblewrap or not node:
        raise RuntimeError('bwrap and node are required for this integration harness')
    rows = []
    for case in manifest['cases']:
        ident = case['id']
        source = kit / 'examples/input' / (ident + '.in')
        durations = []
        for output in outputs:
            # unshare creates the network namespace without bubblewrap's
            # loopback-address setup, which some container kernels disallow.
            command = ['/usr/bin/unshare', '--net', bubblewrap,
                       '--die-with-parent', '--new-session',
                       '--unshare-pid', '--unshare-ipc',
                       '--unshare-uts', '--clearenv',
                       '--ro-bind', '/usr', '/usr', '--ro-bind', '/lib', '/lib',
                       '--ro-bind', '/lib64', '/lib64', '--proc', '/proc',
                       '--dev', '/dev', '--dir', '/app',
                       '--ro-bind', str(ROOT / 'main.py'), '/app/main.py',
                       '--ro-bind', str(ROOT / 'model.json'), '/app/model.json',
                       '--dir', '/input', '--ro-bind', str(source), '/input/' + source.name,
                       '--bind', str(output), '/output', '--chdir', '/app',
                       '/usr/bin/python3', '-I', '-B', 'main.py']
            start = time.perf_counter()
            proc = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                                  timeout=case['time_cap_ms'] / 1000, preexec_fn=limits)
            durations.append(time.perf_counter() - start)
            assert proc.returncode == 0, proc.stderr.decode(errors='replace')
            assert not proc.stdout and not proc.stderr, 'unexpected debug output'
        answers = [(d / (ident + '.out')).read_bytes() for d in outputs]
        assert answers[0] == answers[1], 'nondeterministic output'
        answer = json.loads(answers[0])['ranked']
        snapshot = json.loads(source.read_text())
        eligible = {g['id'] for g in snapshot['games'] if g['visits'] < 25000}
        assert len(answer) <= 10 and len(set(answer)) == len(answer)
        assert set(answer) <= eligible
        reference = kit / 'examples/reference' / (ident + '.out')
        truth = json.loads(reference.read_text())
        truth = truth.get('breakouts', truth['ranked'])
        check = subprocess.run([node, str(kit / 'examples/reference/checker/pack/main.ts'),
                                str(source), str(reference), str(outputs[0] / (ident + '.out'))],
                               capture_output=True, text=True, timeout=2.5)
        assert check.returncode in (0, 1), check.stderr
        rows.append(dict(case=ident, seconds=durations, picks=len(answer),
                         caught=len(set(answer) & set(truth)), breakouts=len(truth),
                         false_positives=len(set(answer) - set(truth)),
                         score=validate.score(answer, truth),
                         checker=check.stdout.strip(), passed=check.returncode == 0))
        # Independent interpreter, explicit file paths, same bytes.
        cross = work / 'cross.out'
        proc = subprocess.run([sys.executable, '-I', '-B', str(ROOT / 'main.py'),
                               str(source), str(cross)], stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=2)
        assert proc.returncode == 0 and not proc.stdout and not proc.stderr
        assert cross.read_bytes() == answers[0], 'cross-interpreter mismatch'
    environment = dict(os.environ)
    environment.update(MAKEFUN_OUTPUT_DIR=str(outputs[0]),
                       MAKEFUN_REFERENCE_DIR=str(kit / 'examples/reference'),
                       MAKEFUN_SCORES_DIR=str(work / 'scores'))
    scorer = subprocess.run([node, str(kit / 'program/scorer/main.ts')],
                            env=environment, capture_output=True, text=True, timeout=45)
    assert scorer.returncode == 0, scorer.stderr
    result = {'rows': rows,
              'scorer': json.loads((work / 'scores/scores.json').read_text()),
              'practice': validate.summary(rows[1:]),
              'max_seconds': max(t for row in rows for t in row['seconds']),
              'sandbox_python': subprocess.check_output(['/usr/bin/python3', '--version'], text=True).strip(),
              'cross_python': sys.version.split()[0]}
    (work / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kit')
    run(parser.parse_args().kit)
