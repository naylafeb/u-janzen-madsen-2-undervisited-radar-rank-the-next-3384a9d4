"""Reproduce fitting and chronological validation using only the public kit.
No synthetic training examples. This module is never imported by the entrypoint.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import main


def solve(matrix, target):
    a = [row[:] + [v] for row, v in zip(matrix, target)]
    n = len(a)
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(a[i][k]))
        a[k], a[p] = a[p], a[k]
        divisor = a[k][k]
        if abs(divisor) < 1e-12:
            divisor = 1e-12
        a[k] = [v / divisor for v in a[k]]
        for i in range(n):
            if i != k:
                factor = a[i][k]
                a[i] = [v - factor * w for v, w in zip(a[i], a[k])]
    return [row[-1] for row in a]


def fit(cases, penalty):
    data = []
    for ident, snapshot, reference in cases:
        climate = main.platform(snapshot['games'])
        for g in snapshot['games']:
            x = main.features(g, climate)
            if x is not None:
                y = math.log(max(1, reference['outcomes'][g['id']]) / 100000)
                data.append((x, y))
    columns = list(zip(*(x for x, y in data)))
    center = [statistics.mean(c) for c in columns]
    scale = [max(0.1, statistics.pstdev(c)) for c in columns]
    data = [([1.] + [(v - m) / s for v, m, s in zip(x, center, scale)], y)
            for x, y in data]
    width = len(center) + 1
    matrix = [[sum(x[j] * x[k] for x, y in data) +
               (penalty if j == k and j else 0)
               for k in range(width)] for j in range(width)]
    target = [sum(x[j] * y for x, y in data) for j in range(width)]
    return {'center': center, 'scale': scale, 'weights': solve(matrix, target)}


def rating(x, model):
    return model['weights'][0] + sum(w * (v - c) / s for w, v, c, s in
        zip(model['weights'][1:], x, model['center'], model['scale']))


def predict(snapshot, model, threshold):
    climate = main.platform(snapshot['games'])
    if climate < -0.017:
        return []
    candidates = []
    for game in snapshot['games']:
        x = main.features(game, climate)
        if x is not None:
            z = rating(x, model)
            if z > threshold:
                candidates.append((z, game['id']))
    return [ident for z, ident in sorted(candidates, key=lambda r: (-r[0], r[1]))[:10]]


def score(picks, truth):
    if not truth:
        return float(not picks)
    denominator = sum(1 / math.log2(i + 2)
                      for i in range(min(10, max(len(picks), len(truth)))))
    return sum(1 / math.log2(i + 2) for i, p in enumerate(picks) if p in truth) / denominator


def load_cases(kit):
    root = Path(kit) / 'examples'
    cases = [(p.stem, json.loads(p.read_text()),
              json.loads((root / 'reference' / (p.stem + '.out')).read_text()))
             for p in sorted((root / 'input').glob('p*.in'))]
    return sorted(cases, key=lambda c: c[1]['snapshot_date'])


def evaluate(cases, predictor):
    results = []
    for ident, snapshot, reference in cases:
        picks = predictor(snapshot)
        truth = reference['breakouts']
        caught = len(set(picks) & set(truth))
        results.append(dict(case=ident, date=snapshot['snapshot_date'],
                            picks=len(picks), breakouts=len(truth), caught=caught,
                            false_positives=len(picks) - caught,
                            score=score(picks, truth), ranked=picks))
    return results


def summary(results):
    picks = sum(r['picks'] for r in results)
    caught = sum(r['caught'] for r in results)
    return dict(cases=len(results), picks=picks, caught=caught,
                breakouts=sum(r['breakouts'] for r in results),
                false_positives=picks-caught, precision=caught/picks if picks else None,
                mean_score=statistics.mean(r['score'] for r in results),
                passes=sum(r['score'] >= 0.4 for r in results),
                empty_weeks=sum(not r['breakouts'] for r in results),
                empty_weeks_correct=sum(not r['breakouts'] and not r['picks'] for r in results))


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kit')
    parser.add_argument('--fit', action='store_true')
    args = parser.parse_args()
    cases = load_cases(args.kit)
    development, holdout = cases[:8], cases[8:]
    if args.fit:
        # The last four practice weeks are excluded from fitting and selection.
        trials = []
        for penalty in (1., 4., 16., 64.):
            models = [(fit(development[:n], penalty), development[n:n+2])
                      for n in (4, 6)]
            for threshold in (-1.5, -1., -0.5, 0.):
                result = [r for model, batch in models for r in
                          evaluate(batch, lambda s: predict(s, model, threshold))]
                trials.append((summary(result)['mean_score'], penalty, threshold))
        # Equal scores favor stronger shrinkage, then the stricter threshold.
        trials.sort(reverse=True)
        print('forward_validation', json.dumps(trials))
        best, penalty, threshold = trials[0]
        model = fit(development, penalty)
        model.update(threshold=threshold, penalty=penalty,
                     trained_through=development[-1][1]['snapshot_date'])
        Path('model.json').write_text(json.dumps(model, separators=(',', ':')) + '\n')
        print('model_selected', penalty, threshold, best)
    else:
        for name, batch in [('development', development), ('holdout', holdout)]:
            result = evaluate(batch, main.rank)
            print(name, json.dumps(summary(result)))
            print(json.dumps(result, indent=2))


if __name__ == '__main__':
    run()
