"""Offline, deterministic radar. Only /input data influence predictions."""
import json
import math
from pathlib import Path
import statistics
import sys


def number(value, default=0.0):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    try:
        value = float(value)
    except (ValueError, OverflowError):
        return default
    return value if math.isfinite(value) and 0 <= value <= 1e12 else default


def mean(values):
    return sum(values) / len(values) if values else 0.0


def clip(value, low, high):
    return min(high, max(low, value))


def history(game):
    raw = game.get('daily_visits')
    if not isinstance(raw, list) or not raw:
        return []
    age = max(1, int(number(game.get('days_since_release'), len(raw))))
    return [number(v) for v in raw[-min(age, 14):]]


def trend(values):
    """Theil--Sen log slope resists individual noisy or viral days."""
    logs = [math.log1p(v) for v in values]
    slopes = [(logs[j] - logs[i]) / (j - i)
              for i in range(len(logs)) for j in range(i + 1, len(logs))]
    return statistics.median(slopes) if slopes else 0.0


def platform(games):
    slopes = []
    for game in games:
        if not isinstance(game, dict):
            continue
        a = history(game)
        if number(game.get('visits')) >= 25000 and len(a) == 14:
            slopes.append(math.log((sum(a[-7:]) + 7) / (sum(a[:7]) + 7)) / 7)
    return statistics.median(slopes) if len(slopes) >= 12 else 0.0


def features(game, climate):
    """Fixed transformations, no names, creators, dates or identifier signal."""
    a = history(game)
    if not a or not any(a):
        return None
    visits = number(game.get('visits'), -1)
    if not 0 <= visits < 25000:
        return None
    age = max(1, number(game.get('days_since_release'), len(a)))
    n = len(a)
    slope = clip(trend(a), -0.5, 0.5)
    short = clip(trend(a[-7:]), -0.5, 0.5)
    m3, m7 = mean(a[-3:]), mean(a[-7:])
    previous = mean(a[:-7]) if n > 7 else mean(a)
    r3 = math.log((m3 + 1) / (m7 + 1))
    r7 = math.log((m7 + 1) / (previous + 1))
    fav = min(visits, number(game.get('favorites'))) / max(100, visits)
    session = number(game.get('avg_session_min'))
    quality = clip((fav - 0.04) / 0.04, -1, 2)
    session_quality = clip((session - 12) / 10, -1.2, 2)
    logs = [math.log1p(v) for v in a]
    intercept = statistics.median([v - slope * i for i, v in enumerate(logs)])
    level = math.exp(intercept + slope * (n - 1)) - 1
    residual = math.sqrt(mean([(v - intercept - slope * i) ** 2
                              for i, v in enumerate(logs)]))
    jumps = [abs(logs[i] - logs[i-1]) for i in range(1, n)]
    jump = max(jumps, default=0.0)
    decline = math.log((a[-1] + 1) / (max(a[-4:]) + 1))
    # A single day's shock cannot become a month-long exponential forecast.
    smooth_level = min(level, m3 * 1.25)
    # A launch observed for two days has much less evidence than two weeks.
    reliability = min(1.0, (n - 1) / 6)
    growth = clip((0.7 * slope + 0.3 * short) * reliability, -0.08, 0.22)
    persistence = clip(0.65 + 0.12 * quality + 0.1 * session_quality, 0.35, 1)
    future = sum(smooth_level * math.exp(growth * day * persistence)
                 for day in range(1, 31))
    projection = math.log(max(1, visits + future) / 100000)
    return [projection, clip(slope, -0.15, 0.3) * 10,
            clip(short - slope, -0.15, 0.15) * 10,
            r3, clip(r7, -3, 3), quality, session_quality,
            clip(residual, 0, 2), clip(jump, 0, 5), decline,
            min(n, 14) / 14, math.log1p(max(0, age - 14)) / 5,
            math.log1p(visits / age) / 7,
            clip(climate * 30, -1.5, 1.5),
            (quality + session_quality) * max(0, slope) * 5,
            math.log((m3 + 1) / (visits / age + 1)),
            min(n, 7) / 7 * clip(short, -0.15, 0.3) * 10]


def rank(snapshot):
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get('games'), list):
        return []
    games = snapshot['games']
    climate = platform(games)
    if climate < -0.017:
        return []
    candidates = []
    # This small text file contains fitted numeric parameters, never code.
    try:
        model = json.loads(Path(__file__).with_name('model.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    counts = {}
    for game in games:
        if isinstance(game, dict) and isinstance(game.get('id'), str):
            counts[game['id']] = counts.get(game['id'], 0) + 1
    for game in games:
        if not isinstance(game, dict):
            continue
        ident = game.get('id')
        if not isinstance(ident, str) or not ident or counts[ident] != 1:
            continue
        x = features(game, climate)
        if x is None:
            continue
        score = model['weights'][0] + sum(
            w * (v - c) / s for w, v, c, s in zip(
                model['weights'][1:], x, model['center'], model['scale']))
        if score > model['threshold']:
            candidates.append((score, ident))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    return [ident for _, ident in candidates[:10]]


def read_answer(path):
    try:
        return rank(json.loads(path.read_text(encoding='utf-8-sig')))
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        return []


def main():
    # Optional explicit paths support local testing without altering /input.
    if len(sys.argv) == 3:
        inputs = [(Path(sys.argv[1]), Path(sys.argv[2]))]
    else:
        inputs = [(p, Path('/output') / (p.stem + '.out'))
                  for p in sorted(Path('/input').glob('*.in'))]
    for source, target in inputs:
        answer = read_answer(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({'ranked': answer}, separators=(',', ':')) + '\n',
                          encoding='utf-8')


if __name__ == '__main__':
    main()
