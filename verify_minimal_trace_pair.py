"""Exhaust the smaller affine configurations for the trace criterion.

Python 3.10+, run python -B verify_minimal_trace_pair.py.
No external libraries. Orbit pruning requires a checked invertible linear map
of relation columns. In particular no signature comparison discards an input.
"""

from collections import Counter, defaultdict
from itertools import combinations
from time import monotonic


def relation_columns(frame_set, d):
    """A binary basis of the relations, returned as columns."""
    r = d+1
    extra = frame_set[r:]
    cols = [0]*r
    for i, x in enumerate(extra):
        assert x.bit_length() <= d
        cols[0] |= (1 - x.bit_count() % 2) << i
        for j in range(d):
            cols[j+1] |= ((x >> j) & 1) << i
    return tuple(cols) + tuple(1 << i for i in range(len(extra)))


def relation_signature(cols, e):
    """Only used to restrict the list of possible maps."""
    mult = Counter(cols)
    weights = [sum(v for c,v in mult.items() if (c & x).bit_count() % 2)
               for x in range(1 << e)]
    colors = {c:(v, tuple(sorted(weights[x] for x in range(1 << e)
                                 if (c & x).bit_count() % 2)))
              for c,v in mult.items()}
    key = tuple(sorted(weights)), tuple(sorted(colors.values()))
    return key, (mult, colors)


def equivalent(first, second, e):
    a, ca = first
    b, cb = second
    if a == b:
        return True
    if a[0] != b[0]:
        return False
    choices = {x:[y for y in b if y and cb[y] == ca[x]]
               for x in a if x}
    # Pick a basis of distinct nonzero columns in the first multiset.
    basis = []
    span = [0]
    for x in sorted(choices, key=lambda x:len(choices[x])):
        if x not in span:
            basis.append(x)
            span += [x ^ t for t in span]
    assert len(basis) == e and len(span) == 1 << e

    def search(i, images):
        if i == e:
            # The construction forces linearity on the chosen basis.
            assert len(set(images)) == 1 << e
            assert all(a[x] == b[y] for x, y in zip(span, images))
            return True
        n = len(images)
        for y in choices[basis[i]]:
            if y in images:
                continue
            if all(a[span[n+j]] == b[y ^ t] for j,t in enumerate(images)):
                if search(i+1, images+[y ^ t for t in images]):
                    return True
        return False

    return search(0, [0])


def extend(reps, d, new_size):
    families = defaultdict(list)
    result = []
    e = new_size-d-1
    for s in reps:
        assert len(s)+1 == new_size
        for x in range(1 << d):
            if x in s:
                continue
            t = s + (x,)
            cols = relation_columns(t, d)
            key, entry = relation_signature(cols, e)
            if any(equivalent(entry, old, e) for old in families[key]):
                continue
            families[key].append(entry)
            result.append(t)
    return result


def masks(s, d):
    out = [0]
    for i in range(d):
        col = sum(((x >> i) & 1) << j for j,x in enumerate(s))
        out += [u ^ col for u in out]
    total = (1 << len(s))-1
    return out + [u ^ total for u in out]


def aggregate(s, d):
    code = masks(s, d)
    # Both the zero sets and the negative sets run through the code.
    hist = [[0]*(i+1) for i in range(len(s)+1)]
    for u in code:
        row = hist[u.bit_count()]
        for v in code:
            row[(u & v).bit_count()] += 1
    return tuple(map(tuple, hist))


def rank_size_counts(s, d):
    """Exact coefficients for all q, indexed by subset size and binary rank."""
    cols = [x | (1 << d) for x in s]
    counts = Counter()
    for k in range(len(cols)+1):
        for subset in combinations(cols, k):
            pivots = {}
            for v in subset:
                while v:
                    j = v.bit_length() - 1
                    if j not in pivots:
                        pivots[j] = v
                        break
                    v ^= pivots[j]
            counts[k, len(pivots)] += 1
    assert sum(counts.values()) == 1 << len(cols)
    return counts


def check_tie(s, t, d):
    """Check the exceptional A tie using integer coefficients, not one q."""
    s, t = sorted((s, t))
    frame = (0, 1, 2, 4, 8, 16, 32, 64)
    assert d == 7
    assert s == frame + (3, 5, 10, 60, 92)
    assert t == frame + (3, 5, 24, 40, 86)
    delta = rank_size_counts(s, d)
    delta.subtract(rank_size_counts(t, d))
    signed = {pair: c for pair, c in delta.items() if c}
    assert signed == {(8, 5): 1, (8, 6): -7, (8, 7): 14, (8, 8): -8}
    print("TIE", s, t, "rank-size difference", signed)
    print("rank five separates by (q-1)^8 for every odd prime q")

def test_profile(reps, d):
    # Weight enumerator is row n of A, so need only compute the other
    # rows within equal-weight buckets. Rank sums refine the remaining ties.
    weights = defaultdict(list)
    for s in reps:
        weights[tuple(sorted(x.bit_count() for x in masks(s, d)))].append(s)
    ties = 0
    for w in weights.values():
        if len(w) < 2:
            continue
        profiles = defaultdict(list)
        for s in w:
            profiles[aggregate(s,d)].append(s)
        for p in profiles.values():
            if len(p) < 2:
                continue
            ties += len(p)*(len(p)-1)//2
            for s, t in combinations(p, 2):
                check_tie(s, t, d)

    return ties


def run():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    started = monotonic()
    totals = pairs = 0
    for d in range(13):
        frame = (0,) + tuple(1 << i for i in range(d))
        reps = [frame]
        nmax = min(1 << d, 15 if d <= 4 else 14 if d == 5 else 13)
        row = []
        for n in range(d+1, nmax+1):
            if n > d+1:
                reps = extend(reps, d, n)
            tied = test_profile(reps, d)
            # All ties are checked as signed integer polynomials.

            totals += len(reps)
            pairs += tied
            row.append((n, len(reps), tied))
        print("dimension", d, "(size, orbits, pairs tied on A)", row,
              "seconds", round(monotonic()-started, 2), flush=True)
    print("TOTAL", totals, "ties", pairs)
    assert (totals, pairs) == (1123, 1)
    print("PASS")


if __name__ == "__main__":
    run()
