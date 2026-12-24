"""Two 14-point sets with the same additive data, and local coordinate tests.

Use Python 3.10 or later, with assertions enabled, e.g.
    python -B verify_trace_criterion.py
No external modules or random choices. The origin and standard basis are shared.
"""

from collections import Counter
from fractions import Fraction
from itertools import product
from math import prod

D = 6
FRAME = (0, 1, 2, 4, 8, 16, 32)
DATA = (FRAME + (12, 13, 60, 19, 21, 63, 30),
        FRAME + (7, 22, 36, 28, 34, 41, 50))


def span_rank(vectors):
    span = {0}
    rank = 0
    for x in vectors:
        if x not in span:
            span |= {x ^ y for y in span}
            rank += 1
    assert len(span) == 1 << rank
    return rank


def orbit_data(cols):
    m = len(cols)
    sizes = Counter()
    for subset in range(1 << m):
        r = span_rank(x for i, x in enumerate(cols) if (subset >> i) & 1)
        sizes[subset.bit_count(), r] += 1
    vectors = Counter()
    for (k, r), count in sizes.items():
        vectors[r] += count * 2**k
    assert sum(vectors.values()) == 3**m
    assert all(v % (1 << r) == 0 for r, v in vectors.items())
    return {D+1-r: v >> r for r, v in vectors.items()}, sizes


def rows_and_flags(cols):
    masks = [frozenset(x for x in cols if (x & h).bit_count() % 2)
             for h in range(1 << (D+1))]
    assert len(set(masks)) == len(masks)
    counts, rows = Counter(), Counter()
    for neg in masks:
        dim = len(cols) - len(neg)
        row = Counter(len(other - neg) for other in masks)
        rows[dim, tuple(sorted(row.items()))] += 1
        for w, mult in row.items():
            counts[dim, w] += mult
    assert sum(counts.values()) == len(masks)**2
    assert all(counts[i, j] == counts[i, i-j] for i, j in counts)
    assert sum(m * 3**(i-j) for (i,j),m in counts.items()) % len(masks) == 0
    flags = Counter(tuple(sum(x in a for a in masks if len(a) == k)
                          for k in (3, 4)) for x in cols)
    return counts, rows, flags


def check():
    pair = []
    for s in DATA:
        assert len(set(s)) == len(s) == 14
        cols = [x+(1 << D) for x in s]
        assert span_rank(cols) == D+1
        b, full = orbit_data(cols)
        a, rows, flags = rows_and_flags(cols)
        cl = sum(t*2**i for i, t in b.items())
        assert (1 << (D+1))*cl == sum(m*3**(i-j) for (i,j),m in a.items())
        pair.append((a, b, rows, flags, full))
    (a, b, rows, flags, full), (aa, bb, rr, ff, ff2) = pair
    assert a == aa and b == bb
    assert rows != rr and flags != ff
    assert full == ff2
    assert all(sum(m for u, m in flags.items() if u[i] == v) ==
               sum(m for u, m in ff.items() if u[i] == v)
               for i in (0,1) for v in range(15))
    print("A[i,j]")
    for i in sorted(set(i for i, j in a)):
        print(i, {j:a[i,j] for j in range(i+1) if a[i,j]})
    print("B", dict(sorted(b.items())))
    print("Rank-size enumerators equal", full == ff2)
    print("classes", cl)
    print("different rows", sorted((rows-rr).items())[:1],
          sorted((rr-rows).items())[:1])
    print("joint incidences for sizes three and four")
    print(dict(sorted(flags.items())), dict(sorted(ff.items())))
    return a, b



def gaussian(p, a, c):
    if c < 0 or c > a:
        return 0
    return (prod(p**a - p**i for i in range(c)) //
            prod(p**c - p**i for i in range(c)))


def mark_matrix(p, n):
    return [[sum(gaussian(p, a, c) * p**(r*c) for c in range(a+1))
             for r in range(n+1)] for a in range(n+1)]


def transpose(a):
    return [list(row) for row in zip(*a)]


def matrix_product(a, b):
    rows = transpose(b)
    return [[sum(t * u for t,u in zip(x,y)) for y in rows] for x in a]


def inverse(a):
    n = len(a)
    aug = [[Fraction(x) for x in a[i]] +
           [Fraction(j == i) for j in range(n)] for i in range(n)]
    for i in range(n):
        k = next(j for j in range(i,n) if aug[j][i])
        aug[i], aug[k] = aug[k], aug[i]
        aug[i] = [x / aug[i][i] for x in aug[i]]
        for j in range(n):
            if j != i:
                aug[j] = [x - aug[j][i]*y for x,y in zip(aug[j],aug[i])]
    assert all(aug[i][j] == (i == j) for i,j in product(range(n), repeat=2))
    return [row[n:] for row in aug]


def check_moments(a, b):
    n = max(i for i, j in a)
    for q in (3, 5, 7, 11):
        series = mark_matrix(q, n)
        inv = inverse(series)
        for delta in (0, 1):
            masses = [[Fraction(a[i+j, j] * q**(i*delta), 1 << (D+1))
                       for j in range(n+1)] for i in range(n+1)]
            marks = matrix_product(matrix_product(series, masses), transpose(series))
            assert all(x.denominator == 1 for row in marks for x in row)
            recovered = matrix_product(matrix_product(inv, marks), transpose(inv))
            assert masses == recovered
            assert sum(recovered[i][j] / q**(delta*i)
                       for i,j in product(range(n+1), repeat=2)) == 1 << (D+1)
    series = mark_matrix(2,D+1)
    inv = inverse(series)
    for delta in (0,1):
        masses = [[b[i] * 2**(delta*i)] for i in range(D+2)]
        assert matrix_product(inv,matrix_product(series,masses)) == masses
    print("Test-module interpolation verified for 2, 3, 5, 7, 11")


def check_lines(q, r):
    lines = [(0,)*i + (1,) + t for i in range(r)
             for t in product(range(q), repeat=r-1-i)]
    assert len(lines) == (q**r-1)//(q-1)
    rows = [[sum(t*u for t,u in zip(x,y)) % q for y in lines] for x in lines]
    assert all(sum(x != 0 for x in a) == q**(r-1) for a in rows)
    def ratios(a,b):
        return Counter((x*pow(y,-1,q))%q for x,y in zip(a,b) if x and y)
    for i,a in enumerate(rows):
        for j in range(i):
            vals = ratios(a, rows[j])
            assert all(vals[x] == q**(r-2) for x in range(1,q))
            assert all(vals[x]+vals[q-x] == 2*q**(r-2)
                       for x in range(1,(q+1)//2))
    print("Scalar matrix",q,r,"size",len(lines),"verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so that assertions are checked.")
    check_moments(*check())
    for q, r in ((3,4), (5,3), (7,3), (11,2), (13,2), (17,2)):
        check_lines(q, r)
    print("PASS")
