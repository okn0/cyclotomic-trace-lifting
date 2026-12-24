"""Reproduce the all-prime comparison on fourteen signs.

Run with python -B verify_integral_separation.py. Only the Python standard
library is needed. Both methods below count actual finite sets. Neither
one uses a hash test for equality of the mathematical data.
"""
from collections import Counter
from itertools import combinations
from math import comb

D = 6
H = range(1 << D)
N = 14
BASIS = (1, 2, 4, 8, 16, 32)
INPUTS = (BASIS + (60, 38, 45, 11, 23, 49, 12, 48),
          BASIS + (50, 6, 31, 60, 23, 5, 48, 49))


def require(test, message):
    if not test:
        raise AssertionError(message)


def table(points):
    # Dimension data from signs on individual coordinates.
    plus = [sum(1 << i for i, x in enumerate(points)
                if (x & h).bit_count() % 2 == 0) for h in H]
    A = Counter((x.bit_count(), (x & ~y).bit_count())
                for x in plus for y in plus)
    B = Counter()
    I = Counter()
    for T in range(1 << N):
        fixed = sum((T & ~w) == 0 for w in plus)
        inv = sum((T & w) == 0 for w in plus)
        rank = D - (fixed.bit_length() - 1)
        require(fixed == (1 << (D - rank)), "stabilizer")
        require(inv in {0, fixed}, "inverting coset")
        B[rank, T.bit_count()] += 1
        if inv:
            I[rank, T.bit_count()] += 1
    return A, B, I


def gf2_rank(values):
    pivots = {}
    for value in values:
        x = value
        while x:
            idx = x.bit_length()
            if idx not in pivots:
                pivots[idx] = x
                break
            x ^= pivots[idx]
    return len(pivots)


def independent_table(points):
    # Alternative enumeration. Compute A via a transform of a point measure.
    walsh = [int(x in points) for x in H]
    for i in range(D):
        for x in H:
            if x >> i & 1:
                continue
            y = x ^ (1 << i)
            walsh[x], walsh[y] = walsh[x] + walsh[y], walsh[x] - walsh[y]
    weights = [(N - a) // 2 for a in walsh]
    A = Counter((N - weights[h], (weights[g] + weights[h ^ g] - weights[h]) // 2)
                for h in H for g in H)
    B = Counter()
    I = Counter()
    for k in range(N + 1):
        for T in combinations(points, k):
            rank = gf2_rank(T)
            B[rank, k] += 1
            if gf2_rank((x | 1 << D for x in T)) == rank:
                I[rank, k] += 1
    return A, B, I


def orbit_count(counter, q):
    out = Counter()
    for (rank, k), c in counter.items():
        w = c * (q - 1)**k
        require(w % (1 << rank) == 0, "orbit size")
        out[D - rank] += w >> rank
    return out


def stable_test(B, I, q, m):
    # For an odd order m all nonzero orbits have length m.
    # For an even order m the invertible ones have length m/2.
    total = orbit_count(B, q)
    inv = orbit_count(I, q)
    counts = {}
    for r in range(D + 1):
        z = int(r == D)
        a = total[r] - z + (inv[r] - z if m % 2 == 0 else 0)
        require(a % m == 0, "cycle size")
        counts[r] = z + a // m
    return sum(c * (1 + 3 * (1 << r) + (1 << (2 * r)))
               for r, c in counts.items())


def main():
    answers = []
    for i, S in enumerate(INPUTS):
        require(len(set(S)) == len(S) == N and gf2_rank(S) == D,
                "point configuration")
        result = table(S)
        require(result == independent_table(S), "two enumeration methods")
        A, B, I = result
        require(sum(A.values()) == 4096 and sum(B.values()) == 16384, "totals")
        require(sum(I.values()) < 16384, "no global inversion")
        for k in range(N + 1):
            require(sum(B[j, k] for j in range(D + 1)) == comb(N, k), "sizes")
        print("Set", i + 1, "verified", len(A), "sign cells,", len(B),
              "rank cells,", sum(I.values()), "invertible supports")
        answers.append(result)
    (A, B, I), (other_A, other_B, other_I) = answers
    require(A == other_A and B == other_B, "equality of the two ordinary tables")
    delta = {key: I[key] - other_I[key] for key in I.keys() | other_I.keys()
             if I[key] != other_I[key]}
    require(delta == {(4, 7): 1, (5, 7): -6, (6, 7): 8}, "inversion table")
    print("Exact inversion table difference", sorted(delta.items()))
    for q in (3, 5, 7, 11, 13, 17, 23, 31, 47):
        m = next(j for j in range(1, q) if pow(2, j, q) == 1)
        u, v = (orbit_count(c, q) for c in (I, other_I))
        gr = [sum(comb(r, j) * (u[r] - v[r]) for r in range(D + 1))
              for j in range(D + 1)]
        z = (q - 1)**7 // 16
        require(gr == [0, -z, z, 0, 0, 0, 0], "graded fixed points")
        a, b = [stable_test(B, c, q, m) for c in (I, other_I)]
        require((a - b) * m == (0 if m % 2 else 6 * z), "2-rank test")
        print("q", q, "ord", m, "TC rank test", a, b, "difference", a - b,
              "graded discrepancy", gr[2])
    print("PASS")


if __name__ == "__main__":
    main()
