"""Verify an explicit pair of ternary modules for an elementary abelian 2-group.

The two strings encode permutations of 0,...,15 in hexadecimal. The mask
specifies g(0),...,g(15) with g(0) in the low bit. All computations are exact.
Run python -B verify_all_prime_pair.py. No external packages are needed.
"""

from collections import Counter

INPUTS = (("07b42168c395dfea", 0x916C), ("079431beda2f86c5", 0x58BC))


def members(mask):
    while mask:
        lowest = mask & (-mask)
        yield lowest.bit_length()-1
        mask ^= lowest


def support(data):
    table, g = data
    pi = [int(x, 16) for x in table]
    assert sorted(pi) == list(range(16)) and pi[0] == 0 and not g & 1
    bits = [((x & pi[y]).bit_count() + (g >> y)) % 2
            for y in range(16) for x in range(16)]
    return sum(b << i for i, b in enumerate(bits))


def parallel_classes(d):
    """List affine flats grouped by parallelism in binary dimension d.

    Cosets in one family are listed in the order of a linear quotient.
    A direction either stays in the bottom hyperplane or intersects both
    halves. In the second case the offset between the halves is a coset.
    """
    if d == 0:
        yield 0, [1]
        return
    shift = 1 << (d-1)
    for k, family in parallel_classes(d-1):
        top = [u << shift for u in family]
        yield k, family + top
        for offset in range(len(family)):
            yield k+1, [u | top[i ^ offset] for i, u in enumerate(family)]


def flat_data(a, b):
    hist = [[0]*(2**k+1) for k in range(9)]
    alt = [[0]*(2**k+1) for k in range(9)]
    dir_a, dir_b = [0]*256, [0]*256
    for k, family in parallel_classes(8):
        assert len(family) == 2**(8-k) and family[0] & 1
        ha, hb = hist[k], alt[k]
        na, nb = (ha[8], hb[8]) if k == 3 else (0, 0)
        for flat in family:
            ha[(a & flat).bit_count()] += 1
            hb[(b & flat).bit_count()] += 1
        if k == 3:
            for v in members(family[0]):
                dir_a[v] += ha[8] - na
                dir_b[v] += hb[8] - nb
    assert hist == alt
    assert dir_a[0] == dir_b[0] == hist[3][8]
    for k, row in enumerate(hist):
        total = 2**(8-k)
        for i in range(k):
            total = total * (2**(8-i)-1) // (2**(i+1)-1)
        assert sum(row) == total
        assert sum(i*c for i, c in enumerate(row)) * 256 == total * (1<<k) * 120
        print(f"dimension {k} count {total}", {i:c for i, c in enumerate(row) if c})
    directions = [Counter(d[1:]) for d in (dir_a, dir_b)]
    assert directions[0] != directions[1]
    for i, t in enumerate(directions):
        assert sum(t.values()) == 255 and sum(k*v for k,v in t.items()) == 7*hist[3][8]
        print("directions", i+1, dict(sorted(t.items())))
    return hist


def gaussian(n, k):
    a = b = 1
    for i in range(k):
        a *= (1 << (n-i))-1
        b *= (1 << (i+1))-1
    return a//b


def orbits(hist):
    exact = []
    for k in range(9):
        u = sum(m*(3**i-1) for i, m in enumerate(hist[k]))
        u -= sum(t * gaussian(8-i, k-i) for i, t in enumerate(exact))
        assert u >= 0 and u % (1 << (k+1)) == 0
        exact.append(u)
    assert 1+sum(exact) == 3**120
    result = {8-i: t >> (i+1) for i, t in enumerate(exact)}
    result[9] = 1
    print("2-local number of orbits by stabilizer rank", result)
    return result


def eigendata(a):
    rows = Counter()
    masks = []
    for h in range(512):
        masks.append(sum(1 << x for x in members(a)
                         if (h & (x+256)).bit_count() % 2))
    assert masks[0] == 0 and masks[256] == a and len(set(masks)) == 512
    for h in range(512):
        fixed = a ^ masks[h]
        distribution = Counter((fixed & t).bit_count() for t in masks)
        rows[(fixed.bit_count(), tuple(sorted(distribution.items())))] += 1
    return rows


def verify():
    a, b = map(support, INPUTS)
    assert a.bit_count() == b.bit_count() == 120 and a != b
    rows = eigendata(a)
    assert rows == eigendata(b)
    print("3-local vector counts (fixed dimension, negative multiplicities)")
    for key, m in sorted(rows.items()):
        print(m, key)
    counts = orbits(flat_data(a, b))
    c2 = sum(t * (1 << i) for i, t in counts.items())
    c3 = sum(m * sum(v * 3**(n-i) for i, v in dist)
             for (n, dist), m in rows.items())
    assert c3 == 512 * c2
    print("conjugacy classes", c2)
    print("PASS")


if __name__ == "__main__":
    verify()
