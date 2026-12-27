import itertools
import random

import main


def brute(U, masks):
    full = (1 << U) - 1
    for r in range(len(masks) + 1):
        for combo in itertools.combinations(masks, r):
            u = 0
            for m in combo:
                u |= m
            if u == full:
                return r
    return -1


def test_sample():
    data = b"2\n5 4\n3 0 1 2\n2 2 3\n2 3 4\n3 0 2 4\n4 3\n2 0 1\n2 1 2\n1 0\n"
    assert main.solve(data) == "2\n-1\n"


def test_edges():
    assert main.solve(b"1\n1 1\n1 0\n") == "1\n"
    assert main.solve(b"1\n1 1\n0\n") == "-1\n"
    assert main.solve(b"1\n3 1\n3 0 1 2\n") == "1\n"
    assert main.solve(b"1\n3 3\n1 0\n1 1\n1 2\n") == "3\n"


def test_random_vs_brute():
    rng = random.Random(42)
    for _ in range(300):
        U = rng.randint(1, 12)
        M = rng.randint(1, 14)
        masks = []
        lines = []
        for _ in range(M):
            elems = [e for e in range(U) if rng.random() < 0.35]
            m = 0
            for e in elems:
                m |= 1 << e
            masks.append(m)
            lines.append(str(len(elems)) + "".join(f" {e}" for e in elems))
        data = (f"1\n{U} {M}\n" + "\n".join(lines) + "\n").encode()
        got = int(main.solve(data))
        want = brute(U, masks)
        assert got == want, (U, masks, got, want)


if __name__ == "__main__":
    test_sample()
    test_edges()
    test_random_vs_brute()
    print("all tests passed")
