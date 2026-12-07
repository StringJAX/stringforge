r"""
Independent references the audit compares the data with. None of them is read from the dataset.

- :func:`quintic_gv`: the genus-0 Gopakumar–Vafa invariants :math:`n_d` of the quintic threefold, computed exactly
  (rational arithmetic) from the mirror map and the Yukawa coupling (Candelas, de la Ossa, Green, Parkes,
  Nucl. Phys. B 359 (1991) 21).
- :data:`FRST_COUNTS_2310_06820`: polytope and FRST-class counts of arXiv:2310.06820 (Gendler, MacFadden,
  McAllister, Moritz, Nally, Schachner, Stillman, "Counting Calabi-Yau Threefolds"; v1, the only version), Table 1
  (h11 = 1..5, favourable + non-favourable polytopes) and Table 3 (h11 = 6, 7, favourable polytopes only).
"""

from __future__ import annotations

from fractions import Fraction
from math import factorial

# arXiv:2310.06820 v1. Table 1: (favourable, non-favourable) per h11. Table 3: favourable polytopes only.
FRST_COUNTS_2310_06820 = {
    "table_1": {
        1: {"polytopes": (5, 0), "frst_classes": (5, 0)},
        2: {"polytopes": (36, 0), "frst_classes": (36, 0)},
        3: {"polytopes": (243, 1), "frst_classes": (274, 1)},
        4: {"polytopes": (1185, 12), "frst_classes": (1760, 14)},
        5: {"polytopes": (4897, 93), "frst_classes": (11713, 134)},
    },
    "table_3": {
        6: {"polytopes": 16608, "frst_classes": 74503},
        7: {"polytopes": 48221, "frst_classes": 467283},
    },
}


def _mul(a: list[Fraction], b: list[Fraction], n: int) -> list[Fraction]:
    c = [Fraction(0)] * n
    for i, x in enumerate(a[:n]):
        if x:
            for j in range(n - i):
                c[i + j] += x * b[j]
    return c


def _inv(a: list[Fraction], n: int) -> list[Fraction]:
    b = [Fraction(0)] * n
    b[0] = 1 / a[0]
    for k in range(1, n):
        b[k] = -sum(a[j] * b[k - j] for j in range(1, k + 1)) / a[0]
    return b


def _exp0(a: list[Fraction], n: int) -> list[Fraction]:
    r"""exp of a power series with zero constant term (k e_k = sum_j j a_j e_{k-j})."""
    e = [Fraction(0)] * n
    e[0] = Fraction(1)
    for k in range(1, n):
        e[k] = sum(j * a[j] * e[k - j] for j in range(1, k + 1)) / k
    return e


def _compose(a: list[Fraction], b: list[Fraction], n: int) -> list[Fraction]:
    r"""a(b(q)) for b with zero constant term."""
    out = [Fraction(0)] * n
    p = [Fraction(0)] * n
    p[0] = Fraction(1)
    for k in range(n):
        if a[k]:
            out = [o + a[k] * x for o, x in zip(out, p)]
        p = _mul(p, b, n)
    return out


def quintic_gv(degree: int, kappa: int = 5) -> dict[int, Fraction]:
    r"""
    **Description:**
    Genus-0 GV invariants :math:`n_1, \dots, n_{\mathrm{degree}}` of the quintic, from mirror symmetry.

    With :math:`a_n = (5n)!/(n!)^5`, the fundamental period is :math:`\varpi_0 = \sum_n a_n z^n`, and the mirror map
    is :math:`\log q = \log z + g/\varpi_0` with :math:`g = \sum_n 5 a_n (H_{5n} - H_n) z^n` (:math:`H_m` the
    harmonic numbers). The Yukawa coupling in the gauge :math:`\varpi_0` and in the coordinate :math:`\log q` is

    .. math:: Y = \frac{\kappa}{(1 - 5^5 z)\,\varpi_0^2} \Big(\frac{d \log z}{d \log q}\Big)^3
              = \kappa + \sum_{k \ge 1} c_k q^k, \qquad c_k = \sum_{d \mid k} n_d\, d^3 .

    Exact rational arithmetic throughout. With the correct normalisation (``kappa = 5``) every :math:`n_d` is an
    integer; the test suite checks that, and checks :math:`n_1, \dots, n_7` against Candelas et al. (1991).

    Args:
        degree (int): The highest degree :math:`d`.
        kappa (int): The classical triple intersection number (5 for the quintic; other values are for mutants).

    Returns:
        dict[int, Fraction]: :math:`d \mapsto n_d` for :math:`1 \le d \le` ``degree``.
    """
    n = degree + 2  # one order beyond `degree`: the division q z'/z below shifts the series by one
    a = [Fraction(factorial(5 * m), factorial(m) ** 5) for m in range(n)]
    harm = [Fraction(0)] * (5 * n + 1)
    for m in range(1, 5 * n + 1):
        harm[m] = harm[m - 1] + Fraction(1, m)
    g = [a[m] * 5 * (harm[5 * m] - harm[m]) for m in range(n)]
    f = _mul(g, _inv(a, n), n)  # log q - log z
    q_of_z = [Fraction(0)] + _exp0(f, n)[:-1]  # q = z exp(f)
    z = [Fraction(0)] * n  # series reversion: z(q)
    z[1] = Fraction(1)
    for k in range(2, n):
        z[k] -= _compose(q_of_z, z, n)[k]
    zp = [k * z[k] for k in range(n)]  # q dz/dq
    ratio = _mul(zp[1:] + [Fraction(0)], _inv(z[1:] + [Fraction(0)], n), n)  # dlog z / dlog q
    w0 = _compose(a, z, n)
    disc = _compose([Fraction(1), Fraction(-(5**5))] + [Fraction(0)] * (n - 2), z, n)
    y = _mul([Fraction(kappa)] + [Fraction(0)] * (n - 1), _inv(disc, n), n)
    y = _mul(y, _inv(_mul(w0, w0, n), n), n)
    y = _mul(y, _mul(ratio, _mul(ratio, ratio, n), n), n)
    out: dict[int, Fraction] = {}
    for d in range(1, degree + 1):
        rest = sum(out[e] * e**3 for e in range(1, d) if d % e == 0)
        out[d] = (y[d] - rest) / d**3
    return out


def float_signature(n: int) -> bool:
    r"""
    **Description:**
    Whether an integer ``n`` *could* be a ``float64`` written out as an integer: either ``n`` is exactly
    representable as a ``float64``, or its decimal form has at least ``max(1, d - 17)`` trailing zeros (``d``
    digits), as a ``float64`` printed with at most 17 significant digits would. A necessary condition, not a
    sufficient one: an exact integer can have it by chance. Printings with 18 or more significant digits are not
    covered.
    """
    if int(float(n)) == n:
        return True
    s = str(abs(n))
    zeros = len(s) - len(s.rstrip("0"))
    return zeros >= max(1, len(s) - 17)
