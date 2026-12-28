"""Exact design checks for two proposed experiments. No inference or data access."""
from fractions import Fraction
from itertools import product


def echo_value(observe):
    # Each four-bit world has the same weight. Within each information set
    # accumulate the utility of the two buttons, then choose its best button.
    groups = {}
    for draft, truth, echo, key in product(range(2), repeat=4):
        message = draft ^ key if echo else truth
        info = observe(key, message, draft, echo)
        totals = groups.setdefault(info, [0, 0])
        totals[0] += int(message == truth)
        totals[1] += Fraction(3, 4)
    return Fraction(sum(max(totals) for totals in groups.values()), 16)


def review_gain(wrong_a, wrong_b):
    return max(wrong_a, wrong_b) - Fraction(wrong_a + wrong_b, 2)


if __name__ == "__main__":
    for name, observe, expected in (
        ("transcript", lambda k, m, d, e: (k, m), Fraction(3, 4)),
        ("draft known", lambda k, m, d, e: (k, m, d), Fraction(13, 16)),
        ("source logged", lambda k, m, d, e: (k, m, e), Fraction(7, 8)),
    ):
        value = echo_value(observe)
        assert value == expected
        print(name, value, float(value))
    for a, b in product(range(2), repeat=2):
        assert review_gain(a, b) == Fraction(int(a != b), 2)
    print("review gain over a fair draw is at most half the discordant fraction")
