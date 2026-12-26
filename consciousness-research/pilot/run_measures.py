"""Shared measures."""


def lz76(s):
    """Lempel-Ziv 1976 complexity (number of phrases) of a string."""
    i, c, n = 0, 0, len(s)
    while i < n:
        k = 1
        while i + k <= n and s[i:i + k] in s[:i + k - 1]:
            k += 1
        c += 1
        i += k
    return c
