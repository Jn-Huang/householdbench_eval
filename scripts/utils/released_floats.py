"""Read decimal text as the released data were read, on any platform.

pandas' default CSV parser keeps the first 17 digits of a number, adds them up with
`number = number * 10 + digit` and scales the result by a power of ten. The released data
were built on ARM64, where compilers fuse the multiplication and the addition, so each
step rounds once. On x86-64 each step rounds twice, and a 17-digit value can come out one
unit in the last place away. Once rounded for a prompt, that turned 5.10% into 5.11%.

Exact parsing (`float_precision="round_trip"`) does not reproduce the released prompts
either: pandas reads 9.084999999999999 as 9.085 on every platform, and the released
prompt shows 9.09%, not 9.08%.
"""

from __future__ import annotations

import re

MAX_DIGITS = 17
NUMBER = re.compile(r"([+-]?)(\d*)\.?(\d*)(?:[eE]([+-]?\d+))?")


def released_float(text: str) -> float:
    """Convert one CSV field, for use as a `read_csv` converter.

    An empty field is missing, as the pipeline writes it; `NA` and other text is an error.
    """
    if not text:
        return float("nan")
    if len(text) < 16 and "e" not in text.lower():  # at most 15 digits: every parser is exact
        return float(text)
    match = NUMBER.fullmatch(text)
    if match is None or not (match[2] or match[3]):
        return float(text)  # infinity, or an error for text that is not a number
    sign, whole, fraction, exponent = match.groups()
    digits = (whole + fraction)[:MAX_DIGITS]
    # Python rounds an integer to the nearest double once, like a fused multiply-add.
    # Sixteen digits need one rounding; the seventeenth is added to the rounded value.
    number = float(int(digits[:16]))
    if len(digits) == MAX_DIGITS:
        number = float(int(number) * 10 + int(digits[16]))
    power = int(exponent or 0) + len(whole) - len(digits)
    if power > 0:
        number *= float(f"1e{power}")
    else:
        if power < -308:  # 1e308 is the largest power of ten a double holds
            number /= float(f"1e{-308 - power}")
            power = -308
        number /= float(f"1e{-power}")
    return -number if sign == "-" else number
