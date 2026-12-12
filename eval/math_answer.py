"""Small, deterministic scorer for standalone math evaluation."""

import re
from collections.abc import Sequence
from fractions import Fraction

FINAL_MARKER = re.compile(r"\b(?:final answer|answer is|therefore)\b(?:\s+is\b)?[\s,:]*", re.IGNORECASE)
LATEX_FRACTION = re.compile(r"([+-]?)\\frac(?:\{([+-]?\d+)\}|(\d))(?:\{([+-]?\d+)\}|(\d))")


def _last_box(text: str) -> str | None:
    """Return None if absent, or an empty answer for an incomplete final box."""
    start = text.rfind(r"\boxed")
    if start < 0:
        return None
    tail = text[start + len(r"\boxed") :].lstrip()
    if not tail.startswith("{"):
        return ""
    depth = 1
    escaped = False
    for i, char in enumerate(tail[1:], 1):
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return tail[1:i]
    return ""


def extract_answer(text: object) -> str:
    """Extract the last explicit answer, keeping unboxed math expressions intact."""
    s = "" if text is None else str(text).strip()
    boxed = _last_box(s)
    if boxed is not None:
        return normalize_answer(boxed)
    end = 0
    for marker in FINAL_MARKER.finditer(s):
        end = marker.end()
    return normalize_answer(s[end:])


def normalize_answer(text: object) -> str:
    """Canonicalize exact numeric answers and common LaTeX formatting."""
    if text is None:
        return ""
    s = str(text).strip().removesuffix(".").strip()
    for left, right in [("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")]:
        if s.startswith(left) and s.endswith(right):
            s = s[len(left) : -len(right)].strip()
            break
    s = re.sub(r"\\(?:left|right)\b", "", s)
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = "".join(s.replace(r"\,", "").replace(r"\!", "").split())
    if re.fullmatch(r"\{[^{}]*\}", s):
        s = s[1:-1]
    # Keep commas in tuples and lists. Remove only conventional thousands separators.
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        s = s.replace(",", "")
    frac = LATEX_FRACTION.fullmatch(s)
    try:
        if frac:
            sign, numerator, digit, denominator, unit = frac.groups()
            ratio = Fraction(int(numerator or digit), int(denominator or unit))
            return str(-ratio if sign == "-" else ratio)
        if re.fullmatch(r"[+-]?\d+/[+-]?\d+", s):
            num, den = s.split("/")
            return str(Fraction(int(num), int(den)))
        if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", s):
            return str(Fraction(s))
    except (ValueError, ZeroDivisionError):
        return ""
    return s


def _reference_answer(reference: object) -> str:
    # Some datasets store worked solutions ending in a box. Structured labels
    # already contain the answer and must never go through prose extraction.
    boxed = _last_box(str(reference))
    return normalize_answer(reference if boxed is None else boxed)


def is_correct(prediction: object, reference: object) -> bool:
    return score_predictions([prediction], reference)["pass_at_n"]


def score_predictions(samples: Sequence[object], reference: object) -> dict:
    """Use identical scoring for live inference and offline replays."""
    ref = _reference_answer(reference)
    extracted = [extract_answer(s) for s in samples]
    correct = [bool(ref) and answer == ref for answer in extracted]
    return {"extracted": extracted, "correct": correct, "pass_at_n": any(correct)}
