"""Shared text matching for the evaluation scripts."""
import re


def norm(text: str) -> str:
    return " ".join(str(text).lower().replace("’", "'").split())


def has_term(text: str, term: str) -> bool:
    """True if any "|"-separated alternative of term appears in text.
    Numbers must match whole, so "0.8" does not match inside "10.8"."""
    text = norm(text)
    for alt in term.split("|"):
        alt = norm(alt)
        if re.fullmatch(r"[\d.,]+", alt):
            if re.search(rf"(?<![\d.,]){re.escape(alt)}(?![\d])", text):
                return True
        elif alt in text:
            return True
    return False
