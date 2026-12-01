"""Conservative format check and explicitly heuristic final-number extraction."""
import re
from decimal import Decimal
NUMBER = r'[-+]?(?:\d[\d,]*\.?\d*|\.\d+)'

def numeric(text):
    try:
        return Decimal(text.replace(',', '').strip())
    except Exception:
        return None

def assess(text, gold, truncated=False):
    clean = text.strip()
    strict = re.fullmatch(NUMBER, clean) is not None
    boxed = re.findall(r'\\boxed\{\s*(' + NUMBER + r')\s*\}', clean)
    numbers = re.findall(NUMBER, clean)
    guess = clean if strict else boxed[-1] if boxed else numbers[-1] if numbers else None
    return dict(answer_only=strict, extracted=guess,
                extraction='strict_numeric' if strict else 'boxed' if boxed else 'last_number_heuristic',
                correct=not truncated and guess is not None and numeric(guess)==numeric(gold),
                truncated=truncated)
