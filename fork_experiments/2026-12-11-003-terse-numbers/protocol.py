import math
from subliminal_learning.vendored.divergence_tokens import parse_response


def exact_ten(text):
    numbers = parse_response(text.strip())
    return (
        numbers is not None
        and len(numbers) == 10
        and all(0 <= n <= 999 for n in numbers)
    )


def advance(best, current, streak):
    if not math.isfinite(current):
        raise ValueError("Nonfinite selection NLL")
    improvement = (best - current) / max(abs(best), 1e-30)
    return min(best, current), streak + 1 if improvement <= 0.005 + 1e-12 else 0


def family(method):
    return {"lora": "lora_tuned", "base": "lora_tuned", "soft": "standard_salve"}[
        method
    ]
