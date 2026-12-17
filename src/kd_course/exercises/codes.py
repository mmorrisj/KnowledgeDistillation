"""Completion codes: a short string that says which of a module's exercises passed.

A notebook prints the code; the student pastes it into the course site, which records it.
The code is not a secret and proves nothing: like quiz answers, it is the student's own
report. The check characters only catch typing and copying mistakes.

This file imports nothing heavy, so the course server can use it without PyTorch.
"""

from __future__ import annotations

import hashlib

# Each module's exercises, in the order their notebook presents them. A code stores one
# bit per exercise in this order, so only ever add new exercises to the END of a list.
MODULES: dict[str, list[str]] = {
    "01-foundations": [
        "count_parameters",
        "weights_gb",
        "api_cost_per_1k",
        "break_even_requests_per_day",
    ],
    "02-baselines": ["accuracy", "macro_f1", "gap_closed", "bootstrap_interval"],
    "03-white-box": ["soften", "kl_divergence", "kd_loss"],
    "04-black-box": ["usable_labels", "dedupe", "round_trip_filter"],
    "05-lora": ["lora_forward", "merged_weight", "lora_parameter_count"],
    "06-generative": ["top_k_targets", "masked_mean", "token_f1"],
    "07-serve": ["quantize", "p95", "cascade"],
    "08-vision": ["patch_grid", "class_prompts", "zero_shot_probabilities"],
    "09-embeddings": [
        "normalize_rows",
        "similarity_matching_loss",
        "top_neighbours",
        "precision_at_k",
    ],
}

# Letters and digits that are hard to confuse: no I, L, O or U.
_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_LOOKALIKES = str.maketrans({"O": "0", "I": "1", "L": "1"})
_CHECK_LENGTH = 4


class InvalidCode(ValueError):
    """The text is not a completion code this course produced."""


def _to_text(number: int) -> str:
    digits = ""
    while True:
        number, remainder = divmod(number, 32)
        digits = _ALPHABET[remainder] + digits
        if number == 0:
            return digits


def _check(module_number: str, mask_text: str) -> str:
    digest = hashlib.sha256(f"kd-course:{module_number}:{mask_text}".encode()).digest()
    return "".join(_ALPHABET[byte % 32] for byte in digest[:_CHECK_LENGTH])


def encode(module: str, passed: dict[str, bool]) -> str:
    """The code for one module, such as `KD03-7-X2PM`.

    `passed` maps each of the module's exercise names to whether its check passed.
    Names left out count as not passed.
    """
    if module not in MODULES:
        raise ValueError(f"'{module}' is not a module with exercises: {', '.join(MODULES)}.")
    names = MODULES[module]
    unknown = sorted(set(passed) - set(names))
    if unknown:
        raise ValueError(f"{module} has no exercise called {', '.join(unknown)}.")
    mask = sum(1 << position for position, name in enumerate(names) if passed.get(name))
    number, mask_text = module[:2], _to_text(mask)
    return f"KD{number}-{mask_text}-{_check(number, mask_text)}"


def decode(code: str) -> tuple[str, dict[str, bool]]:
    """The module a code is for, and which of its exercises passed. Raises InvalidCode.

    Forgiving about capitals, spaces and dashes, and about O for 0 and I or L for 1.
    """
    text = "".join(str(code).upper().split()).translate(_LOOKALIKES)
    parts = [part for part in text.split("-") if part]
    if len(parts) != 3 or not parts[0].startswith("KD") or len(text) > 40:
        raise InvalidCode("not in the form KD03-7-X2PM")
    number, mask_text, check = parts[0][2:], parts[1], parts[2]
    module = next((name for name in MODULES if name[:2] == number), None)
    if module is None:
        raise InvalidCode("no module has that number")
    if any(character not in _ALPHABET for character in mask_text + check):
        raise InvalidCode("it has characters a code never contains")
    if check != _check(number, mask_text):
        raise InvalidCode("the check characters do not match")
    mask = 0
    for character in mask_text:
        mask = mask * 32 + _ALPHABET.index(character)
    names = MODULES[module]
    if mask >= 1 << len(names):
        raise InvalidCode("it names more exercises than the module has")
    return module, {name: bool(mask >> position & 1) for position, name in enumerate(names)}


def completion_code(module: str, **passed: bool) -> str | None:
    """Print the code for a notebook's results, and return it. Used in the last cell.

    Prints nothing to paste until at least one exercise passes.
    """
    code = encode(module, passed)
    done = sum(bool(value) for value in passed.values())
    total = len(MODULES[module])
    if done == 0:
        print("No exercise passes yet, so there is no code to report.")
        return None
    print(f"{done} of {total} exercises pass. Your code for this module:")
    print()
    print(f"    {code}")
    print()
    print(
        "If your course site records progress, paste this code into the box on this "
        "module's lab lesson. Run this cell again for a new code after passing more."
    )
    return code
