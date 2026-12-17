"""Completion codes. These tests need no PyTorch: the server uses this module too."""

import itertools
import subprocess
import sys

import pytest

from kd_course.exercises.codes import MODULES, InvalidCode, completion_code, decode, encode


def test_every_combination_of_every_module_round_trips():
    seen = set()
    for module, names in MODULES.items():
        for flags in itertools.product([False, True], repeat=len(names)):
            passed = dict(zip(names, flags, strict=True))
            code = encode(module, passed)
            assert decode(code) == (module, passed)
            assert code not in seen
            seen.add(code)
    assert len(seen) == sum(2 ** len(names) for names in MODULES.values())


def test_code_looks_like_the_documented_form():
    code = encode("03-white-box", {"soften": True, "kl_divergence": True, "kd_loss": True})
    prefix, mask, check = code.split("-")
    assert (prefix, mask) == ("KD03", "7")
    assert len(check) == 4 and len(code) <= 12


def test_missing_names_count_as_not_passed():
    assert decode(encode("03-white-box", {"kd_loss": True}))[1] == {
        "soften": False,
        "kl_divergence": False,
        "kd_loss": True,
    }


def test_decoding_forgives_how_people_copy_things():
    code = encode("09-embeddings", {name: True for name in MODULES["09-embeddings"]})
    expected = decode(code)
    assert decode(code.lower()) == expected
    assert decode(f"  {code} \n") == expected
    assert decode(code.replace("-", " - ")) == expected
    # A zero typed as the letter O, and a one typed as I or L.
    swapped = code.replace("0", "O", 1)
    assert decode(swapped) == expected


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "hello",
        "KD03",
        "KD03-7",
        "KD03-7-",
        "KD03-7-0000",
        "KD99-1-ABCD",
        "KD03-7-X2PM-extra",
        "XX03-7-X2PM",
        "KD03-!-X2PM",
        "KD03-" + "Z" * 60 + "-AAAA",
        None,
        12345,
    ],
)
def test_text_that_is_not_a_code_is_refused(bad):
    with pytest.raises(InvalidCode):
        decode(bad)


def test_a_single_mistyped_character_is_caught():
    code = encode("02-baselines", {"accuracy": True, "gap_closed": True})
    alphabet = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
    accepted = 0
    for position, original in enumerate(code):
        if original == "-" or position < 2:
            continue
        for replacement in alphabet:
            if replacement == original:
                continue
            altered = code[:position] + replacement + code[position + 1 :]
            try:
                if decode(altered) != decode(code):
                    accepted += 1
            except InvalidCode:
                pass
    # A different module number or mask needs matching check characters: about 1 in a million.
    assert accepted == 0


def test_a_mask_too_large_for_the_module_is_refused():
    from kd_course.exercises.codes import _check, _to_text

    mask_text = _to_text(1 << len(MODULES["03-white-box"]))
    with pytest.raises(InvalidCode, match="more exercises"):
        decode(f"KD03-{mask_text}-{_check('03', mask_text)}")


def test_encode_refuses_unknown_modules_and_exercises():
    with pytest.raises(ValueError, match="not a module"):
        encode("10-nothing", {})
    with pytest.raises(ValueError, match="no exercise called"):
        encode("03-white-box", {"sofen": True})


def test_completion_code_prints_something_to_paste_only_when_something_passed(capsys):
    assert completion_code("03-white-box", soften=False, kl_divergence=False, kd_loss=False) is None
    assert "no code to report" in capsys.readouterr().out

    code = completion_code("03-white-box", soften=True, kl_divergence=False, kd_loss=True)
    printed = capsys.readouterr().out
    assert code in printed and "2 of 3 exercises pass" in printed
    assert decode(code)[1] == {"soften": True, "kl_divergence": False, "kd_loss": True}


def test_module_numbers_are_unique_and_lists_match_the_notebooks_exercises():
    assert len({name[:2] for name in MODULES}) == len(MODULES) == 9
    for names in MODULES.values():
        assert len(names) == len(set(names)) and 3 <= len(names) <= 8


def test_the_codes_module_loads_without_pytorch():
    script = (
        "import sys; import kd_course.exercises.codes as c; "
        "print(sorted(m for m in sys.modules if m.split('.')[0] in {'torch', 'numpy'}))"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"
