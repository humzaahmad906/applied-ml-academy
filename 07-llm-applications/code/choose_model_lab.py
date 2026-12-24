"""The sums of lesson 7.19 were checked with `check`. The part `real` has not been run.

python code/choose_model_lab.py check                  # proves the hand sums; seconds, no model, no network
python code/choose_model_lab.py limits                 # which example models fall out, and why
python code/choose_model_lab.py table 0.05             # price of an answer, if a wrong one costs 5 cents
python code/choose_model_lab.py real 0.0045 0.000225   # two real models on 120 messages; slow, about 4 GB to download

The five models V to Z and the scores of A and B are invented. The two prices of a call are sums from lesson 7.18.
Change MODELS, NEEDS and TEST to your own. `real` also needs torch and transformers.
"""
import math
import sys

import numpy as np

# ---------- 1. Limits: what a model must have before you test it ----------
MODELS = {
    "V": {"context": 200_000, "languages": {"en", "de"}, "in_house": False, "commercial": True,
          "first_word": 0.8, "months_left": 14},
    "W": {"context": 4_096, "languages": {"en", "de"}, "in_house": True, "commercial": True,
          "first_word": 0.5, "months_left": math.inf},
    "X": {"context": 32_000, "languages": {"en", "de"}, "in_house": True, "commercial": True,
          "first_word": 1.1, "months_left": math.inf},
    "Y": {"context": 128_000, "languages": {"en", "de"}, "in_house": True, "commercial": False,
          "first_word": 1.6, "months_left": math.inf},
    "Z": {"context": 40_000, "languages": {"en", "de"}, "in_house": True, "commercial": True,
          "first_word": 1.9, "months_left": math.inf},
}
NEEDS = {"tokens": 6_000, "language": "de", "in_house": True, "first_word": 2.0, "months": 12}


def rule_out(model, needs):
    """Every reason why this model cannot be used. An empty list means: worth a test."""
    reasons = []
    if model["context"] < needs["tokens"]:
        reasons.append("the text does not fit")
    if needs["language"] not in model["languages"]:
        reasons.append("does not know the language")
    if needs["in_house"] and not model["in_house"]:
        reasons.append("the data would leave the building")
    if not model["commercial"]:
        reasons.append("the licence forbids business use")
    if model["first_word"] > needs["first_word"]:
        reasons.append("too slow")
    if model["months_left"] < needs["months"]:
        reasons.append("retired too soon")
    return reasons


# ---------- 2. The price of an answer, with its mistakes ----------
# only_a: questions that A alone got right. only_b: the same for B.
TEST = {"n": 200, "right_a": 180, "right_b": 168, "only_a": 20, "only_b": 8, "call_a": 0.0045, "call_b": 0.000225}


def cost_per_answer(call, right, wrong_cost):
    """The call, plus the share of wrong answers times what one of them costs."""
    return call + (1 - right) * wrong_cost


def border(call_a, right_a, call_b, right_b):
    """The price of a wrong answer at which A and B cost the same. A is the dearer and better model."""
    return math.inf if right_a <= right_b else (call_a - call_b) / (right_a - right_b)


def difference_range(only_a, only_b, n, z=1.96):
    """A's lead over B on the same n questions, with its 95% range: (lead, low, high).

    This is the simple hand formula. With few differences, `compare_models_lab.paired_range` (lesson 7.37) is better.
    """
    lead = (only_a - only_b) / n
    half = z * math.sqrt(((only_a + only_b) / n - lead ** 2) / n)
    return lead, lead - half, lead + half


def border_range(call_a, call_b, low, high):
    """The lowest and highest border that fit the range of A's lead. No upper end if the lead may be zero."""
    return tuple(math.inf if lead <= 0 else (call_a - call_b) / lead for lead in (high, low))


def advice(wrong_cost, low, high):
    """low and high are the two ends of the border."""
    return "B" if wrong_cost < low else "A" if wrong_cost > high else "test more"


def questions_needed(only_a, only_b, n, call_a, call_b, wrong_cost, z=1.96):
    """About how many questions settle the choice at this price, if the shares stay as they are now."""
    lead = (only_a - only_b) / n
    room = abs(lead - (call_a - call_b) / wrong_cost)
    return math.inf if room == 0 else math.ceil(z * z * ((only_a + only_b) / n - lead ** 2) / room ** 2)


# ---------- 3. Commands ----------
def limits():
    for name, model in MODELS.items():
        print(name, "|", "; ".join(rule_out(model, NEEDS)) or "worth a test")


def show(wrong_cost, call_a, call_b, right_a, right_b, low, high):
    """right_a and right_b are shares, low and high the range of A's lead."""
    for name, call, right in (("A", call_a, right_a), ("B", call_b, right_b)):
        print(f"{name}: right {right:.1%}, call ${call:.6f}, answer with its mistakes "
              f"${cost_per_answer(call, right, wrong_cost):.6f}")
    ends = border_range(call_a, call_b, low, high)
    print(f"A leads by {right_a - right_b:+.1%}, range {low:+.1%} to {high:+.1%}")
    print(f"same cost at ${border(call_a, right_a, call_b, right_b):.3f} for a wrong answer, "
          f"range ${ends[0]:.3f} to ${ends[1]:.3f}")
    print(f"if a wrong answer costs ${wrong_cost}: {advice(wrong_cost, *ends)}")


def table(wrong_cost, t=TEST):
    _, low, high = difference_range(t["only_a"], t["only_b"], t["n"])
    show(wrong_cost, t["call_a"], t["call_b"], t["right_a"] / t["n"], t["right_b"] / t["n"], low, high)


def real(call_a, call_b, wrong_cost=0.10):
    """A is Qwen2.5-1.5B and B is Qwen2.5-0.5B, on the booking messages of lesson 7.3. Uses a GPU if there is one."""
    from bm25_lab import bootstrap_diff
    from structured_output_lab import SYSTEM, Model, by_wording, make_messages, score

    messages = make_messages()
    chats = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}] for _, text, _ in messages]
    correct = {}
    for name, model in (("A", "Qwen/Qwen2.5-1.5B-Instruct"), ("B", "Qwen/Qwen2.5-0.5B-Instruct")):
        replies, written = Model(model).ask(chats)
        got = score(replies, messages)
        correct[name] = got["correct"]
        print(f"{name} = {model}: {got['correct'].sum():.0f} correct, {got['valid'].sum():.0f} valid, "
              f"of {len(messages)}; {np.mean(written):.1f} tokens written on average")
    only_a = int(np.sum(correct["A"] > correct["B"]))
    only_b = int(np.sum(correct["B"] > correct["A"]))
    print(f"only A correct: {only_a}, only B correct: {only_b}\n")
    # Six messages share each wording, so they are near copies. The wording is the unit for the range.
    _, low, high = bootstrap_diff(by_wording(correct["B"], messages), by_wording(correct["A"], messages))
    show(wrong_cost, call_a, call_b, correct["A"].mean(), correct["B"].mean(), low, high)


def check():
    def near(a, b, tol):
        assert abs(a - b) <= tol, (a, b)

    # section 1 and exercise 3
    assert [m for m in MODELS if not rule_out(MODELS[m], NEEDS)] == ["X", "Z"]
    assert all(len(rule_out(MODELS[m], NEEDS)) == 1 for m in "VWY")
    outside = {**NEEDS, "in_house": False}
    assert [m for m in MODELS if not rule_out(MODELS[m], outside)] == ["V", "X", "Z"]
    assert rule_out(MODELS["V"], {**outside, "months": 24}) == ["retired too soon"]
    # section 4
    a, b = (0.0045, 0.90), (0.000225, 0.84)
    near(cost_per_answer(*a, 0.05), 0.0095, 1e-9)
    near(cost_per_answer(*b, 0.05), 0.008225, 1e-9)
    near(cost_per_answer(*a, 0.10), 0.0145, 1e-9)
    near(cost_per_answer(*b, 0.10), 0.016225, 1e-9)
    near(border(*a, *b), 0.07125, 1e-9)
    # section 5
    lead, low, high = difference_range(20, 8, 200)
    near(lead, 0.06, 1e-9), near(low, 0.0088, 5e-5), near(high, 0.1112, 5e-5)
    ends = border_range(a[0], b[0], low, high)
    near(ends[0], 0.0384, 5e-5), near(ends[1], 0.485, 5e-4)
    assert [advice(w, *ends) for w in (0.02, 0.20, 5)] == ["B", "test more", "A"]
    assert questions_needed(20, 8, 200, a[0], b[0], 0.20) == 352
    # exercises 1, 2 and 5
    near(border(0.012, 0.95, 0.002, 0.92), 0.333, 5e-4)
    lead, low, high = difference_range(14, 12, 200)
    near(low, -0.04, 5e-4), near(high, 0.06, 5e-4)
    assert border_range(0.0045, 0.000225, low, high)[1] == math.inf
    thinking = (2000 * 0.10 + 600 * 0.50) / 1e6
    near(thinking, 0.0005, 1e-12), near(border(0.0045, 0.90, thinking, 0.84), 0.0667, 5e-5)
    near(cost_per_answer(thinking, 0.84, 0.05), 0.0085, 1e-9)
    print("check: all hand sums are right")


def main():
    command, args = (sys.argv[1] if len(sys.argv) > 1 else ""), [float(x) for x in sys.argv[2:]]
    if command == "check":
        check()
    elif command == "limits":
        limits()
    elif command == "table" and len(args) == 1:
        table(*args)
    elif command == "real" and len(args) in (2, 3):
        real(*args)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
