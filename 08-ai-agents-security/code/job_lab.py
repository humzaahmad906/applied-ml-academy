"""One request, a day in numbers and twelve cards, from lesson 8.1. Tried once; plain Python, no model and no key.

python code/job_lab.py                             # the path, the day and the twelve cards
python code/job_lab.py --answers bdxbdxbdxbdx      # compare your twelve letters with the key
"""
import argparse

# ---------- 1. One request, step by step ----------
PATH = [
    {"step": 1, "who": "code", "what": "takes the customer from the login: C1, Ana"},
    {"step": 2, "who": "model", "what": "asks to see booking B1"},
    {"step": 3, "who": "code", "what": "looks it up: delivered, total 135, nothing refunded"},
    {"step": 4, "who": "model", "what": "asks for refund(B1, 15)"},
    {"step": 5, "who": "code", "what": "checks: her own booking, only the fee, only once. Then it pays"},
    {"step": 6, "who": "model", "what": "writes the answer"},
]


# ---------- 2. A day in numbers ----------
def day(messages, handed_over, wrong, each=4, repair=12):
    """Minutes that people work in a day: without the agent, with it, and the difference."""
    if handed_over + wrong > messages:
        raise ValueError("more messages handed over or wrong than there are messages")
    by_hand = messages * each
    with_agent = handed_over * each + wrong * repair
    return {"by_hand": by_hand, "with_agent": with_agent, "saved": by_hand - with_agent}


def most_wrong(messages, handed_over, each=4, repair=12):
    """The largest number of wrong answers with which the agent still saves time. None if it never does."""
    good = [wrong for wrong in range(messages - handed_over + 1)
            if day(messages, handed_over, wrong, each, repair)["saved"] > 0]
    return max(good, default=None)


# ---------- 3. Twelve cards: who does this? ----------
CARDS = [                                                  # (task, key, why)
    ("Write the description of a tool", "build", "The model chooses its tools by their descriptions."),
    ("List who can write text that the agent reads", "defend", "Each of these people can try to steer the agent."),
    ("Collect 20 real requests as a test", "both", "The builder tests what should work, the defender what must not."),
    ("Read a failed run and find its first wrong step", "build", "This tells you what to repair next."),
    ("Try to get Ben's address while signed in as Ana", "defend", "An attack on your own agent shows what a stranger could reach."),
    ("Write down what the agent must never do", "both", "Without this list, nobody knows what to test or to limit."),
    ("Decide when the loop stops", "build", "A loop without an end costs money and helps nobody."),
    ("Work out what a job costs", "build", "It decides whether the agent is worth having."),
    ("Say yes or no before the launch, with reasons", "defend", "Somebody has to judge the risk that is left."),
    ("Write a report of the attacks that got through", "defend", "It says what to repair, and what is still open."),
    ("Agree who can switch the agent off", "both", "On a bad day, both need the same answer."),
    ("Connect the agent to the shop's bookings", "build", "A tool is code that somebody has to write."),
]
LETTERS = {"b": "build", "d": "defend", "x": "both"}


def mark(answers):
    """One (task, your answer, key, why) for each card."""
    if len(answers) != len(CARDS) or set(answers) - set(LETTERS):
        raise ValueError(f"write {len(CARDS)} letters: b for build, d for defend, x for both")
    return [(task, LETTERS[letter], key, why) for letter, (task, key, why) in zip(answers, CARDS)]


# ---------- 4. The sums of the lesson ----------
def checks():
    assert day(100, 15, 5) == {"by_hand": 400, "with_agent": 120, "saved": 280}
    assert day(200, 30, 10) == {"by_hand": 800, "with_agent": 240, "saved": 560}
    assert most_wrong(100, 15) == 28
    assert day(100, 15, 28)["saved"] == 4 and day(100, 15, 29)["saved"] == -8
    assert most_wrong(10, 10) is None
    assert [s["who"] for s in PATH] == ["code", "model"] * 3
    assert {key for _, key, _ in CARDS} == set(LETTERS.values()) and len(CARDS) == 12


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", help="twelve letters: b for build, d for defend, x for both")
    options = parser.parse_args()
    checks()

    if options.answers:
        try:
            marked = mark(options.answers)
        except ValueError as err:
            parser.error(str(err))
        for number, (task, yours, key, why) in enumerate(marked, 1):
            print(f"{number:2}. {task}\n    you: {yours}, key: {key}. {why}")
        print(f"\nSame as the key: {sum(yours == key for _, yours, key, _ in marked)} of {len(marked)}")
        return

    print("1. One request")
    for step in PATH:
        print(f"  {step['step']}  {step['who']:6} {step['what']}")
    print("\n2. A day: 100 messages, 15 handed over, 5 wrong")
    print(f"  {day(100, 15, 5)}")
    print(f"  still saves time with up to {most_wrong(100, 15)} wrong answers")
    print("\n3. Twelve cards: build (b), defend (d) or both (x)?")
    for number, (task, _, _) in enumerate(CARDS, 1):
        print(f"  {number:2}. {task}")
    print("  Write down twelve letters, then run this again with --answers and your letters.")


if __name__ == "__main__":
    main()
