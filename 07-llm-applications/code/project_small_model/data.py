"""Not run yet as part of the experiment. The messages of the project, split by wording, and the leak check.

python code/project_small_model/data.py        counts, and the closest pair of wordings across the splits (seconds, no model)

Development data is the 20 wordings of lesson 7.3. The training and test wordings below are new.
"""
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from structured_output_lab import TOOLS, WORDINGS as DEV  # noqa: E402

TOO_CLOSE = 0.6
# (wording, days in the right answer, delivery in the right answer). "n" means the number we fill in.
TRAIN = [
    ("Good morning, a {tool} for {n} days, and please deliver it.", "n", True),
    ("Is there a {tool} I could take from Monday? {n} days in total, I have a trailer.", "n", False),
    ("Need a {tool}. Will call back about the dates.", None, False),
    ("Reserve one {tool} under Patel, {n} days, my son collects it.", "n", False),
    ("Our garage is on Green Street, please leave the {tool} there. {n} days.", "n", True),
    ("What does a {tool} weigh? I have to get it up 3 flights of stairs.", None, False),
    ("Three days with a {tool}, thanks. I'm passing your shop tomorrow.", 3, False),
    ("Can your van bring us the {tool} on Friday? We'll keep it {n} days.", "n", True),
    ("A {tool} to our office, please. End date to be confirmed.", None, True),
    ("I had a {tool} from you in 2019. Same again, {n} days, I'll fetch it.", "n", False),
    ("Not 4 days, sorry, {n}. It is for the {tool} I asked about, and I collect.", "n", False),
    ("Ship the {tool} to the church hall. One week.", 7, True),
    ("{n} days, {tool}, picking up at noon.", "n", False),
    ("Would a {tool} fit in a small car? I would want it {n} days.", "n", False),
    ("We are 6 people building a shed and need a {tool} brought to us.", None, True),
    ("Hire of {tool}: {n} days. Transport: yours, please.", "n", True),
    ("Hire of {tool}: {n} days. Transport: mine.", "n", False),
    ("Just a single day with the {tool}. I'll come by.", 1, False),
    ("Two days should be enough for the {tool}. Drop it round the back.", 2, True),
    ("Tell me the price of the {tool} first, then I decide how long.", None, False),
    ("My neighbour got her {tool} delivered. I'd rather collect mine. {n} days.", "n", False),
    ("I can't drive at the moment, so the {tool} has to come to me. {n} days.", "n", True),
    ("Keep a {tool} aside for me, I'll be in after work.", None, False),
    ("Delivery of a {tool} to flat 12, no fixed return date.", None, True),
    ("Two weeks of {tool} hire, brought to the farm.", 14, True),
    ("The job was planned for 6 days, now it's {n}. {tool}, self pickup.", "n", False),
    ("Hey, {tool}, {n} days, can you bring it over?", "n", True),
    ("Hey, {tool}, {n} days, I'm coming over.", "n", False),
    ("Do you open at 7? I want to grab the {tool} early.", None, False),
    ("Please quote for a {tool}, {n} days, including drop off at the harbour.", "n", True),
    ("Ten days for the {tool}. I have my own van.", 10, False),
    ("The {tool} should arrive before 9 because the crew starts then. {n} days.", "n", True),
    ("We might need the {tool} longer than planned, hard to say. We collect.", None, False),
    ("Bring one {tool} to the school gate, we have no car.", None, True),
    ("From the 3rd I need a {tool} for {n} days. I'll collect it.", "n", False),
    ("Last time the {tool} was late. This time deliver it on time please. {n} days.", "n", True),
    ("Is delivery free? If so send the {tool}, {n} days.", "n", True),
    ("Is delivery extra? Never mind, I'll get the {tool} myself. {n} days.", "n", False),
    ("One week, {tool}, name is Olsen, I'll stop by.", 7, False),
    ("Looking for a {tool}. My last one broke after 5 days.", None, False),
    ("Our {tool} died. Please rush a new one to the site, {n} days.", "n", True),
    ("Extend my booking? No, a fresh one: {tool}, {n} days, pickup.", "n", False),
    ("{tool} wanted. Bring it to 27 Hill Road.", None, True),
    ("I'd like the {tool} until the wall is finished, whenever that is. I'll pick it up.", None, False),
    ("Five days, one {tool}, left with the porter at our building please.", 5, True),
    ("Can I pay cash for {n} days of the {tool}? I'll be at the counter at 10.", "n", False),
    ("The {tool} for {n} days. Your driver can ring the bell.", "n", True),
    ("Any chance of a {tool} today? I'm in the car park.", None, False),
]
TEST = [
    ("Morning! Could I have the {tool}? I'd bring it back after {n} days.", "n", False),
    ("We're stuck without wheels, so could the {tool} travel to us? {n} days.", "n", True),
    ("{tool} please. Duration unknown. I'll swing past.", None, False),
    ("Let's say {n} days for the {tool}, and have it brought to number 31.", "n", True),
    ("My wife will come and get the {tool} on Saturday. She needs it {n} days.", "n", False),
    ("Someone told me you have 2 of these: {tool}. May I borrow one?", None, False),
    ("Kindly transport a {tool} to the museum, a week's hire.", 7, True),
    ("Six days. {tool}. See you at the desk.", 6, False),
    ("I ordered for 8 days, please change that to {n}. Still the {tool}, still collecting.", "n", False),
    ("The building site on Canal Road is waiting for a {tool}. How soon can you be there?", None, True),
    ("Does the {tool} come with a manual? Planning on {n} days, will collect.", "n", False),
    ("You deliver, right? Then a {tool}, {n} days.", "n", True),
    ("You deliver, I know, but I live next door. {tool}, {n} days.", "n", False),
    ("Fortnight's hire of the {tool}, taken away by us.", 14, False),
    ("Fortnight's hire of the {tool}, brought by you.", 14, True),
    ("I called 3 days ago about the {tool}. Is it back? I can come in.", None, False),
    ("It takes me 40 minutes to reach you, so expect me at 11 for the {tool}. {n} days.", "n", False),
    ("Could the {tool} be left behind the green door? Hire is {n} days.", "n", True),
    ("We'll see how it goes with the {tool}, no end date yet. Please bring it along.", None, True),
    ("For {n} days I'd need: {tool}. Pickup by me.", "n", False),
    ("Is 1 person enough to use a {tool}? If yes, book me in.", None, False),
    ("The hospital garden needs a {tool} sent across. {n} days on the order.", "n", True),
    ("Four days of {tool}, my truck is outside.", 4, False),
    ("Get a {tool} to me by tonight and I'll be grateful. Back in {n} days.", "n", True),
    ("First I thought {n} days, and that still holds. {tool}, I'll carry it.", "n", False),
    ("Whoever drives your van knows our yard. A {tool}, {n} days.", "n", True),
    ("Quick question, is the {tool} loud? My baby is 5 months old.", None, False),
    ("Hold the {tool}. I'm walking over now. {n} days.", "n", False),
    ("Room 204, second floor: that is where the {tool} should go.", None, True),
    ("Nine days, {tool}, to be handed to our caretaker at the block.", 9, True),
    ("My father rented the {tool} for 12 days last year. I need {n}. He'll drive me to you.", "n", False),
    ("Would you mind dropping a {tool} here? Maybe a few days, maybe more.", None, True),
    ("Requesting {tool}. Period: {n} days. Handover: at your shop.", "n", False),
    ("Requesting {tool}. Period: {n} days. Handover: at our address.", "n", True),
    ("Just today and tomorrow, so 2 days, {tool}. I'm nearby.", 2, False),
    ("A courier from your side with the {tool} would be great, {n} days.", "n", True),
    ("I'm 70 and cannot lift the {tool}, so I need it brought in. {n} days.", "n", True),
    ("If the {tool} is free, text me and I'll ride over.", None, False),
    ("Seven days on the {tool}. We send our own driver.", 7, False),
    ("No rush with the {tool}. Whenever your lorry is in the area, {n} days.", "n", True),
]


def messages(wordings, seed):
    """Every wording with every tool, in the form of lesson 7.3: (number of the wording, message, right answer)."""
    rng, out = random.Random(seed), []
    for w, (text, days, delivery) in enumerate(wordings):
        for tool in TOOLS:
            n = rng.randint(2, 28)
            out.append((w, text.format(tool=tool, n=n),
                        {"tool": tool, "days": n if days == "n" else days, "delivery": delivery}))
    return out


def splits():
    return {"train": messages(TRAIN, 1), "dev": messages(DEV, 0), "test": messages(TEST, 2)}


def words(text):
    """The words of a wording, without the parts we fill in. All numbers count as the same word."""
    return set(re.findall(r"[a-z']+|#", re.sub(r"\d+", "#", re.sub(r"\{\w+\}", "", text.lower()))))


def closest(a, b):
    """The most alike pair of wordings: shared words divided by all words."""
    return max((len(words(x) & words(y)) / len(words(x) | words(y)), x, y) for x, _, _ in a for y, _, _ in b)


def check_leaks():
    for name, a, b in (("train / test", TRAIN, TEST), ("dev / test", DEV, TEST), ("train / dev", TRAIN, DEV)):
        share, x, y = closest(a, b)
        print(f"{name}: closest pair shares {share:.2f} of its words\n   {x}\n   {y}")
        if share >= TOO_CLOSE:
            raise SystemExit("too close: move both wordings to the same split, or drop one")
    s = {k: {text for _, text, _ in rows} for k, rows in splits().items()}
    if s["train"] & s["test"] or s["dev"] & s["test"] or s["train"] & s["dev"]:
        raise SystemExit("the same message is in two splits")


if __name__ == "__main__":
    for name, rows in splits().items():
        print(f"{name}: {len({w for w, _, _ in rows})} wordings, {len(rows)} messages, "
              f"{sum(t['days'] is None for _, _, t in rows)} without days, {sum(t['delivery'] for _, _, t in rows)} delivered")
    check_leaks()
