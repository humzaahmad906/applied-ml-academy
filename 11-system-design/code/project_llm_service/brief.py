"""The brief of project 2 (lesson 11.16) as data. Every number here is an EXAMPLE made up for the exercise.

Change this file to use your own service. project.py reads everything from here.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Kind:
    """One kind of traffic."""
    name: str
    per_day: float
    peak_factor: float           # busiest hour divided by the average; 1 for work that can wait
    read: int                    # tokens in the prompt
    cached: int                  # how many of them are the same for everyone
    written: int
    speed: float                 # tokens a second that one request must get
    small_right: float           # share of good answers of the small model in the pilot
    target: float                # share of good answers that the client asks for
    repairs: float               # large model is right on this share of the small model's WRONG answers
    keeps: float                 # and on this share of its RIGHT answers
    router: tuple                # (share of wrong answers sent on, share of right ones sent on), from the question alone
    cascade: tuple               # the same for a checker that has seen the small model's answer
    can_wait: bool               # may go through a batch service at half the price


CHAT = Kind("chat", 600_000, 3, 2_500, 2_000, 250, 30, 0.82, 0.90, 0.80, 0.97, (0.60, 0.20), (0.75, 0.15), False)
DOCS = Kind("documents", 20_000, 3, 30_000, 1_000, 600, 20, 0.70, 0.85, 0.75, 0.97, (0.50, 0.25), (0.75, 0.15), False)
NIGHT = Kind("night", 200_000, 1, 4_000, 0, 200, 20, 0.90, 0.85, 0.75, 0.97, (0.50, 0.25), (0.75, 0.15), True)
KINDS = (CHAT, DOCS, NIGHT)

NIGHT_HOURS = (22, 6)            # summaries may start at 22:00 and must be ready at 06:00
MONEY_LIMIT = 60_000             # dollars a month, all in
PEOPLE = {"A": 1.0, "B": 0.25}   # people needed to keep each option running: an example, argue about it
PERSON = 20_000                  # dollars a month

# Dollars per million tokens (read, read from cache, written), as listed in lesson 7.26, read on 23 December 2026.
# Writing to the cache and minimum cache lengths are left out.
SMALL_API = (0.10, 0.01, 0.50)   # Claude Haiku 5.5
LARGE_API = (2.00, 0.10, 10.00)  # Claude Sonnet 5.6
BATCH = 0.5                      # price for work that can wait
