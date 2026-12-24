"""The brief of Larkholm Ferries as numbers (project 1, lesson 11.8). The company is invented and every number is an example.

Do not change this file to make a design pass. Change my_design.json.
"""

# ---------- The company ----------
DEPARTURES, PLACES, SOLD = 48, 250, 0.40           # a day; on one ferry; share of the places
TICKETS_A_DAY = DEPARTURES * PLACES * SOLD

# ---------- A calm day ----------
CALM_VISITORS, CALM_REQUESTS = 30_000, 8           # requests: for each visitor
PEAK_FACTOR = 3                                    # a guess, as in lesson 11.4

# ---------- A storm morning: one hour ----------
STORM_PEOPLE, STORM_REQUESTS = 90_000, 20          # requests: for each person
FIRST_MINUTES, FIRST_SHARE = 15, 0.5               # half of all requests come in the first 15 minutes
STATUS_SHARE = 0.9                                 # "does my ferry run?"

# ---------- One program machine ----------
DATABASE_WORK, MEMORY_WORK = 0.010, 0.0005         # seconds for a page that asks the database, and for one that is ready
OPEN_REQUESTS = 20                                 # requests that one machine can keep open while they only wait
DOLLARS_PER_HOUR = 0.20

# ---------- The others ----------
SALE_TICKETS, SALE_MINUTES = 6_000, 10             # the summer sale
SALE_OTHER_RATE = 50                               # other requests a second during the sale
PAYMENT_NORMAL, PAYMENT_BAD = 1.5, 30              # seconds
TEXTS_PER_SECOND = 10
HARBOUR_EVERY = 5                                  # minutes between two messages from the harbour
SILENCE = 40                                       # minutes without a message, on the bad morning

# ---------- The marks ----------
PATIENCE = 2.0                                     # seconds that a visitor waits before giving up
MOST_LOST = 0.01                                   # at most 1 in 100 visitors refused or gone
NEWS_LIMIT = 10                                    # after so many minutes without news, no page may say "runs as planned"


def storm_rate(minute: float) -> float:
    """Requests a second in this minute of the storm hour."""
    if not 0 <= minute < 60:
        return 0.0
    total = STORM_PEOPLE * STORM_REQUESTS
    if minute < FIRST_MINUTES:
        return total * FIRST_SHARE / (FIRST_MINUTES * 60)
    return total * (1 - FIRST_SHARE) / ((60 - FIRST_MINUTES) * 60)
