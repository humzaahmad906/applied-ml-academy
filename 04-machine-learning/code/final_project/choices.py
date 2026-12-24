"""Your choices for lesson 4.41. The values below are what a team in a hurry would do. Check each one."""

SEED = 4                        # the world. A new number gives a new shop with the same rules

# Question 1: who will leave?
DROP = []                       # columns of `customers` that were not known on the snapshot date
KEEP_EXPORT = None              # None keeps every row; 1 or 2 keeps the rows of that export only
SPLIT = "random"                # "random" or "time"

# Question 3: who should get the offer?
EXPERIMENT = "test_a"           # "test_a", "test_b" or "campaign"

# Example costs, in dollars. Fixed before you start.
CALL_COST, MISSED_COST = 12, 36 # a call to a customer who would stay; a leaver whom nobody called
CONTACTS_PER_PERSON = 40        # what one support worker can answer in a day
SHORT_COST, SPARE_COST = 4, 1   # one contact too many for the team; one contact of unused room
OFFER_COST = 5                  # one retention offer
