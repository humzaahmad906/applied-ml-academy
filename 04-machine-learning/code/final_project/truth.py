"""STOP. Do not open this file until your report is finished. It holds the answers of lesson 4.41.

world.py and later.py import it to build the shop.
"""
import numpy as np

DAILY_GROWTH = 0.0009           # support contacts grow by this share per day
WEEKDAY = [1.25, 1.10, 1.00, 1.00, 0.95, 0.75, 0.70]      # Monday first
LOST_LEAVERS = 0.4              # share of leavers with an offer that never reached the export of test_a
MOOD_ON_OFFER, MOOD_ON_STAY = 1.0, -0.8                   # the hidden cause in `campaign`
LATER_SHIFT = -0.5              # after the decision: log-odds of staying, for everybody
LATER_EFFECT = 0.17             # after the decision: effect in the group that reacts, instead of 0.25

TRAPS = """
1. customers.last_refund is filled in after a customer has left. It cannot be used to predict leaving.
2. customers holds two rows per customer, because the export ran twice (column `export`). Keep export 1.
   With a random split the twins land on both sides, and in any split they make ranges too narrow.
3. support_daily grows all the time. A long average lags behind, and last week's value lags more in week 4
   than in week 1. An error in contacts also grows with the level, so use shares of the forecast.
4. test_a lost some of the leavers who had received an offer. The arms are no longer 50/50, and the offer
   looks better than it is. No sum on the remaining rows can bring the lost ones back. Use test_b.
5. campaign was not randomised. Support staff made offers to customers who sounded unhappy. Mood drives
   both the offer and leaving, and it is not in the data, so adjusting for the other columns is not enough.

Three months later
6. Fewer customers stayed because staying became less likely for everybody, with or without an offer. The policy
   did not cause it. "With the offer" against "all others" compares people who were picked, many of them close to
   leaving, with people who were not. Only the holdout shows what the picked customers do without the offer.
   The effect was also smaller than in the test, 0.17 instead of 0.25 in the group that reacts. Whether
   the offer still paid depends on whom your policy picked. The last line below gives the true gain.
"""


def logins(people):
    """An empty value means that the customer never installed the app, so there are no logins."""
    return people["logins_30d"].fillna(0).to_numpy()


def stay_score(people):
    """Log-odds of staying without an offer."""
    return (1.1 + 0.06 * (np.minimum(logins(people), 20) - 10) - 0.45 * people["tickets_30d"]
            + 0.5 * people["auto_renew"] + 0.1 * (people["months"] / 12 - 3)
            + 0.2 * (people["plan"] != "basic")).to_numpy()


def stay_chance(people, mood=0.0, shift=0.0):
    return 1 / (1 + np.exp(-(stay_score(people) + MOOD_ON_STAY * mood + shift)))


def group(people):
    quiet = logins(people) < 8
    auto = people["auto_renew"].to_numpy() == 1
    return np.where(quiet & ~auto, "quiet, renews by hand", np.where(quiet, "quiet, renews by itself", "active"))


def offer_effect(people, mood=0.0, shift=0.0, helped=0.25):
    """Change in the chance of staying that the offer causes."""
    names = group(people)
    wanted = np.select([names == "quiet, renews by hand", names == "quiet, renews by itself"], [helped, -0.06], 0.0)
    base = stay_chance(people, mood, shift)
    return np.clip(base + wanted, 0.0, 0.98) - base


def true_gain(people, cost, **later):
    """True gain in dollars from making the offer, for each kind of person."""
    return offer_effect(people, **later) * people["margin_before"].to_numpy() - cost
