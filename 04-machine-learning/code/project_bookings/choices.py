"""Your choices for lesson 4.31. The values below are what a team in a hurry would do. Check each one."""

# The table
DAYS_BEFORE = None              # the list is made this many days before arrival, in the evening
LABEL = "is_canceled"           # "is_canceled", "no_show" or "fell_through"
DROP = []                       # columns that you do not trust at the moment of the list
SPLIT = "random"                # "random" or "time"

# The test of the calls. Choose before you run the step `calls`, and write down why.
MAIN_MEASURE = None             # "fell_through", "empty_night" or "cancelled"

# Example prices in euros, and the time of the desk. Fixed before you start.
CALL_COST, EMPTY_COST = 3, 80   # one phone call; one room that stays empty
CALL_SHARE = 0.10               # the staff can call one booking in ten


def my_columns(table):
    """Step 5: return the table with your repair, for example table.assign(new_column=...)."""
    return table
