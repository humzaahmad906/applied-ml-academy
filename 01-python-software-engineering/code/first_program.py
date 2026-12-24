"""Lesson 1.1: add eight purchases. This script has not been run yet.

Every amount is a whole number of cents, so 12.50 is written as 1250.
Run it from the course folder:  uv run code/first_program.py
"""

if __name__ == "__main__":
    groceries = 1250
    bus_monday = 300
    lunch_monday = 480
    electricity = 6400
    bread_and_milk = 2130
    bus_next_week = 300
    cinema = 1500
    lunch_friday = 640

    total = 0
    total = total + groceries
    total = total + bus_monday
    total = total + lunch_monday
    total = total + electricity
    total = total + bread_and_milk
    total = total + bus_next_week
    total = total + cinema
    total = total + lunch_friday

    print("Total in cents:", total)
