"""Lesson 1.2: names, objects and numbers. This script has not been run yet.

Run it from the course folder:  uv run code/names_and_objects.py
Work out each line by hand first, then compare.
"""

from decimal import Decimal

if __name__ == "__main__":
    print("--- 1. Two names, one list ---")
    a = [1, 2]
    b = a
    print("same object after b = a:", a is b)
    b.append(3)
    print("a:", a, "b:", b)
    b = [9]
    print("a:", a, "b:", b, "same object:", a is b)

    print("--- 2. Equal is not the same ---")
    c = [1, 2, 3]
    print("equal:", a == c, "same object:", a is c)
    print("id of a:", id(a), "id of c:", id(c))

    print("--- 3. Changing a list, or making a new one ---")
    first = [1, 2]
    second = first
    second += [3]
    print("after +=        first:", first, "second:", second)
    first = [1, 2]
    second = first
    second = second + [3]
    print("after = ... +   first:", first, "second:", second)

    print("--- 4. Cents and whole units ---")
    cents = 1250
    print("whole units:", cents // 100, "cents left:", cents % 100)
    print("for -1250:", -1250 // 100, "and", -1250 % 100)

    print("--- 5. What a float really holds ---")
    print("0.1 + 0.2 == 0.3:", 0.1 + 0.2 == 0.3)
    print("stored for 0.1:        ", Decimal(0.1))
    print("stored for 0.2:        ", Decimal(0.2))
    print("stored for 0.1 + 0.2:  ", Decimal(0.1 + 0.2))
    print("stored for 0.3:        ", Decimal(0.3))
    print("stored for 19.99:      ", Decimal(19.99))
    print("stored for 19.99 * 100:", Decimal(19.99 * 100))
    print("int cuts:", int(19.99 * 100), "round goes to the nearest:", round(19.99 * 100))

    print("--- 6. Decimal ---")
    print("from text:", Decimal("0.1") + Decimal("0.2") == Decimal("0.3"))
    print("from floats:", Decimal(0.1) + Decimal(0.2) == Decimal(0.3))

    print("--- 7. Split 10.00 between three people ---")
    amount = 1000
    people = 3
    share = amount // people
    left_over = amount % people
    print("share:", share, "left over:", left_over)
    print("adds up again:", share * people + left_over == amount)
