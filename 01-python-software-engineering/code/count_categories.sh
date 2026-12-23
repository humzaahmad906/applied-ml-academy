#!/usr/bin/env bash
# Lesson 1.13. This script has not been run yet as a whole; each command in it was tried alone.
# Count the entries per category in a spending file, largest count first.
# Usage: bash count_categories.sh spending.csv
set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "usage: bash count_categories.sh FILE" >&2
    exit 2
fi

file=$1

if [ ! -f "$file" ] || [ ! -r "$file" ]; then
    echo "cannot read a file called: $file" >&2
    exit 1
fi

cut -d, -f2 -- "$file" | sort | uniq -c | sort -k1,1nr -k2
