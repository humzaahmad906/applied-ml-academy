"""The monthly report. DO NOT TOUCH, it works!!!

(For the reader of lesson 1.37: this module is written badly on purpose. It is the old code of the
lesson. old_code_lab.py runs it. Do not learn style from it.)
"""

import csv
from datetime import date

LAST = {}


def report(path, w=14):
    # month
    d = date.today()
    y = d.year
    m = d.month - 1
    if m == 0:
        m = 12
        y = y - 1
    if m < 10:
        mm = str(y) + "-0" + str(m)
    else:
        mm = str(y) + "-" + str(m)
    if mm in LAST:
        return LAST[mm]
    # read
    f = open(path, encoding="utf-8")
    data = {}
    t = 0
    n = 0
    for r in csv.reader(f):
        if len(r) > 2:
            if r[0].strip()[:7] == mm:
                c = r[1].strip().lower()
                a = r[2].strip()
                # some people write a comma
                a = a.replace(",", ".")
                try:
                    x = int(float(a) * 100)
                except ValueError:
                    continue
                if x <= 0:
                    continue
                if c == "":
                    continue
                if c in data:
                    data[c] = data[c] + x
                else:
                    data[c] = x
                t = t + x
                n = n + 1
    f.close()
    # largest first, then by name
    l = []
    for k in data:
        l.append((-data[k], k))
    l.sort()
    # print
    s = "Report for " + mm + "\n"
    if n == 0:
        s = s + "nothing spent\n"
        LAST[mm] = s
        return s
    for i in range(len(l)):
        k = l[i][1]
        v = -l[i][0]
        z = str(v % 100)
        if len(z) == 1:
            z = "0" + z
        z = str(v // 100) + "." + z
        while len(z) < 10:
            z = " " + z
        kk = k
        while len(kk) < w:
            kk = kk + " "
        s = s + kk + z + "\n"
    z = str(t % 100)
    if len(z) == 1:
        z = "0" + z
    z = str(t // 100) + "." + z
    while len(z) < 10:
        z = " " + z
    kk = "total"
    while len(kk) < w:
        kk = kk + " "
    s = s + kk + z + "\n"
    LAST[mm] = s
    return s
