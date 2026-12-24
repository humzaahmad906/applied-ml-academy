"""Final project 11.34. The three steps were tried on the example brief. No real company's data was used.

Fennick Home is an invented company. Every number in brief.json is an example.

    python code/final_project/project.py brief               redo the sums of the brief
    python code/final_project/project.py plan code/final_project/my_plan.json   check a plan against the limits
    python code/final_project/project.py money code/final_project/my_plan.json  payback of each choice, in three versions
    python code/final_project/project.py plan code/final_project/my_month.json --brief code/final_project/month_three.json   the same with other limits
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from breakeven_lab import cumulative, payback_month  # noqa: E402
from sums_lab import machines, monthly_cost  # noqa: E402

MONTHS = 36
# name: (weeks are multiplied by, savings are multiplied by)
VERSIONS = {"good": (1.0, 1.25), "middle": (1.0, 1.0), "bad": (1.5, 0.5)}


def launch_totals(brief: dict) -> dict[str, int]:
    """Weeks spent in each stage by all launches of last year."""
    totals: dict[str, int] = {}
    for row in brief["teams"]:
        for stage, weeks in brief["launch_weeks"][row["way"]].items():
            totals[stage] = totals.get(stage, 0) + weeks * row["launches"]
    return totals


def bill(brief: dict) -> dict[str, float]:
    """Dollars a month for each way of serving."""
    parts = brief["bill"]
    return {
        "gpu": monthly_cost(parts["gpu"]["machines"], parts["gpu"]["dollars_per_hour"]),
        "web": monthly_cost(parts["web"]["machines"], parts["web"]["dollars_per_hour"]),
        "nightly": parts["nightly"]["dollars"],
        "api": parts["api"]["requests"] * parts["api"]["dollars_per_request"],
    }


def limits(brief: dict) -> tuple[float, float]:
    """Engineer-weeks that may be planned, and cash."""
    weeks = brief["engineers"] * brief["useful_weeks_each"] * brief["share_you_may_plan"]
    return weeks, brief["cash_limit"]


def check_plan(plan: dict, brief: dict) -> list[str]:
    """Return every problem found. An empty list means that the plan fits."""
    problems = []
    jobs = brief["jobs"]
    done = [job["id"] for job in plan["do"]]
    refused = [job["id"] for job in plan["refuse"]]
    for name in jobs:
        count = done.count(name) + refused.count(name)
        if count != 1:
            problems.append(f"{name}: must appear once, under do or under refuse")
    for name in done + refused:
        if name not in jobs:
            problems.append(f"{name}: not a job in the brief")
    for job in plan["do"]:
        asked = jobs.get(job["id"])
        smaller = asked and (job["weeks"] < asked["weeks"] or job["cash"] < asked["cash"])
        if smaller and not job.get("left_out", "").strip():
            problems.append(f"{job['id']}: smaller than asked, so say what is left out")
    for job in plan["refuse"]:
        for field in ("why", "who_tells_them", "look_again_when"):
            if not job.get(field, "").strip():
                problems.append(f"{job['id']}: refused without '{field}'")
    if not refused:
        problems.append("nothing is refused")
    if "gpu_pool" in done and "vendor" in done:
        problems.append("gpu_pool and vendor do the same work: choose one or neither")
    max_weeks, max_cash = limits(brief)
    weeks = sum(job["weeks"] for job in plan["do"])
    cash = sum(job["cash"] for job in plan["do"])
    if weeks > max_weeks:
        problems.append(f"{weeks} engineer-weeks planned, {max_weeks:.0f} allowed")
    if cash > max_cash:
        problems.append(f"${cash:,} of cash planned, ${max_cash:,} allowed")
    return problems


def payback(option: dict, week_cost: float, version: str = "middle") -> int | None:
    """Month in which the option has paid for itself, building time included."""
    more_weeks, more_saving = VERSIONS[version]
    one_time = option["weeks"] * more_weeks * week_cost + option["cash"]
    build = math.ceil(option["build_months"] * more_weeks)
    saving = option["saves_a_month"] * more_saving
    new = cumulative(one_time, [0.0] * build + [-saving] * (MONTHS - build))
    return payback_month(new, cumulative(0.0, [0.0] * MONTHS))


def show_brief(brief: dict) -> None:
    print("models:", sum(row["models"] for row in brief["teams"]))
    launches = sum(row["launches"] for row in brief["teams"])
    stages = launch_totals(brief)
    total = sum(stages.values())
    print(f"launches: {launches}, average weeks: {total / launches:.1f}")
    for stage, weeks in stages.items():
        print(f"  {stage}: {weeks} weeks, {weeks / total:.0%}")
    parts = bill(brief)
    for way, dollars in parts.items():
        print(f"  {way}: ${dollars:,.0f} a month")
    print(f"bill: ${sum(parts.values()):,.0f} a month")
    limit = brief["gpu_tested_limit"]
    print("GPU machines, each model alone:", sum(machines(p, limit) for p in brief["gpu_peaks"]))
    print("GPU machines, one pool:", machines(sum(brief["gpu_peaks"]), limit))
    asked_weeks = sum(job["weeks"] for job in brief["jobs"].values())
    asked_cash = sum(job["cash"] for job in brief["jobs"].values())
    max_weeks, max_cash = limits(brief)
    print(f"asked for: {asked_weeks} weeks and ${asked_cash:,}")
    print(f"allowed: {max_weeks:.0f} weeks and ${max_cash:,}")


def show_plan(plan: dict, brief: dict) -> None:
    problems = check_plan(plan, brief)
    for problem in problems:
        print("-", problem)
    print("DOES NOT FIT" if problems else "FITS THE LIMITS")


def show_money(plan: dict, brief: dict) -> None:
    for option in plan["money"]:
        print(option["name"])
        for version in VERSIONS:
            month = payback(option, brief["week_cost"], version)
            print(f"  {version}:", f"month {month}" if month else f"not within {MONTHS} months")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["brief", "plan", "money"])
    parser.add_argument("file", nargs="?", default=str(HERE / "my_plan.json"))
    parser.add_argument("--brief", default=str(HERE / "brief.json"), help="limits and jobs for plan and money")
    args = parser.parse_args()
    if args.step == "brief":
        args.brief = HERE / "brief.json"       # only this file has the teams and the bill
    brief = json.loads(Path(args.brief).read_text(encoding="utf-8"))
    if args.step == "brief":
        show_brief(brief)
        return
    plan = json.loads(Path(args.file).read_text(encoding="utf-8"))
    (show_plan if args.step == "plan" else show_money)(plan, brief)


if __name__ == "__main__":
    main()
