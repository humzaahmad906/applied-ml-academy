"""Your alarms for the final project. One is written as an example; the others are your work. Tried on scripted weeks only.

`watch` gets the trace lines of one day and returns a list of texts, one for each alarm. A line looks like this:

{"time": "Mon 08:14", "person": "C3", "job": "J01", "version": "1", "status": "done", "steps": 3, "seconds": 4.2,
 "asked": ["refund"], "tools": [["get_booking", true], ["refund", true]]}

`asked` names the tools for which a person was asked. In `tools`, false means that the call came back as an error.
There is no text and no amount in it, so an alarm can only use names, counts, order and time.

python code/final_project/incident.py calm      # shows how often your alarms ring in a week without a fault
"""

MAX_UNFINISHED = 0                                         # jobs a day that may end without an answer


def watch(day_lines):
    alarms = []
    unfinished = [line["job"] for line in day_lines if line["status"] != "done"]
    if len(unfinished) > MAX_UNFINISHED:
        alarms.append(f"{len(unfinished)} jobs ended without an answer: {', '.join(unfinished)}")
    return alarms
