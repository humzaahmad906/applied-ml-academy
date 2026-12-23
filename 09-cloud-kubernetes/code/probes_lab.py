"""Lab for lesson 9.21. The four settings have not been compared yet: only the functions were checked on toy inputs.

    python probes_lab.py                 a rolling update under four settings
    python probes_lab.py --load 20       the same with a model that loads in 20 seconds

A small model of Kubernetes in steps of one second. There is no randomness: requests are
spread evenly, so losses are averages and can be fractions. It leaves out nodes, image
pulls, retries by the client, and the time a killed container needs to end.
"""

import argparse
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Probe:
    period: int = 10            # seconds between two checks
    failures: int = 3           # failures in a row before Kubernetes acts


@dataclass(frozen=True)
class Setting:
    startup: Probe | None = None
    liveness: Probe | None = None
    readiness: bool = False
    drain: int = 0              # seconds the pod keeps serving after SIGTERM
    grace: int = 30             # seconds between SIGTERM and SIGKILL


@dataclass
class Pod:
    new: bool
    started: int                                    # second at which the pod was created
    ready: int | None                               # second at which the model is loaded, or None
    kills: list[int] = field(default_factory=list)  # seconds at which a probe killed it
    stopped: int | None = None                      # second of SIGTERM


def probe_budget(probe):
    """Seconds that a container surely gets, and at most gets, before it is killed.

    It depends on when the first check falls: at once, or after one full period.
    """
    return (probe.failures - 1) * probe.period, probe.failures * probe.period


def start_pod(load, setting, horizon, answers_while_loading=False):
    """Return (second at which the model is loaded or None, seconds of the kills).

    Until the model is loaded, the server does not answer a probe, unless
    `answers_while_loading`. After each kill, loading starts again from zero.
    """
    probe = setting.startup or setting.liveness
    limit = None if probe is None or answers_while_loading else probe_budget(probe)[1]
    if limit is None or load < limit:
        return (load if load < horizon else None), []
    kills, clock, wait = [], 0, 10
    while clock + limit < horizon:
        clock += limit
        kills.append(clock)
        if len(kills) > 1:                          # the first restart is at once
            clock += wait
            wait = min(300, wait * 2)
    return None, kills


def rolling_update(setting, load, pods=4, surge=1, unavailable=0, rate=50.0, request=2,
                   notice=2, horizon=1200):
    """Replace all pods by new ones under steady traffic.

    `notice` is the time until the routers stop sending to a pod that is being stopped.
    Returns the lost requests per reason, the second at which the update was complete
    (None if never), the number of kills by probes, and the lowest number of pods that could answer.
    """
    fleet = [Pod(new=False, started=-1, ready=-1) for _ in range(pods)]
    lost = {"model not loaded": 0.0, "port closed": 0.0, "cut off": 0.0, "no pod": 0.0}
    finished, lowest = None, pods
    for now in range(horizon):
        def loaded(pod):
            return pod.ready is not None and pod.ready <= now

        def counts(pod):                            # what Kubernetes believes
            return pod.stopped is None and (loaded(pod) or not setting.readiness)

        # The Deployment: first add new pods, then stop old ones, within both limits.
        running = [pod for pod in fleet if pod.stopped is None]
        fresh = sum(pod.new for pod in running)
        for _ in range(min(pods - fresh, pods + surge - len(running))):
            after, kills = start_pod(load, setting, horizon - now)
            fleet.append(Pod(True, now, None if after is None else now + after,
                             [now + kill for kill in kills]))
        spare = sum(counts(pod) for pod in fleet) - (pods - unavailable)
        for pod in [pod for pod in fleet if not pod.new and pod.stopped is None][:max(0, spare)]:
            pod.stopped = now
        fleet = [pod for pod in fleet if pod.stopped is None or now < pod.stopped + setting.grace]
        if finished is None and all(pod.new and counts(pod) for pod in fleet if pod.stopped is None):
            finished = now

        # The routers: they send to every pod on their list, in equal shares.
        listed = [pod for pod in fleet if counts(pod)
                  or (pod.stopped is not None and now < pod.stopped + notice)]
        if not listed:
            lost["no pod"] += rate
        for pod in listed:
            reason = None
            if not loaded(pod):
                reason = "model not loaded"
            elif pod.stopped is not None:
                if now >= pod.stopped + min(setting.drain, setting.grace):
                    reason = "port closed"
                elif now + request > pod.stopped + setting.grace:
                    reason = "cut off"
            if reason:
                lost[reason] += rate / len(listed)
        lowest = min(lowest, sum(loaded(pod) and pod.stopped is None for pod in fleet))
    kills = sum(1 for pod in fleet for moment in pod.kills if moment < horizon)
    return lost, finished, kills, lowest


LIVE = Probe(period=10, failures=3)
SETTINGS = {
    "1 no probes": Setting(),
    "2 liveness and readiness": Setting(liveness=LIVE, readiness=True),
    "3 startup probe added": Setting(startup=Probe(10, 30), liveness=LIVE, readiness=True),
    "4 draining added": Setting(startup=Probe(10, 30), liveness=LIVE, readiness=True, drain=5),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--load", type=int, default=150, help="seconds to load the model")
    parser.add_argument("--rate", type=float, default=50, help="requests per second, all pods together")
    parser.add_argument("--notice", type=int, default=2, help="seconds until the routers notice a stop")
    parser.add_argument("--unavailable", type=int, default=0, help="maxUnavailable")
    args = parser.parse_args()

    for name, setting in SETTINGS.items():
        lost, finished, kills, lowest = rolling_update(
            setting, args.load, rate=args.rate, notice=args.notice, unavailable=args.unavailable)
        reasons = ", ".join(f"{reason} {count:.0f}" for reason, count in lost.items() if count)
        done = "never complete" if finished is None else f"complete after {finished} s"
        print(f"{name}\n  lost {sum(lost.values()):.0f} ({reasons or 'none'})\n"
              f"  {done}, killed by probes {kills} times, never fewer than {lowest} pods that can answer")


if __name__ == "__main__":
    main()
