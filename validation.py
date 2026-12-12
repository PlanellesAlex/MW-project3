from rcpsp import RCPSP


def validate_schedule(rcpsp: RCPSP, starts: list[int] | None,
                      max_errors: int = 5) -> list[str]:
    """Check a candidate schedule against precedence, resource and horizon constraints.

    Returns a (possibly empty) list of human-readable violations.
    """
    if starts is None:
        return ["no schedule returned"]
    if len(starts) != rcpsp.num_tasks:
        return [f"expected {rcpsp.num_tasks} start times, got {len(starts)}"]

    errors: list[str] = []

    def report(message: str):
        if len(errors) < max_errors:
            errors.append(message)

    for i, start in enumerate(starts):
        if start < 0 or start + rcpsp.duration[i] > rcpsp.horizon:
            report(f"task {i} outside horizon: start={start} duration={rcpsp.duration[i]}")

    for pred, suc in rcpsp.precedences:
        if starts[suc] < starts[pred] + rcpsp.duration[pred]:
            report(f"precedence violated: {pred} -> {suc} "
                   f"(start {starts[suc]} < {starts[pred]}+{rcpsp.duration[pred]})")

    for r, capacity in enumerate(rcpsp.capacity):
        for t in range(rcpsp.horizon):
            usage = sum(rcpsp.requirements[i][r]
                        for i in range(rcpsp.num_tasks)
                        if starts[i] <= t < starts[i] + rcpsp.duration[i])
            if usage > capacity:
                report(f"resource {r} overloaded at t={t}: {usage} > {capacity}")
                break

    return errors


def makespan(rcpsp: RCPSP, starts: list[int]) -> int:
    return max(start + duration for start, duration in zip(starts, rcpsp.duration))
