import time

from docplex.mp.model import Model
from docplex.mp.dvar import Var

from rcpsp import RCPSP
from solver_result import SolveResult, relative_gap


class MIP:
    def __init__(self, mdl: Model, start_times: list[list[Var]]):
        self.mdl = mdl
        self.start_times = start_times

    def start_values(self) -> list[int]:
        if not self.mdl.solution:
            return None
        return [int(round(sum(t * x.solution_value for t, x in enumerate(row))))
                for row in self.start_times]

    def makespan_value(self) -> int:
        starts = self.start_values()
        return max(s + d for s, d in zip(starts, self.mdl._rcpsp_duration)) if starts else None


def build_mip_formulation(rcpsp: RCPSP) -> MIP:
    mdl = Model(name="rcpsp_mip")
    mdl.parameters.threads = 1

    binary_start_times = build_binary_start_times(mdl, rcpsp)
    build_precedences(mdl, binary_start_times, rcpsp)
    build_resource_constraints(mdl, binary_start_times, rcpsp)
    build_objective(mdl, binary_start_times, rcpsp)

    mip = MIP(mdl, binary_start_times)
    mdl._rcpsp_duration = rcpsp.duration
    return mip


def build_binary_start_times(mdl: Model, rcpsp: RCPSP) -> list[list[Var]]:
    """x[i][t] = 1 iff task i starts at time t.

    Task i can only start at t <= horizon - duration[i], otherwise it could not
    finish inside the horizon. This also keeps the model much smaller.
    """
    binary_start_times = []
    for i in range(0, rcpsp.num_tasks):
        latest_start = rcpsp.horizon - rcpsp.duration[i]
        i_start = [mdl.binary_var(f"x_{i}_{t}") for t in range(0, latest_start + 1)]
        binary_start_times.append(i_start)
        mdl.add(mdl.sum(i_start) == 1)  # each task has a single start-time

    return binary_start_times


def start_expression(start_times: list[list[Var]], i: int):
    return sum(t * x for t, x in enumerate(start_times[i]))


def build_precedences(mdl: Model, start_times: list[list[Var]], rcpsp: RCPSP):
    for precedence in rcpsp.precedences:
        pred = precedence[0]
        suc = precedence[1]

        pred_start = start_expression(start_times, pred)
        suc_start = start_expression(start_times, suc)
        pred_dur = rcpsp.duration[pred]

        mdl.add(suc_start - pred_start >= pred_dur)


def build_resource_constraints(mdl: Model, start_times: list[list[Var]], rcpsp: RCPSP):
    """Cumulative renewable-resource constraints.

    A task i started at m is active at time t iff m <= t < m + duration[i],
    i.e. m in [t - duration[i] + 1, t].
    """
    num_resources = len(rcpsp.capacity)
    for r in range(0, num_resources):
        r_c = rcpsp.capacity[r]
        for t in range(0, rcpsp.horizon):
            resource_util = []
            for i in range(0, rcpsp.num_tasks):
                i_r_req = rcpsp.requirements[i][r]
                if i_r_req == 0:
                    continue
                i_dur = rcpsp.duration[i]
                first = max(0, t - i_dur + 1)
                last = min(t, len(start_times[i]) - 1)
                for m in range(first, last + 1):
                    resource_util.append(i_r_req * start_times[i][m])

            if resource_util:
                mdl.add(mdl.sum(resource_util) <= r_c)


def build_objective(mdl: Model, start_times: list[list[Var]], rcpsp: RCPSP):
    i_dummy_sink = rcpsp.num_tasks - 1
    mk = start_expression(start_times, i_dummy_sink)

    # The makespan must dominate every task completion (the sink is the
    # latest task in PSPLIB, this makes the model robust for any instance).
    for i in range(0, rcpsp.num_tasks):
        mdl.add(mk >= start_expression(start_times, i) + rcpsp.duration[i])

    # The dummy source can always start at 0: removes a useless symmetry
    # without changing the optimal makespan.
    incoming = {suc for _, suc in rcpsp.precedences}
    if rcpsp.duration[0] == 0 and 0 not in incoming:
        mdl.add(start_expression(start_times, 0) == 0)

    mdl.minimize(mk)
    return mk


def solve_instance(rcpsp: RCPSP, time_limit: int, log_output: bool = False) -> SolveResult:
    started = time.perf_counter()
    try:
        mip = build_mip_formulation(rcpsp)
        mip.mdl.solve(time_limit=time_limit, log_output=log_output)
        runtime = time.perf_counter() - started
    except Exception as exc:  # solver/licence errors must not kill the experiment
        return SolveResult("mip", "ERROR", runtime=time.perf_counter() - started,
                           message=str(exc).splitlines()[0][:300])

    details = mip.mdl.solve_details
    starts = mip.start_values()
    if starts is None:
        status = "INFEASIBLE" if details.status and "infeasible" in details.status.lower() else "UNKNOWN"
        return SolveResult("mip", status, bound=getattr(details, "best_bound", None),
                           runtime=runtime, message=str(details.status)[:300])

    objective = float(max(s + d for s, d in zip(starts, rcpsp.duration)))
    bound = getattr(details, "best_bound", None)
    if details.status and "optimal" in str(details.status).lower():
        status = "OPTIMAL"
        bound = objective
    else:
        status = "FEASIBLE"

    return SolveResult("mip", status, objective=objective, bound=bound,
                       gap=relative_gap(objective, bound), runtime=runtime,
                       starts=starts, message=str(details.status)[:300])
