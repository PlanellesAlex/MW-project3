import time

from ortools.sat.python import cp_model

from rcpsp import RCPSP
from solver_result import SolveResult, relative_gap


class OrToolsFormulation:
    def __init__(self, mdl: cp_model.CpModel, mk: cp_model.IntVar,
                 intervals: list[cp_model.IntervalVar]):
        self.mdl = mdl
        self.mk = mk
        self.intervals = intervals


def solve(or_formulation: OrToolsFormulation, time_limit: int,
          log_output: bool = False, seed: int = 0) -> SolveResult:
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = seed
    solver.parameters.log_search_progress = log_output

    started = time.perf_counter()
    status = solver.Solve(or_formulation.mdl)
    runtime = time.perf_counter() - started

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        objective = float(solver.ObjectiveValue())
        bound = float(solver.BestObjectiveBound())
        starts = [int(solver.Value(iv.StartExpr())) for iv in or_formulation.intervals]
        mapped = "OPTIMAL" if status == cp_model.OPTIMAL else "FEASIBLE"
        if mapped == "OPTIMAL":
            bound = objective
        return SolveResult("cpsat", mapped, objective=objective, bound=bound,
                           gap=relative_gap(objective, bound), runtime=runtime,
                           starts=starts, message=solver.StatusName(status))

    mapped = {cp_model.INFEASIBLE: "INFEASIBLE",
              cp_model.MODEL_INVALID: "ERROR"}.get(status, "UNKNOWN")
    return SolveResult("cpsat", mapped, runtime=runtime, message=solver.StatusName(status))


def build_or_tools_formulation(rcpsp: RCPSP) -> OrToolsFormulation:
    mdl = cp_model.CpModel()

    intervals = build_intervals(mdl, rcpsp)
    build_precedences(mdl, rcpsp, intervals)
    build_resource_constraints(mdl, rcpsp, intervals)
    mk = build_objective(mdl, intervals, rcpsp.horizon)

    return OrToolsFormulation(mdl, mk, intervals)


def build_intervals(mdl: cp_model.CpModel, rcpsp: RCPSP) -> list[cp_model.IntervalVar]:
    intervals = []
    for i in range(0, rcpsp.num_tasks):
        duration = rcpsp.duration[i]
        start = mdl.NewIntVar(0, rcpsp.horizon - duration, f"start_{i}")
        end = mdl.NewIntVar(duration, rcpsp.horizon, f"end_{i}")
        interval = mdl.NewIntervalVar(start, duration, end, f"task_{i}")
        intervals.append(interval)

    return intervals


def build_precedences(mdl: cp_model.CpModel, rcpsp: RCPSP,
                      intervals: list[cp_model.IntervalVar]):
    for edge in rcpsp.precedences:
        pred, suc = edge
        mdl.Add(intervals[pred].EndExpr() <= intervals[suc].StartExpr())


def build_resource_constraints(mdl: cp_model.CpModel, rcpsp: RCPSP,
                               intervals: list[cp_model.IntervalVar]):
    num_resources = len(rcpsp.capacity)
    for r in range(0, num_resources):
        demands = [rcpsp.requirements[i][r] for i in range(len(intervals))]
        mdl.AddCumulative(intervals, demands, rcpsp.capacity[r])


def build_objective(mdl: cp_model.CpModel, intervals: list[cp_model.IntervalVar],
                    horizon: int) -> cp_model.IntVar:
    mk = mdl.NewIntVar(0, horizon, "makespan")
    for interval in intervals:
        mdl.Add(mk >= interval.EndExpr())

    mdl.Minimize(mk)
    return mk


def solve_instance(rcpsp: RCPSP, time_limit: int, log_output: bool = False,
                   seed: int = 0) -> SolveResult:
    return solve(build_or_tools_formulation(rcpsp), time_limit,
                 log_output=log_output, seed=seed)
