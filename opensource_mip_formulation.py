import time

from ortools.linear_solver import pywraplp

from rcpsp import RCPSP
from solver_result import SolveResult, relative_gap


class OpenSourceMIP:
    def __init__(self, solver: pywraplp.Solver, start_times: list[list[pywraplp.Variable]]):
        self.solver = solver
        self.start_times = start_times

    def start_values(self) -> list[int] | None:
        if not self.start_times:
            return None
        return [int(round(sum(t * var.solution_value()
                               for t, var in enumerate(row))))
                for row in self.start_times]


def build_mip_formulation(rcpsp: RCPSP, backend: str = "HIGHS") -> OpenSourceMIP:
    solver = pywraplp.Solver.CreateSolver(backend)
    if solver is None:
        raise RuntimeError(f"MIP backend {backend!r} is not available")

    start_times = build_binary_start_times(solver, rcpsp)
    build_precedences(solver, start_times, rcpsp)
    build_resource_constraints(solver, start_times, rcpsp)
    build_objective(solver, start_times, rcpsp)

    return OpenSourceMIP(solver, start_times)


def build_binary_start_times(solver, rcpsp: RCPSP):
    start_times = []
    for i in range(rcpsp.num_tasks):
        latest = rcpsp.horizon - rcpsp.duration[i]
        row = [solver.IntVar(0, 1, f"x_{i}_{t}") for t in range(latest + 1)]
        solver.Add(solver.Sum(row) == 1)
        start_times.append(row)
    return start_times


def start_expression(start_times, i):
    return sum(t * var for t, var in enumerate(start_times[i]))


def build_precedences(solver, start_times, rcpsp: RCPSP):
    for pred, suc in rcpsp.precedences:
        solver.Add(start_expression(start_times, suc)
                   - start_expression(start_times, pred) >= rcpsp.duration[pred])


def build_resource_constraints(solver, start_times, rcpsp: RCPSP):
    for r in range(len(rcpsp.capacity)):
        capacity = rcpsp.capacity[r]
        for t in range(rcpsp.horizon):
            terms = []
            for i in range(rcpsp.num_tasks):
                requirement = rcpsp.requirements[i][r]
                if requirement == 0:
                    continue
                duration = rcpsp.duration[i]
                first = max(0, t - duration + 1)
                last = min(t, len(start_times[i]) - 1)
                for m in range(first, last + 1):
                    terms.append(requirement * start_times[i][m])
            if terms:
                solver.Add(solver.Sum(terms) <= capacity)


def build_objective(solver, start_times, rcpsp: RCPSP):
    sink = rcpsp.num_tasks - 1
    mk = start_expression(start_times, sink)
    for i in range(rcpsp.num_tasks):
        solver.Add(mk >= start_expression(start_times, i) + rcpsp.duration[i])

    incoming = {suc for _, suc in rcpsp.precedences}
    if rcpsp.duration[0] == 0 and 0 not in incoming:
        solver.Add(start_expression(start_times, 0) == 0)

    solver.Minimize(mk)
    return mk


def solve_instance(rcpsp: RCPSP, time_limit: int, backend: str = "HIGHS",
                   log_output: bool = False) -> SolveResult:
    solver_name = f"mip_{backend.lower()}"
    started = time.perf_counter()
    try:
        mip = build_mip_formulation(rcpsp, backend)
    except Exception as exc:
        return SolveResult(solver_name, "ERROR", runtime=time.perf_counter() - started,
                           message=str(exc)[:300])

    solver = mip.solver
    solver.SetTimeLimit(int(time_limit * 1000))
    if not log_output:
        solver.SuppressOutput()

    status = solver.Solve()
    runtime = time.perf_counter() - started

    if status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        starts = mip.start_values()
        objective = float(max(s + d for s, d in zip(starts, rcpsp.duration)))
        try:
            bound = float(solver.Objective().BestBound())
        except Exception:
            bound = None
        mapped = "OPTIMAL" if status == pywraplp.Solver.OPTIMAL else "FEASIBLE"
        if mapped == "OPTIMAL":
            bound = objective
        return SolveResult(solver_name, mapped, objective=objective, bound=bound,
                           gap=relative_gap(objective, bound), runtime=runtime,
                           starts=starts, message="OPTIMAL" if mapped == "OPTIMAL" else "FEASIBLE")

    if status == pywraplp.Solver.INFEASIBLE:
        return SolveResult(solver_name, "INFEASIBLE", runtime=runtime, message="INFEASIBLE")
    return SolveResult(solver_name, "UNKNOWN", runtime=runtime, message=f"status {status}")
