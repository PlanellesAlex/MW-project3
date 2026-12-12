import os
import shutil
import sys
import time

from docplex.cp.expression import CpoExpr
from docplex.cp.expression import interval_var
import docplex.cp.modeler as modeler
from docplex.cp.model import CpoModel
from docplex.cp.model import CpoIntervalVar

from rcpsp import RCPSP
from solver_result import SolveResult, relative_gap


def _ensure_cpoptimizer_on_path():
    """The cplex wheel ships the cpoptimizer executable next to python."""
    if shutil.which("cpoptimizer") is not None:
        return
    bindir = os.path.dirname(sys.executable)
    candidate = os.path.join(bindir, "cpoptimizer")
    if os.path.exists(candidate):
        os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")


class CpFormulation:
    def __init__(self, mdl: CpoModel, mk: CpoExpr, intervals: list[CpoIntervalVar]):
        self.mdl = mdl
        self.mk = mk
        self.intervals = intervals


def solve(cp_formulation: CpFormulation, time_limit: int, log_output: bool = False) -> SolveResult:
    _ensure_cpoptimizer_on_path()
    started = time.perf_counter()
    params = {
        "TimeLimit": time_limit,
        "Workers": 1,
        "LogVerbosity": "Normal" if log_output else "Quiet",
    }
    try:
        result = cp_formulation.mdl.solve(params=params)
        runtime = time.perf_counter() - started
    except Exception as exc:
        return SolveResult("cpo", "ERROR", runtime=time.perf_counter() - started,
                           message=str(exc).splitlines()[0][:300])

    raw_status = str(result.get_solve_status() or "Unknown").upper()
    status = {"OPTIMAL": "OPTIMAL", "FEASIBLE": "FEASIBLE",
              "INFEASIBLE": "INFEASIBLE"}.get(raw_status, "UNKNOWN")

    if status in ("OPTIMAL", "FEASIBLE"):
        objective = float(result.get_objective_value())
        bound = float(result.get_objective_bound())
        starts = [int(result.get_var_solution(iv).get_start()) for iv in cp_formulation.intervals]
        if status == "OPTIMAL":
            bound = objective
        return SolveResult("cpo", status, objective=objective, bound=bound,
                           gap=relative_gap(objective, bound), runtime=runtime,
                           starts=starts, message=raw_status)

    return SolveResult("cpo", status, runtime=runtime, message=raw_status)


def build_cp_formulation(rcpsp: RCPSP) -> CpFormulation:
    mdl = CpoModel(name="rcpsp_cpo")

    intervals = build_intervals(mdl, rcpsp)
    build_precedences(mdl, rcpsp, intervals)
    build_resource_constraints(mdl, rcpsp, intervals)
    mk = build_objective(mdl, intervals)

    return CpFormulation(mdl, mk, intervals)


def build_intervals(mdl: CpoModel, rcpsp: RCPSP) -> list[CpoIntervalVar]:
    intervals = []
    for i in range(0, rcpsp.num_tasks):
        duration = rcpsp.duration[i]
        latest_start = rcpsp.horizon - duration
        interval = mdl.interval_var(start=(0, latest_start),
                                    size=duration,
                                    end=(duration, rcpsp.horizon),
                                    name=f"task_{i}")
        intervals.append(interval)

    return intervals


def build_precedences(mdl: CpoModel, rcpsp: RCPSP, intervals: list[CpoIntervalVar]):
    for edge in rcpsp.precedences:
        pred, suc = edge
        mdl.add(modeler.end_before_start(intervals[pred], intervals[suc]))


def build_resource_constraints(mdl: CpoModel, rcpsp: RCPSP, intervals: list[CpoIntervalVar]):
    num_resources = len(rcpsp.capacity)
    for r in range(0, num_resources):
        capacity = rcpsp.capacity[r]
        demand_function = None
        for i in range(0, len(intervals)):
            requirement = rcpsp.requirements[i][r]
            if requirement == 0:
                continue
            task_demand = modeler.pulse(intervals[i], requirement)
            demand_function = task_demand if demand_function is None else demand_function + task_demand

        if demand_function is not None:
            mdl.add(demand_function <= capacity)


def build_objective(mdl: CpoModel, intervals: list[CpoIntervalVar]) -> CpoExpr:
    mk = modeler.max([modeler.end_of(interval) for interval in intervals])

    objective = modeler.minimize(mk)
    mdl.add(objective)

    return mk


def solve_instance(rcpsp: RCPSP, time_limit: int, log_output: bool = False) -> SolveResult:
    return solve(build_cp_formulation(rcpsp), time_limit, log_output=log_output)
