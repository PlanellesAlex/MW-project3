"""Experiment runner for the RCPSP solver comparison.

Examples
--------
    # quick pilot
    .venv/bin/python main.py --sets j30 --time-limits 10 --solvers cpo,cpsat,mip_highs

    # full experiment matrix
    .venv/bin/python main.py --sets j30,j60,j90,j120 --time-limits 10,120

    # resume an interrupted run / re-run everything
    .venv/bin/python main.py --resume        # skips rows already in the CSV
    .venv/bin/python main.py --no-resume     # starts from scratch
"""
import argparse
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

from rcpsp import read_from_psplib_file, critical_path_length
from validation import validate_schedule, makespan
import write_output

RESULT_COLUMNS = ["instance", "size", "solver", "time_limit", "seed", "status",
                  "objective", "bound", "gap", "runtime", "valid", "violations",
                  "lower_bound", "message"]

DEFAULT_SOLVERS = "cpo,cpsat,mip_highs"


def solve_one(task: dict) -> dict:
    """Solve a single instance with a single solver/time-limit configuration."""
    solver_name = task["solver"]
    rcpsp = read_from_psplib_file(task["path"])

    try:
        if solver_name == "cpo":
            import cp_formulation
            result = cp_formulation.solve_instance(rcpsp, task["time_limit"])
        elif solver_name == "cpsat":
            import ortools_formulation
            result = ortools_formulation.solve_instance(rcpsp, task["time_limit"], seed=task["seed"])
        elif solver_name == "mip_highs":
            import opensource_mip_formulation
            result = opensource_mip_formulation.solve_instance(rcpsp, task["time_limit"])
        elif solver_name == "mip_cplex":
            import mip_formulation
            result = mip_formulation.solve_instance(rcpsp, task["time_limit"])
        else:
            raise ValueError(f"unknown solver {solver_name!r}")
    except Exception:
        return row_for(task, status="ERROR", message=traceback.format_exc(limit=1).splitlines()[-1],
                       lower_bound=critical_path_length(rcpsp))

    violations = validate_schedule(rcpsp, result.starts) if result.starts is not None else []
    if result.starts is not None and result.objective is not None:
        recomputed = makespan(rcpsp, result.starts)
        if abs(recomputed - result.objective) > 1e-6:
            violations.append(f"objective mismatch: reported {result.objective}, schedule {recomputed}")
    valid = "yes" if result.starts is not None and not violations else "no"

    return row_for(task, status=result.status, objective=result.objective,
                   bound=result.bound, gap=result.gap, runtime=result.runtime,
                   valid=valid, violations="; ".join(violations),
                   lower_bound=critical_path_length(rcpsp), message=result.message)


def row_for(task: dict, **values) -> dict:
    row = {column: "" for column in RESULT_COLUMNS}
    row.update(instance=task["instance"], size=task["size"], solver=task["solver"],
               time_limit=task["time_limit"], seed=task["seed"])
    row.update({key: values.get(key, "") for key in RESULT_COLUMNS
                if key in values})
    return row


def build_tasks(args) -> list[dict]:
    tasks = []
    for size in args.sets.split(","):
        directory = os.path.join(args.resources, size)
        files = sorted(name for name in os.listdir(directory) if name.endswith(".sm"))
        if args.instances:
            files = files[:args.instances]
        for name in files:
            for solver in args.solvers.split(","):
                for time_limit in [int(t) for t in args.time_limits.split(",")]:
                    tasks.append({"instance": name[:-3], "size": size, "solver": solver,
                                  "time_limit": time_limit, "seed": args.seed,
                                  "path": os.path.join(directory, name)})
    return tasks


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sets", default="j30,j60,j90,j120")
    parser.add_argument("--instances", type=int, default=0,
                        help="only the first N instances per set (0 = all)")
    parser.add_argument("--solvers", default=DEFAULT_SOLVERS,
                        help="comma separated: cpo,cpsat,mip_highs,mip_cplex")
    parser.add_argument("--time-limits", default="10,120")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--resources", default="resources")
    parser.add_argument("--output", default="output/results.csv")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    tasks = build_tasks(args)

    key_columns = ["instance", "solver", "time_limit", "seed"]
    write_output.initialize_csv(args.output, RESULT_COLUMNS, append=args.resume)
    done = write_output.read_existing_keys(args.output, key_columns) if args.resume else set()
    tasks = [task for task in tasks
             if (task["instance"], task["solver"], str(task["time_limit"]),
                 str(task["seed"])) not in done]

    print(f"{len(tasks)} runs to execute ({len(done)} already done) with {args.workers} workers",
          flush=True)
    if not tasks:
        return

    started = time.perf_counter()
    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(solve_one, task) for task in tasks]
        for future in as_completed(futures):
            row = future.result()
            write_output.append_to_csv(args.output, [row[column] for column in RESULT_COLUMNS])
            completed += 1
            if completed % 10 == 0 or completed == len(tasks):
                elapsed = time.perf_counter() - started
                print(f"  {completed}/{len(tasks)} done in {elapsed:6.1f}s "
                      f"(last: {row['instance']} {row['solver']} {row['time_limit']}s "
                      f"-> {row['status']} {row['objective']})", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
