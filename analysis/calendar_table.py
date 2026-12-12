"""Optional calendar study: map working-hour makespans to Monday-Friday 09:00-17:00 time.

Usage:
    .venv/bin/python analysis/calendar_table.py --input output/results.csv
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from working_calendar import calendar_makespan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="output/results.csv")
    parser.add_argument("--outdir", default="output/analysis")
    parser.add_argument("--sizes", default="j30",
                        help="comma separated instance sets shown in the table (default j30)")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    wanted = args.sizes.split(",")
    df = pd.read_csv(args.input)
    df = df[df["status"].isin(["OPTIMAL", "FEASIBLE"]) & df["size"].isin(wanted)]
    df["objective"] = pd.to_numeric(df["objective"], errors="coerce")
    best = df.groupby(["instance", "size"])["objective"].min().reset_index()

    rows = []
    for _, row in best.sort_values(["size", "instance"]).iterrows():
        info = calendar_makespan(int(row["objective"]))
        rows.append({
            "instance": row["instance"],
            "size": row["size"],
            "makespan_working_hours": int(row["objective"]),
            "calendar_finish": info["finish"].strftime("%a %d %b %Y %H:%M"),
            "calendar_elapsed_hours": info["calendar_hours"],
        })
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(args.outdir, "calendar_makespans.csv"), index=False)

    lines = [r"\begin{tabular}{llrrrl}", r"\toprule",
             r"Instance & Set & Makespan (work h) & Calendar elapsed (h) & Finish (Mon 09:00 start) \\",
             r"\midrule"]
    for _, row in table.iterrows():
        instance_tex = str(row['instance']).replace('_', r'\_')
        lines.append(f"{instance_tex} & {row['size']} & {row['makespan_working_hours']} & "
                     f"{row['calendar_elapsed_hours']:.0f} & "
                     f"{row['calendar_finish']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(args.outdir, "table_calendar.tex"), "w") as file:
        file.write("\n".join(lines))

    print(table.to_string(index=False))
    print(f"\nwritten to {args.outdir}/table_calendar.tex")


if __name__ == "__main__":
    main()
