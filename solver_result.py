from dataclasses import dataclass, field


@dataclass
class SolveResult:
    """Unified result returned by every solver wrapper."""

    solver: str
    status: str  # OPTIMAL | FEASIBLE | INFEASIBLE | UNKNOWN | ERROR
    objective: float | None = None
    bound: float | None = None
    gap: float | None = None
    runtime: float = 0.0
    starts: list[int] | None = None
    message: str = ""

    def as_row(self) -> dict:
        return {
            "solver": self.solver,
            "status": self.status,
            "objective": self.objective,
            "bound": self.bound,
            "gap": self.gap,
            "runtime": round(self.runtime, 3),
            "message": self.message,
        }


def relative_gap(objective: float | None, bound: float | None) -> float | None:
    """Relative optimality gap (UB - LB) / UB, clamped to [0, 1]."""
    if objective is None or bound is None:
        return None
    if objective <= 0:
        return 0.0 if bound >= objective else None
    gap = (objective - bound) / objective
    return max(0.0, min(1.0, gap))
