import os

import pytest

from rcpsp import read_from_psplib_file, critical_path_length
from validation import validate_schedule, makespan
import cp_formulation
import ortools_formulation

INSTANCE = os.path.join(os.path.dirname(__file__), "..", "resources", "j30", "j301_1.sm")


@pytest.fixture(scope="module")
def instance():
    return read_from_psplib_file(INSTANCE)


def test_parser(instance):
    assert instance.num_tasks == 32
    assert len(instance.capacity) == 4
    assert instance.duration[0] == 0 and instance.duration[-1] == 0
    assert instance.horizon > 0


def test_critical_path_lower_bound(instance):
    # The PSPLIB header of j301_1 reports MPM-Time = 38, the critical path.
    assert critical_path_length(instance) == 38


def test_validate_detects_bad_schedule(instance):
    starts = [0] * instance.num_tasks
    assert validate_schedule(instance, starts)


@pytest.mark.parametrize("solve", [
    lambda inst: cp_formulation.solve_instance(inst, 10),
    lambda inst: ortools_formulation.solve_instance(inst, 10),
])
def test_solver_finds_valid_schedule(instance, solve):
    result = solve(instance)
    assert result.status in ("OPTIMAL", "FEASIBLE")
    assert not validate_schedule(instance, result.starts)
    assert makespan(instance, result.starts) == result.objective
    assert result.objective >= critical_path_length(instance)
