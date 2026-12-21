#  Copyright (c) 2025 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
import asyncio
import os
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
from pytest_cases import fixture, param_fixture, unpack_fixture

from discrete_optimization.datasets import DO_DEFAULT_DATAHOME_ENVVARNAME
from discrete_optimization.generic_tasks_tools.calendar_resource import (
    convert_calendar_to_availability_intervals,
)
from discrete_optimization.generic_tasks_tools.generic_scheduling_impl import (
    GenericSchedulingImplProblem,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.cpmpy.auto_allocation_impl import (
    GenericAllocationAutoCpmpyImplSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.cpmpy.auto_impl import (
    GenericSchedulingAutoCpmpyImplSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.cpsat.auto_allocation_impl import (
    GenericAllocationAutoCpSatImplSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.cpsat.auto_impl import (
    GenericSchedulingAutoCpSatImplSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.optal.auto_allocation_impl import (
    GenericAllocationAutoOptalImplSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.optal.auto_impl import (
    GenericSchedulingAutoOptalImplSolver,
)
from discrete_optimization.generic_tools.do_problem import ModeOptim
from discrete_optimization.generic_tools.do_solver import StatusSolver
from discrete_optimization.generic_tools.hub_solver.optal.optalcp_tools import (
    optalcp_available,
)


def pytest_configure(config):
    """Force ProactorEventLoop policy on Windows before any tests run."""
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())


@fixture
def fake_data_home(monkeypatch):
    data_home = "~/discrete_optimization_data_not_existing"
    monkeypatch.setenv(DO_DEFAULT_DATAHOME_ENVVARNAME, data_home)


# optal settings
@fixture
def optal_preview_only():
    # only preview version available => do not retrieve solutions
    return True


# generic scheduling cp solver
cp_framework = param_fixture("cp_framework", ["cpsat", "cpmpy", "optal"])


@fixture
def generic_scheduling_solver_cls_kwargs_check(cp_framework, optal_preview_only):
    kwargs = {}
    check_solution = True
    match cp_framework:
        case "cpsat":
            cls = GenericSchedulingAutoCpSatImplSolver
        case "cpmpy":
            cls = GenericSchedulingAutoCpmpyImplSolver
        case "optal":
            if not optalcp_available:
                pytest.skip("You need optalcp to test this solver.")
            cls = GenericSchedulingAutoOptalImplSolver
            if optal_preview_only:
                kwargs["do_not_retrieve_solutions"] = True
                check_solution = False
        case _:
            raise NotImplementedError()

    return cls, kwargs, check_solution


generic_solver_cls, generic_solver_kwargs, generic_solver_check_solution = (
    unpack_fixture(
        "generic_solver_cls, generic_solver_kwargs, generic_solver_check_solution",
        generic_scheduling_solver_cls_kwargs_check,
    )
)


@fixture
def generic_allocation_solver_cls_kwargs_check(cp_framework, optal_preview_only):
    kwargs = {}
    check_solution = True
    match cp_framework:
        case "cpsat":
            cls = GenericAllocationAutoCpSatImplSolver
        case "cpmpy":
            cls = GenericAllocationAutoCpmpyImplSolver
        case "optal":
            if not optalcp_available:
                pytest.skip("You need optalcp to test this solver.")
            cls = GenericAllocationAutoOptalImplSolver
            if optal_preview_only:
                kwargs["do_not_retrieve_solutions"] = True
                check_solution = False
        case _:
            raise NotImplementedError()

    return cls, kwargs, check_solution


(
    generic_allocation_solver_cls,
    generic_allocation_solver_kwargs,
    generic_allocation_solver_check_solution,
) = unpack_fixture(
    "generic_allocation_solver_cls, generic_allocation_solver_kwargs, generic_allocation_solver_check_solution",
    generic_allocation_solver_cls_kwargs_check,
)

# common fixtures for non-regression tests
NONREGRESSION_DB_SUFFIX = "_db.csv"


@fixture(scope="module")
def populate_nonregression_database(request) -> bool:
    """Whether to populate the non-regression database or compare test results to previous ones.

    To change the behaviour for a given test module, set a variable "POPULATE_NONREGRESSION_DATABASE" to False or True
    inside the module.

    """
    return getattr(request.module, "NONREGRESSION_POPULATE_DATABASE", False)


@fixture(scope="module")
def nonregression_database_filepath(request) -> str:
    return os.path.splitext(request.module.__file__)[0] + NONREGRESSION_DB_SUFFIX


@fixture(scope="module")
def nonregression_db(populate_nonregression_database, nonregression_database_filepath):
    if populate_nonregression_database:
        # create database from scratch
        with open(nonregression_database_filepath, "wt") as f:
            f.write("test_id,status,mode_optim,objective\n")
        return
    else:
        # read the database for comparison
        df = pd.read_csv(nonregression_database_filepath, index_col="test_id")
        if isinstance(df.objective.iloc[0], str):
            df.objective = df.objective.apply(eval)
        df.status = df.status.apply(lambda x: StatusSolver(x))
        df.mode_optim = df.mode_optim.apply(lambda x: ModeOptim(x))
        return df


@fixture(scope="module")
def nonregression_margin(request) -> float:
    """Margin allowed on objectives.

    Default to 5%, set variable "NONREGRESSION_MARGIN_OBJECTIVE" in test module to change it.

    """
    return getattr(request.module, "NONREGRESSION_MARGIN_OBJECTIVE", 0.05)


@fixture(scope="module")
def check_nonregression_fn(
    request,
    nonregression_db,
    nonregression_database_filepath,
    populate_nonregression_database,
    nonregression_margin,
):
    def _check_nonregression(
        test_id: str,
        status: StatusSolver,
        objective: float | int | tuple[float | int, ...],
        mode_optim: ModeOptim,
    ):
        # comparison with previous runs
        previous_mode_optim = nonregression_db.mode_optim[test_id]
        previous_objective = nonregression_db.objective[test_id]
        previous_status = nonregression_db.status[test_id]
        info = (
            f"current_run(status={status}, objective={objective})"
            f" vs stored_run(status={previous_status}, objective={previous_objective})"
        )

        if mode_optim != previous_mode_optim:
            raise RuntimeError(
                "mode_optim has changed between current and stored test runs!"
            )
        if previous_status == StatusSolver.OPTIMAL:
            # previous runs were optimal => new versions should be optimal with same objective value
            assert status == StatusSolver.OPTIMAL, info
            assert objective == previous_objective, info
        else:
            # previous runs not optimal => newer versions should be better than the previous objective + a margin
            assert status in [StatusSolver.OPTIMAL, StatusSolver.SATISFIED], info
            if mode_optim == ModeOptim.MAXIMIZATION:
                # take - objective to be as if minimizing the objective
                if isinstance(objective, tuple):
                    objective = tuple(-obj for obj in objective)
                    previous_objective = tuple(-obj for obj in previous_objective)
                else:
                    objective = -objective
                    previous_objective = -previous_objective
            if isinstance(objective, tuple):
                # multiobjectives: first objective components equal and then less than previous one + margin
                i = 0
                while objective[i] == previous_objective[i] and i < len(objective) - 1:
                    i += 1
                assert objective[i] <= previous_objective[
                    i
                ] + nonregression_margin * abs(previous_objective[i]), info
                # warning if improvement beyond margin
                if objective[i] < previous_objective[i] - nonregression_margin * abs(
                    previous_objective[i]
                ):
                    warnings.warn(
                        f"Test module: {request.module.__name__}, usecase: {test_id}, objective: {objective}. Objective improved beyond set margin!"
                    )
            else:
                # monoobjective: less than previous one + margin
                assert objective <= previous_objective + nonregression_margin * abs(
                    previous_objective
                ), info
                # warning if improvement beyond margin
                if objective < previous_objective - nonregression_margin * abs(
                    previous_objective
                ):
                    warnings.warn(
                        f"Test module: {request.module.__name__}, usecase: {test_id}, objective: {objective}. Objective improved beyond set margin!"
                    )

    def check_nonregression(
        test_id: str,
        status: StatusSolver,
        objective: float | int | tuple[float | int, ...],
        mode_optim: ModeOptim,
    ):
        csv_line = f'{test_id},{status.value},{mode_optim.value},"{objective}"'
        if populate_nonregression_database:
            # populate the non-regression database
            if status in [StatusSolver.OPTIMAL, StatusSolver.SATISFIED]:
                with open(nonregression_database_filepath, "at") as f:
                    f.write(csv_line + "\n")
            else:
                raise RuntimeError(f"Usecase: {test_id}, solver status: {status}")
        else:
            # comparison with previous runs
            try:
                _check_nonregression(
                    test_id=test_id,
                    status=status,
                    objective=objective,
                    mode_optim=mode_optim,
                )
            except Exception as e:
                error_msg = f"{e}\nCSV_LINE:{csv_line}"
                raise type(e)(error_msg)

    return check_nonregression


def enforce_as_a_preemptible_problem(
    problem: GenericSchedulingImplProblem,
    period=5,
    min_duration_per_subtask=2,
    nb_preemptions=2,
) -> None:
    """Update in-place a generic scheduling problem into a preemptible one.

    - add potential preemptions
    - update calendars to force necessity of preemption:
      insert every given period an interval of unavailability of same duration.

    """
    problem.nb_max_preemptions = {
        task: problem.get_nb_max_preemptions(task) + nb_preemptions
        for task in problem.tasks_list
        if not problem.is_task_calendar_preempted(task)
    }
    problem.min_duration_per_subtask = {
        task: min_duration_per_subtask for task in problem.tasks_list
    }
    horizon = problem.horizon
    new_horizon = 2 * horizon
    nb_periods = horizon // period + 1
    indices_in_new_calendar = [
        2 * i_period * period + i_in_period
        for i_period in range(nb_periods)
        for i_in_period in range(period)
    ][:horizon]
    new_calendars = {}
    for resource in problem.calendar_resources_list:
        calendar = problem.get_resource_calendar(resource=resource)
        new_calendar = np.zeros(new_horizon)
        new_calendar[indices_in_new_calendar] = calendar
        new_calendars[resource] = new_calendar

    problem.horizon = new_horizon
    problem.non_skill_cumulative_resources = {
        res: convert_calendar_to_availability_intervals(
            new_calendars[res], horizon=new_horizon
        )
        for res in problem.non_skill_cumulative_resources
    }
    problem.unary_resources_availabilities = {
        ur: [
            (start, end)
            for start, end, value in convert_calendar_to_availability_intervals(
                new_calendars[ur], horizon=new_horizon
            )
        ]
        for ur in problem.unary_resources_list
    }


@fixture
def update_as_preemptible_fn():
    return enforce_as_a_preemptible_problem
