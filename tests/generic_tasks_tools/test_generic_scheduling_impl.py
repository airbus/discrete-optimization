#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.

#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from __future__ import annotations

import logging

from pytest import fixture

from discrete_optimization.generic_tasks_tools.generic_scheduling_impl import (
    GenericSchedulingImplProblem,
    GenericSchedulingImplSolution,
)
from discrete_optimization.generic_tasks_tools.generic_scheduling_utils import (
    Objective,
    RawSolution,
    SubTaskVariable,
    TaskVariable,
)
from discrete_optimization.generic_tasks_tools.multimode import ModeConstraintType
from discrete_optimization.generic_tasks_tools.objectives.allocated_tasks import (
    AllocatedTasksObjective,
)
from discrete_optimization.generic_tasks_tools.objectives.allocation_cost import (
    AllocationCostComputer,
    AllocationCostComputerMultimode,
)
from discrete_optimization.generic_tasks_tools.objectives.makespan import (
    MakespanObjectiveComputer,
)
from discrete_optimization.generic_tasks_tools.objectives.mode_cost import (
    ModeCostComputer,
)
from discrete_optimization.generic_tasks_tools.objectives.objective_computer import (
    ObjectiveComputer,
)
from discrete_optimization.generic_tasks_tools.objectives.preemptive import (
    NbPreemptionsObjectiveComputer,
)
from discrete_optimization.generic_tasks_tools.objectives.resource_levels import (
    CalendarRenewableResourceLevelObjectiveComputer,
    NonRenewableResourceLevelObjectiveComputer,
)
from discrete_optimization.generic_tasks_tools.objectives.soft_time_penalty import (
    SoftTimePenaltyComputer,
)
from discrete_optimization.generic_tasks_tools.objectives.unary_resource_used import (
    UnaryResourcesUsedComputer,
)


@fixture
def problem_wo_skills():
    class CustomComputer(ObjectiveComputer):
        def compute_objective(self, solution: GenericSchedulingImplSolution):
            return solution.compute_nb_tasks_allocated() - solution.get_max_end_time()

        @staticmethod
        def get_objective_name() -> str:
            return Objective.CUSTOM

    return GenericSchedulingImplProblem(
        horizon=10,
        durations_per_mode={
            "task-1": {
                0: 1,
                1: 3,
            },
            "task-2": {
                0: 4,
            },
        },
        resource_consumptions={
            "task-1": {
                0: {
                    "non_renewable_resource": 2,
                },
                1: {
                    "non_renewable_resource": 1,
                },
            },
            "task-2": {
                0: {
                    "cumulative_resource": 2,
                },
            },
        },
        successors={"task-1": {"task-2"}},
        unary_resources={"worker1", "worker2"},
        unary_resources_availabilities={
            "worker1": [(1, 4)],
            "worker2": [(3, 18)],
        },
        non_skill_cumulative_resources={
            "cumulative_resource": [
                (3, 5, 1),
                (5, 10, 2),
            ],
        },
        non_renewable_resources={
            "non_renewable_resource": 1,
        },
        list_objective_computer=[
            MakespanObjectiveComputer(weight_objective=1),
            AllocatedTasksObjective(weight_objective=1),
            ModeCostComputer(weight_objective=1, mode_cost={}),
            AllocationCostComputer(
                weight_objective=1, cost_allocation_resource_to_task={}
            ),
            AllocationCostComputerMultimode(
                weight_objective=1, cost_allocation_resource_to_task_mode={}
            ),
            CalendarRenewableResourceLevelObjectiveComputer(
                problem=None,
                weight_objective=1,
                weight_resource={"cumulative_resource": 1},
            ),
            NonRenewableResourceLevelObjectiveComputer(
                problem=None, weight_resource={"non_renewable_resource": 1}
            ),
            UnaryResourcesUsedComputer(
                weight_per_unary_resource={"worker1": 1, "worker2": 1}
            ),
            CustomComputer(weight_objective=1),
            SoftTimePenaltyComputer(weight_objective=1),
        ],
    )


@fixture
def problem_no_overlap():
    return GenericSchedulingImplProblem(
        horizon=10,
        durations_per_mode={
            "task-1": {
                0: 2,
            },
            "task-2": {
                0: 4,
            },
        },
        no_overlap_sets={frozenset({"task-1", "task-2"})},
        forbidden_intervals={"task-1": [(4, 6)]},
    )


@fixture
def problem_calendar_preemptive():
    return GenericSchedulingImplProblem(
        horizon=10,
        durations_per_mode={
            "task-1": {
                0: 2,
            },
            "task-2": {
                0: 4,
            },
        },
        resource_consumptions={
            "task-1": {0: {"R1": 2, "R2": 3}},
            "task-2": {0: {"R1": 2, "R2": 3}},
        },
        non_skill_cumulative_resources={"R1": [(0, 2, 4), (4, 8, 2)], "R2": 6},
        calendar_preemptive_tasks={"task-2"},
    )


@fixture
def problem_with_unary_dependent_resource_consumption():
    return GenericSchedulingImplProblem(
        horizon=10,
        durations_per_mode={
            "task-1": {
                0: 1,
                1: 3,
            },
            "task-2": {
                0: 4,
            },
        },
        resource_consumptions={
            "task-1": {
                0: {
                    "non_renewable_resource": 2,
                },
                1: {
                    "non_renewable_resource": 1,
                },
            },
            "task-2": {
                0: {
                    "cumulative_resource": 2,
                },
            },
        },
        successors={"task-1": {"task-2"}},
        unary_resources={"worker1", "worker2"},
        unary_resources_availabilities={
            "worker1": [(1, 4)],
            "worker2": [(3, 18)],
        },
        unary_resource_consumptions_dependent={
            "task-1": {
                0: {"cumulative_resource": {"worker1": 2, "worker2": 1}},
                1: {"cumulative_resource": {"worker1": 1, "worker2": 1}},
            }
        },
        non_skill_cumulative_resources={
            "cumulative_resource": [
                (3, 5, 1),
                (5, 10, 2),
            ],
        },
        non_renewable_resources={
            "non_renewable_resource": 1,
        },
        list_objective_computer=[MakespanObjectiveComputer(weight_objective=1)],
    )


@fixture
def problem_with_unary_dependent_nr_resource_consumption():
    return GenericSchedulingImplProblem(
        horizon=10,
        durations_per_mode={
            "task-1": {
                0: 1,
                1: 3,
            },
            "task-2": {
                0: 4,
            },
        },
        resource_consumptions={
            "task-1": {
                0: {
                    "non_renewable_resource": 2,
                },
                1: {
                    "non_renewable_resource": 1,
                },
            },
            "task-2": {
                0: {
                    "cumulative_resource": 2,
                },
            },
        },
        successors={"task-1": {"task-2"}},
        unary_resources={"worker1", "worker2"},
        unary_resource_consumptions_dependent={
            "task-1": {
                0: {
                    "cumulative_resource": {"worker1": 2, "worker2": 1},
                    "non_renewable_resource": {"worker1": 1, "worker2": 2},
                },
                1: {
                    "cumulative_resource": {"worker1": 1, "worker2": 1},
                    "non_renewable_resource": {"worker1": 2, "worker2": 0},
                },
            }
        },
        non_skill_cumulative_resources={
            "cumulative_resource": [
                (3, 5, 1),
                (5, 10, 2),
            ],
        },
        non_renewable_resources={
            "non_renewable_resource": 2,
        },
        list_objective_computer=[MakespanObjectiveComputer(weight_objective=1)],
    )


@fixture
def problem_with_forbidden_task_mode_unary_resource():
    return GenericSchedulingImplProblem(
        horizon=10,
        durations_per_mode={
            "task-1": {
                0: 1,
                1: 3,
            },
            "task-2": {
                0: 4,
            },
        },
        resource_consumptions={
            "task-1": {
                0: {
                    "non_renewable_resource": 2,
                    "worker": 1,
                },
                1: {
                    "non_renewable_resource": 1,
                    "worker": 1,
                },
            },
            "task-2": {
                0: {
                    "cumulative_resource": 2,
                    "worker": 1,
                },
            },
        },
        skills={"worker"},
        unary_resources_skills={"worker1": {"worker": 1}, "worker2": {"worker": 1}},
        successors={"task-1": {"task-2"}},
        unary_resources={"worker1", "worker2"},
        unary_resources_availabilities={
            "worker1": [(1, 18)],
            "worker2": [(3, 18)],
        },
        # dict[Task, dict[UnaryResource, set[int]]]
        unary_resources_task_mode_compatibility={
            "task-1": {"worker1": {0, 1}, "worker2": {1}},
            "task-2": {"worker1": {0}},
        },
        unary_resource_consumptions_dependent={
            "task-1": {
                0: {"cumulative_resource": {"worker1": 2, "worker2": 1}},
                1: {"cumulative_resource": {"worker1": 1, "worker2": 1}},
            }
        },
        non_skill_cumulative_resources={
            "cumulative_resource": [
                (3, 5, 1),
                (5, 10, 2),
            ],
        },
        non_renewable_resources={
            "non_renewable_resource": 1,
        },
        list_objective_computer=[MakespanObjectiveComputer(weight_objective=1)],
    )


@fixture
def problem_mode_constraints_with_optional():
    """Problem with mode constraints where first task is optional.

    - task-1: optional, modes {0, 1}
    - task-2: modes {0, 1}
    - task-3: modes {0, 1}
    - Constraint: If task-1 mode 1 → task-2 mode 1 AND task-3 mode 0
    """
    return GenericSchedulingImplProblem(
        horizon=20,
        durations_per_mode={
            "task-1": {
                0: 2,
                1: 3,
            },
            "task-2": {
                0: 2,
                1: 4,
            },
            "task-3": {
                0: 1,
                1: 2,
            },
        },
        optional_tasks={"task-1"},
        mode_constraints=[
            (
                ModeConstraintType.SORTED_IMPLICATION,
                [("task-1", 1), ("task-2", 1), ("task-3", 0)],
            )
        ],
    )


@fixture
def problem_mode_constraints_conflicting():
    """Problem with conflicting mode constraints on optional task.

    - task-1: optional, modes {0, 1}
    - task-2: modes {0, 1}
    - Constraint 1: If task-1 mode 1 → task-2 mode 0
    - Constraint 2: If task-1 mode 1 → task-2 mode 1
    - These conflict! Only valid if task-1 is absent or mode 0
    """
    return GenericSchedulingImplProblem(
        horizon=20,
        durations_per_mode={
            "task-1": {
                0: 2,
                1: 3,
            },
            "task-2": {
                0: 2,
                1: 4,
            },
        },
        optional_tasks={"task-1"},
        mode_constraints=[
            (
                ModeConstraintType.SORTED_IMPLICATION,
                [("task-1", 1), ("task-2", 0)],
            ),
            (
                ModeConstraintType.SORTED_IMPLICATION,
                [("task-1", 1), ("task-2", 1)],
            ),
        ],
    )


@fixture
def problem_preemptible():
    return GenericSchedulingImplProblem(
        horizon=12,
        durations_per_mode={
            "task-1": {
                0: 2,
                1: 3,
            },
            "task-2": {
                0: 4,
            },
        },
        nb_max_preemptions={
            "task-1": 1,
            "task-2": 0,
        },
        resource_consumptions={
            "task-1": {
                0: {
                    "non_renewable_resource": 1,
                    "worker": 1,
                },
                1: {
                    "non_renewable_resource": 1,
                    "worker": 1,
                },
            },
            "task-2": {
                0: {
                    "cumulative_resource": 2,
                },
            },
        },
        successors={"task-1": {"task-2"}},
        unary_resources={"worker1", "worker2"},
        unary_resources_availabilities={
            "worker1": [(1, 4)],
            "worker2": [(3, 18)],
        },
        unary_resource_consumptions_dependent={
            "task-1": {
                0: {"cumulative_resource": {"worker1": 3, "worker2": 2}},
                1: {"cumulative_resource": {"worker1": 2, "worker2": 1}},
            }
        },
        non_skill_cumulative_resources={
            "cumulative_resource": [
                (1, 3, 2),
                (3, 5, 1),
                (5, 12, 2),
            ],
        },
        skills={"worker"},
        unary_resources_skills={"worker1": {"worker": 1}, "worker2": {"worker": 1}},
        non_renewable_resources={
            "non_renewable_resource": 1,
        },
        forbidden_intervals={"task-1": [(3, 4)]},
        list_objective_computer=[
            MakespanObjectiveComputer(weight_objective=1),
            NbPreemptionsObjectiveComputer(),
        ],
    )


def test_problem(problem_wo_skills, caplog):
    problem = problem_wo_skills
    sol = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-1": TaskVariable(
                    subtasks=[
                        SubTaskVariable(start=1, end=4, allocated={"worker1": set()})
                    ],
                    mode=1,
                ),
                "task-2": TaskVariable(
                    subtasks=[
                        SubTaskVariable(start=5, end=9, allocated={"worker2": set()})
                    ],
                    mode=0,
                ),
            }
        ),
    )
    problem.satisfy(sol)
    d = problem.evaluate(sol)
    print(d)
    assert d[Objective.MAKESPAN] == 9
    assert d[Objective.NB_TASKS_ALLOCATED] == 2
    assert d[Objective.NB_UNARY_RESOURCES_USED] == 2
    assert d[Objective.CALENDAR_RESOURCES_LEVELS] == 2
    assert d[Objective.NON_RENEWABLE_RESOURCES_LEVELS] == 1
    assert d[Objective.CUSTOM] == -7

    sol = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-1": TaskVariable(
                    subtasks=[
                        SubTaskVariable(start=3, end=6, allocated={"worker2": set()})
                    ],
                    mode=1,
                ),
                "task-2": TaskVariable(
                    subtasks=[
                        SubTaskVariable(start=6, end=10, allocated={"worker2": set()})
                    ],
                    mode=0,
                ),
            }
        ),
    )
    problem.satisfy(sol)
    d = problem.evaluate(sol)
    assert d[Objective.MAKESPAN] == 10
    assert d[Objective.NB_TASKS_ALLOCATED] == 2
    assert d[Objective.NB_UNARY_RESOURCES_USED] == 1

    sol = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-1": TaskVariable(
                    subtasks=[
                        SubTaskVariable(
                            start=3,
                            end=6,
                        )
                    ],
                    mode=1,
                ),
                "task-2": TaskVariable(
                    subtasks=[
                        SubTaskVariable(
                            start=6,
                            end=10,
                        )
                    ],
                    mode=0,
                ),
            }
        ),
    )
    problem.satisfy(sol)
    d = problem.evaluate(sol)
    assert d[Objective.MAKESPAN] == 10
    assert d[Objective.NB_TASKS_ALLOCATED] == 0
    assert d[Objective.NB_UNARY_RESOURCES_USED] == 0
    # nok: worker not available
    sol = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-1": TaskVariable(
                    subtasks=[
                        SubTaskVariable(start=3, end=6, allocated={"worker1": set()})
                    ],
                    mode=1,
                ),
                "task-2": TaskVariable(
                    subtasks=[
                        SubTaskVariable(start=6, end=10, allocated={"worker1": set()})
                    ],
                    mode=0,
                ),
            }
        ),
    )
    with caplog.at_level(level=logging.DEBUG):
        assert not problem.satisfy(sol)
    assert "worker1" in caplog.text

    # nok: cumulative resource not available
    sol = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-1": TaskVariable(
                    subtasks=[
                        SubTaskVariable(start=1, end=4, allocated={"worker1": set()})
                    ],
                    mode=1,
                ),
                "task-2": TaskVariable(
                    subtasks=[
                        SubTaskVariable(start=4, end=8, allocated={"worker2": set()})
                    ],
                    mode=0,
                ),
            }
        ),
    )
    with caplog.at_level(level=logging.DEBUG):
        assert not problem.satisfy(sol)
    assert "cumulative_resource" in caplog.text

    # nok: duration not correct
    sol = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-1": TaskVariable(
                    subtasks=[
                        SubTaskVariable(start=1, end=2, allocated={"worker1": set()})
                    ],
                    mode=1,
                ),
                "task-2": TaskVariable(
                    subtasks=[
                        SubTaskVariable(start=5, end=9, allocated={"worker2": set()})
                    ],
                    mode=0,
                ),
            }
        ),
    )
    with caplog.at_level(level=logging.DEBUG):
        assert not problem.satisfy(sol)
    assert "Duration" in caplog.text

    # lower cumulative_resource requirement => better sol
    problem.resource_consumptions["task-2"][0]["cumulative_resource"] = 1
    problem.update_problem()
    sol = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-1": TaskVariable(
                    subtasks=[
                        SubTaskVariable(start=1, end=4, allocated={"worker1": set()})
                    ],
                    mode=1,
                ),
                "task-2": TaskVariable(
                    subtasks=[
                        SubTaskVariable(start=4, end=8, allocated={"worker2": set()})
                    ],
                    mode=0,
                ),
            }
        ),
    )
    assert problem.satisfy(sol)
    d = problem.evaluate(sol)
    assert d[Objective.TIME_PENALTY] == 0
    # assert d["cost"] == 0

    # non-null cost
    mode_cost_computer: ModeCostComputer = problem.get_objective_computer(
        Objective.MODE_COST
    )[0]
    mode_cost_computer._mode_cost = {"task-1": {0: 10, 1: 35}}
    unary_cost_computer: AllocationCostComputerMultimode = (
        problem.get_objective_computer(Objective.ALLOCATION_COST)[1]
    )
    unary_cost_computer._cost_allocation_resource_to_task_mode = {
        ("task-2", 0): {"worker1": 23, "worker2": 3}
    }
    d = problem.evaluate(sol)
    assert d[Objective.ALLOCATION_COST] + d[Objective.MODE_COST] == 38
    # time penalty with wrong time windows and time lags
    problem.time_windows["task-1"] = 2, None, None, None
    problem.end_to_start_min_time_lags.append(("task-1", "task-2", 2))
    problem.update_problem()
    assert not problem.satisfy(sol)
    d = problem.evaluate(sol)
    assert d[Objective.TIME_PENALTY] == 3


def test_task_bounds_simple(problem_wo_skills):
    assert problem_wo_skills.compute_tighter_task_bounds(horizon=8) == {
        "task-1": (0, 1, 7, 8),
        "task-2": (0, 4, 4, 8),
    }


def test_task_bounds_cpm(problem_wo_skills):
    assert problem_wo_skills.compute_tighter_task_bounds(horizon=8, use_cpm=True) == {
        "task-1": (0, 1, 3, 4),
        "task-2": (1, 5, 4, 8),
    }


def test_task_bounds_cpm_with_optional_tasks(problem_wo_skills):
    problem_wo_skills.optional_tasks = {"task-1"}
    problem_wo_skills.update_problem()
    assert problem_wo_skills.compute_tighter_task_bounds(horizon=8, use_cpm=True) == {
        "task-1": (0, 1, 3, 4),
        "task-2": (0, 4, 4, 8),
    }
    problem_wo_skills.optional_tasks = {"task-2"}
    problem_wo_skills.update_problem()
    assert problem_wo_skills.compute_tighter_task_bounds(horizon=8, use_cpm=True) == {
        "task-1": (0, 1, 7, 8),
        "task-2": (1, 5, 4, 8),
    }


def test_no_overlap(problem_no_overlap, caplog):
    problem = problem_no_overlap
    # nok no overlap
    sol = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-1": TaskVariable(
                    subtasks=[SubTaskVariable(start=1, end=3)], mode=0
                ),
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=2, end=6)], mode=0
                ),
            }
        ),
    )
    caplog.clear()
    with caplog.at_level(level=logging.DEBUG):
        assert not problem.satisfy(sol)
    assert "overlap" in caplog.text

    # nok forbidden intervals
    sol = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-1": TaskVariable(
                    subtasks=[SubTaskVariable(start=4, end=6)], mode=0
                ),
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=0, end=4)], mode=0
                ),
            }
        ),
    )
    caplog.clear()
    with caplog.at_level(level=logging.DEBUG):
        assert not problem.satisfy(sol)
    assert "forbidden" in caplog.text

    # ok
    sol = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-1": TaskVariable(
                    subtasks=[SubTaskVariable(start=1, end=3)], mode=0
                ),
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=3, end=7)], mode=0
                ),
            }
        ),
    )
    assert problem.satisfy(sol)
    sol = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-1": TaskVariable(
                    subtasks=[SubTaskVariable(start=7, end=9)], mode=0
                ),
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=3, end=7)], mode=0
                ),
            }
        ),
    )
    assert problem.satisfy(sol)


def test_calendar_preemptive(problem_calendar_preemptive):
    problem: GenericSchedulingImplProblem = problem_calendar_preemptive
    sol = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-1": TaskVariable(
                    subtasks=[SubTaskVariable(start=0, end=2)], mode=0
                ),
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=0, end=6)], mode=0
                ),
            }
        ),
    )
    # Task 2 spans over 6 unit of time (break of the resource "R1" between time 2 and 4
    assert problem.satisfy(sol)

    sol_not_good = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-1": TaskVariable(
                    subtasks=[SubTaskVariable(start=0, end=2)], mode=0
                ),
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=0, end=4)], mode=0
                ),
            }
        ),
    )
    # The task 2 doesn't span large enough.
    assert not problem.satisfy(sol_not_good)


def test_unary_resource_consumption_dependent(
    problem_with_unary_dependent_resource_consumption,
):
    problem: GenericSchedulingImplProblem = (
        problem_with_unary_dependent_resource_consumption
    )
    sol = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            {
                "task-1": TaskVariable(
                    subtasks=[
                        SubTaskVariable(start=3, end=6, allocated={"worker2": set()})
                    ],
                    mode=1,
                ),
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=6, end=10, allocated={})], mode=0
                ),
            }
        ),
    )
    assert problem.satisfy(sol)
    consumption = sol._compute_calendar_resource_consumption_np(
        resources=["cumulative_resource"]
    )
    cons = consumption["cumulative_resource"]
    assert cons[3] == 1
    sol1 = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            {
                "task-1": TaskVariable(
                    subtasks=[
                        SubTaskVariable(start=3, end=4, allocated={"worker1": set()})
                    ],
                    mode=0,
                ),
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=6, end=10, allocated={})], mode=0
                ),
            }
        ),
    )
    assert not problem.satisfy(sol1)


def test_unary_nr_resource_consumption_dependent(
    problem_with_unary_dependent_nr_resource_consumption,
):
    logging.basicConfig(level=logging.DEBUG)
    problem: GenericSchedulingImplProblem = (
        problem_with_unary_dependent_nr_resource_consumption
    )
    sol = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            {
                "task-1": TaskVariable(
                    subtasks=[
                        SubTaskVariable(start=3, end=6, allocated={"worker2": set()})
                    ],
                    mode=1,
                ),
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=6, end=10, allocated={})], mode=0
                ),
            }
        ),
    )
    assert problem.satisfy(sol)
    consumption = sol._compute_calendar_resource_consumption_np(
        resources=["cumulative_resource"]
    )
    nr_cons = sol.compute_non_renewable_resources_consumptions()
    assert nr_cons["non_renewable_resource"] == 1
    cons = consumption["cumulative_resource"]
    assert cons[3] == 1
    sol1 = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            {
                "task-1": TaskVariable(
                    subtasks=[
                        SubTaskVariable(start=3, end=6, allocated={"worker1": set()})
                    ],
                    mode=1,
                ),
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=6, end=10, allocated={})], mode=0
                ),
            }
        ),
    )
    assert not problem.satisfy(sol1)
    nr_cons = sol1.compute_non_renewable_resources_consumptions()
    assert nr_cons["non_renewable_resource"] == 3

    sol1 = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            {
                "task-1": TaskVariable(
                    mode=0,
                    subtasks=[
                        SubTaskVariable(start=3, end=4, allocated={"worker1": set()})
                    ],
                ),
                "task-2": TaskVariable(
                    mode=0, subtasks=[SubTaskVariable(start=6, end=10, allocated={})]
                ),
            }
        ),
    )
    assert not problem.satisfy(sol1)


def test_forbidden_unary_resource_task_mode(
    problem_with_forbidden_task_mode_unary_resource,
):
    problem: GenericSchedulingImplProblem = (
        problem_with_forbidden_task_mode_unary_resource
    )
    sol = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            {
                "task-1": TaskVariable(
                    subtasks=[
                        SubTaskVariable(
                            start=3, end=6, allocated={"worker2": {"worker"}}
                        )
                    ],
                    mode=1,
                ),
                "task-2": TaskVariable(
                    subtasks=[
                        SubTaskVariable(
                            start=6, end=10, allocated={"worker1": {"worker"}}
                        )
                    ],
                    mode=0,
                ),
            }
        ),
    )
    assert problem.satisfy(sol)

    sol = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            {
                "task-1": TaskVariable(
                    subtasks=[
                        SubTaskVariable(
                            start=3, end=6, allocated={"worker2": {"worker"}}
                        )
                    ],
                    mode=1,
                ),
                "task-2": TaskVariable(
                    subtasks=[
                        SubTaskVariable(
                            start=6, end=10, allocated={"worker2": {"worker"}}
                        )
                    ],
                    mode=0,
                ),
            }
        ),
    )
    # forbidden mode for task-2 with worker2
    assert not problem.satisfy(sol)


def test_subproblem_from_partial_solution(caplog):
    problem = GenericSchedulingImplProblem(
        horizon=20,
        durations_per_mode={
            "task-1": {
                0: 1,
                1: 3,
            },
            "task-2": {
                0: 4,
            },
            "task-3": {
                0: 2,
                1: 2,
            },
        },
        resource_consumptions={
            "task-1": {
                0: {
                    "non_renewable_resource": 2,
                },
                1: {
                    "non_renewable_resource": 1,
                },
            },
            "task-2": {
                0: {
                    "cumulative_resource": 2,
                },
            },
            "task-3": {
                0: {
                    "cumulative_resource": 1,
                },
                1: {
                    "non_renewable_resource": 1,
                },
            },
        },
        successors={"task-1": {"task-2", "task-3"}},
        end_to_end_min_time_lags=[("task-3", "task-2", -1)],
        unary_resources={"worker1", "worker2"},
        unary_resources_availabilities={
            "worker1": [(1, 4)],
            "worker2": [(3, 18)],
        },
        non_skill_cumulative_resources={
            "cumulative_resource": [
                (3, 5, 1),
                (5, 12, 2),
                (12, 20, 3),
            ],
        },
        non_renewable_resources={
            "non_renewable_resource": 1,
        },
    )

    # create subproblem
    partial_solution = RawSolution(
        task_variables={
            "task-1": TaskVariable(
                subtasks=[
                    SubTaskVariable(start=3, end=6, allocated={"worker2": set()})
                ],
                mode=1,
            ),
            "task-2": TaskVariable(
                subtasks=[
                    SubTaskVariable(start=10, end=14, allocated={"worker2": set()})
                ],
                mode=0,
            ),
        }
    )
    subproblem = problem.create_subproblem_from_partial_solution(partial_solution)
    assert "task-1" not in subproblem.tasks_list
    assert "task-3" in subproblem.tasks_list
    print(subproblem.time_windows)
    print(subproblem.unary_resources_availabilities)
    print(subproblem.non_skill_cumulative_resources)

    # subsol ok
    subsol = GenericSchedulingImplSolution(
        problem=subproblem,
        raw_sol=RawSolution(
            task_variables={
                "task-3": TaskVariable(
                    subtasks=[
                        SubTaskVariable(start=6, end=8, allocated={"worker2": set()})
                    ],
                    mode=0,
                ),
            }
        ),
    )
    assert subproblem.satisfy(subsol)
    complete_sol = GenericSchedulingImplSolution(
        problem=problem, raw_sol=partial_solution | subsol.raw_sol
    )
    assert problem.satisfy(complete_sol)

    # subsol nok precedence
    subsol = GenericSchedulingImplSolution(
        problem=subproblem,
        raw_sol=RawSolution(
            task_variables={
                "task-3": TaskVariable(
                    subtasks=[SubTaskVariable(start=5, end=7, allocated={})], mode=0
                ),
            }
        ),
    )
    assert not subproblem.satisfy(subsol)
    complete_sol = GenericSchedulingImplSolution(
        problem=problem, raw_sol=partial_solution | subsol.raw_sol
    )
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        assert not problem.satisfy(complete_sol)
    assert "precedence" in caplog.text

    # subsol nok unary_resource
    subsol = GenericSchedulingImplSolution(
        problem=subproblem,
        raw_sol=RawSolution(
            task_variables={
                "task-3": TaskVariable(
                    subtasks=[
                        SubTaskVariable(start=11, end=13, allocated={"worker2": set()})
                    ],
                    mode=0,
                ),
            }
        ),
    )
    assert not subproblem.satisfy(subsol)
    complete_sol = GenericSchedulingImplSolution(
        problem=problem, raw_sol=partial_solution | subsol.raw_sol
    )
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        assert not problem.satisfy(complete_sol)
    assert "worker2" in caplog.text

    # subsol nok non-renewable ressource
    subsol = GenericSchedulingImplSolution(
        problem=subproblem,
        raw_sol=RawSolution(
            task_variables={
                "task-3": TaskVariable(
                    subtasks=[SubTaskVariable(start=9, end=11)], mode=1
                ),
            }
        ),
    )
    assert not subproblem.satisfy(subsol)
    complete_sol = GenericSchedulingImplSolution(
        problem=problem, raw_sol=partial_solution | subsol.raw_sol
    )
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        assert not problem.satisfy(complete_sol)
    assert "non_renewable_resource" in caplog.text

    # subsol nok cumulative ressource
    subsol = GenericSchedulingImplSolution(
        problem=subproblem,
        raw_sol=RawSolution(
            task_variables={
                "task-3": TaskVariable(
                    subtasks=[SubTaskVariable(start=9, end=11)], mode=0
                ),
            }
        ),
    )
    assert not subproblem.satisfy(subsol)
    complete_sol = GenericSchedulingImplSolution(
        problem=problem, raw_sol=partial_solution | subsol.raw_sol
    )
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        assert not problem.satisfy(complete_sol)
    assert "cumulative_resource" in caplog.text

    # subsol nok time lag
    subsol = GenericSchedulingImplSolution(
        problem=subproblem,
        raw_sol=RawSolution(
            task_variables={
                "task-3": TaskVariable(
                    subtasks=[SubTaskVariable(start=14, end=16)], mode=0
                ),
            }
        ),
    )
    assert not subproblem.satisfy(subsol)
    complete_sol = GenericSchedulingImplSolution(
        problem=problem, raw_sol=partial_solution | subsol.raw_sol
    )
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        assert not problem.satisfy(complete_sol)
    assert "time lag" in caplog.text


def test_subproblem_with_no_overlap_from_partial_solution(problem_no_overlap, caplog):
    problem = problem_no_overlap

    # create subproblem
    partial_solution = RawSolution(
        task_variables={
            "task-1": TaskVariable(subtasks=[SubTaskVariable(start=1, end=3)], mode=0),
        }
    )
    subproblem = problem.create_subproblem_from_partial_solution(partial_solution)

    # subsol ok
    subsol = GenericSchedulingImplSolution(
        problem=subproblem,
        raw_sol=RawSolution(
            task_variables={
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=3, end=7)], mode=0
                ),
            }
        ),
    )
    assert subproblem.satisfy(subsol)
    complete_sol = GenericSchedulingImplSolution(
        problem=problem, raw_sol=partial_solution | subsol.raw_sol
    )
    assert problem.satisfy(complete_sol)

    # subsol nok no_overlap
    subsol = GenericSchedulingImplSolution(
        problem=subproblem,
        raw_sol=RawSolution(
            task_variables={
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=2, end=6)], mode=0
                ),
            }
        ),
    )
    assert not subproblem.satisfy(subsol)
    complete_sol = GenericSchedulingImplSolution(
        problem=problem, raw_sol=partial_solution | subsol.raw_sol
    )
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        assert not problem.satisfy(complete_sol)
    assert "overlap" in caplog.text


def test_mode_constraints_with_optional_task(
    problem_mode_constraints_with_optional, caplog
):
    """Test mode_constraints with SORTED_IMPLICATION where first task is optional.

    Scenario:
    - task-1 is optional with modes {0, 1}
    - task-2 has modes {0, 1}
    - task-3 has modes {0, 1}
    - Mode constraint: If task-1 is in mode 1, then task-2 must be in mode 1 and task-3 must be in mode 0
    - Test that when task-1 is activated with mode 1, the constraint is enforced
    """
    problem = problem_mode_constraints_with_optional

    # Solution 1: task-1 is present with mode 1, task-2 with mode 1, task-3 with mode 0
    # This should PASS because it satisfies the mode constraint
    sol_valid = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-1": TaskVariable(
                    subtasks=[SubTaskVariable(start=0, end=3)], mode=1
                ),
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=5, end=9)], mode=1
                ),
                "task-3": TaskVariable(
                    subtasks=[SubTaskVariable(start=10, end=11)], mode=0
                ),
            }
        ),
    )
    assert problem.satisfy(sol_valid)

    # Solution 2: task-1 is present with mode 1, but task-2 is in mode 0 (wrong!)
    # This should FAIL because mode constraint is violated
    sol_invalid = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-1": TaskVariable(
                    subtasks=[SubTaskVariable(start=0, end=3)], mode=1
                ),
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=5, end=7)], mode=0
                ),  # Should be mode 1!
                "task-3": TaskVariable(
                    subtasks=[SubTaskVariable(start=10, end=11)], mode=0
                ),
            }
        ),
    )
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        assert not problem.satisfy(sol_invalid)
    assert "Mode constraint not satisfied" in caplog.text

    # Solution 3: task-1 is present with mode 1, but task-3 is in mode 1 (wrong!)
    # This should FAIL because mode constraint is violated
    sol_invalid2 = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-1": TaskVariable(
                    subtasks=[SubTaskVariable(start=0, end=3)], mode=1
                ),
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=5, end=9)], mode=1
                ),
                "task-3": TaskVariable(
                    subtasks=[SubTaskVariable(start=10, end=12)], mode=1
                ),  # Should be mode 0!
            }
        ),
    )
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        assert not problem.satisfy(sol_invalid2)
    assert "Mode constraint not satisfied" in caplog.text

    # Solution 4: task-1 is present with mode 0 (not mode 1)
    # This should PASS because constraint is not activated
    sol_not_activated = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-1": TaskVariable(
                    subtasks=[SubTaskVariable(start=0, end=2)], mode=0
                ),  # mode 0, so constraint not active
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=5, end=7)], mode=0
                ),  # Can be any mode now
                "task-3": TaskVariable(
                    subtasks=[SubTaskVariable(start=10, end=12)], mode=1
                ),  # Can be any mode now
            }
        ),
    )
    assert problem.satisfy(sol_not_activated)

    # Solution 5: task-1 is absent (optional task not scheduled)
    # This should PASS because constraint is not activated when first task is absent
    sol_task1_absent = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=5, end=7)], mode=0
                ),
                "task-3": TaskVariable(
                    subtasks=[SubTaskVariable(start=10, end=12)], mode=1
                ),
            }
        ),
    )
    assert problem.satisfy(sol_task1_absent)


def test_mode_constraints_conflicting_with_optional_task(
    problem_mode_constraints_conflicting, caplog
):
    """Test conflicting mode_constraints where optional task creates contradictory requirements.

    Scenario:
    - task-1 is optional with modes {0, 1}
    - task-2 has modes {0, 1}
    - Constraint 1: If task-1 is in mode 1, then task-2 must be in mode 0
    - Constraint 2: If task-1 is in mode 1, then task-2 must be in mode 1
    - These constraints CONFLICT! task-2 can't be both mode 0 and mode 1 simultaneously
    - The only valid solutions are:
      a) Leave task-1 absent, OR
      b) Use task-1 in mode 0 (not mode 1)
    """
    problem = problem_mode_constraints_conflicting

    # Solution 1: task-1 is present with mode 1, task-2 with mode 0
    # This should FAIL because second constraint requires task-2 mode 1
    sol_violates_constraint2 = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-1": TaskVariable(
                    subtasks=[SubTaskVariable(start=0, end=3)], mode=1
                ),
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=5, end=7)], mode=0
                ),
            }
        ),
    )
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        assert not problem.satisfy(sol_violates_constraint2)
    assert "Mode constraint not satisfied" in caplog.text

    # Solution 2: task-1 is present with mode 1, task-2 with mode 1
    # This should FAIL because first constraint requires task-2 mode 0
    sol_violates_constraint1 = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-1": TaskVariable(
                    subtasks=[SubTaskVariable(start=0, end=3)], mode=1
                ),
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=5, end=9)], mode=1
                ),
            }
        ),
    )
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        assert not problem.satisfy(sol_violates_constraint1)
    assert "Mode constraint not satisfied" in caplog.text

    # Solution 3: task-1 is ABSENT (optional task not scheduled)
    # This should PASS because constraints are not activated
    sol_task1_absent = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=5, end=9)], mode=1
                ),  # Can be any mode now
            }
        ),
    )
    assert problem.satisfy(sol_task1_absent)

    # Solution 4: task-1 is present but in mode 0 (not mode 1)
    # This should PASS because constraints are not activated (only trigger when task-1 is mode 1)
    sol_task1_mode0 = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            task_variables={
                "task-1": TaskVariable(
                    subtasks=[SubTaskVariable(start=0, end=2)], mode=0
                ),  # mode 0, so constraints not active
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=5, end=7)], mode=0
                ),  # Can be any mode now
            }
        ),
    )
    assert problem.satisfy(sol_task1_mode0)


def test_problem_preemptible(problem_preemptible, caplog):
    problem = problem_preemptible
    assert problem.has_preemptible_tasks()

    sol_without_preemption = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            {
                "task-1": TaskVariable(
                    subtasks=[
                        SubTaskVariable(
                            start=5, end=7, allocated={"worker2": {"worker"}}
                        )
                    ],
                    mode=0,
                ),
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=7, end=11, allocated={})], mode=0
                ),
            }
        ),
    )
    assert problem.satisfy(sol_without_preemption)
    kpis = problem.evaluate(sol_without_preemption)
    assert kpis[Objective.NB_PREEMPTIONS] == 0

    # task1 preempted
    sol_preempted = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            {
                "task-1": TaskVariable(
                    subtasks=[
                        SubTaskVariable(
                            start=1, end=3, allocated={"worker1": {"worker"}}
                        ),
                        SubTaskVariable(
                            start=4, end=5, allocated={"worker2": {"worker"}}
                        ),
                    ],
                    mode=1,
                ),
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=5, end=9, allocated={})], mode=0
                ),
            }
        ),
    )
    assert problem.satisfy(sol_preempted)
    kpis = problem.evaluate(sol_preempted)
    assert kpis[Objective.NB_PREEMPTIONS] == 1
    assert kpis[Objective.MAKESPAN] == 9

    # too many preemptions
    sol_without_preemption = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            {
                "task-1": TaskVariable(
                    subtasks=[
                        SubTaskVariable(
                            start=5, end=7, allocated={"worker2": {"worker"}}
                        )
                    ],
                    mode=0,
                ),
                "task-2": TaskVariable(
                    subtasks=[
                        SubTaskVariable(start=7, end=9, allocated={}),
                        SubTaskVariable(start=9, end=11, allocated={}),
                    ],
                    mode=0,
                ),
            }
        ),
    )
    with caplog.at_level(logging.DEBUG):
        assert not problem.satisfy(sol_without_preemption)
    assert "number of subtasks" in caplog.text

    # forbidden interval violation
    sol_preempted = GenericSchedulingImplSolution(
        problem=problem,
        raw_sol=RawSolution(
            {
                "task-1": TaskVariable(
                    subtasks=[
                        SubTaskVariable(
                            start=1, end=3, allocated={"worker1": {"worker"}}
                        ),
                        SubTaskVariable(
                            start=3, end=4, allocated={"worker2": {"worker"}}
                        ),
                    ],
                    mode=1,
                ),
                "task-2": TaskVariable(
                    subtasks=[SubTaskVariable(start=5, end=9, allocated={})], mode=0
                ),
            }
        ),
    )
    with caplog.at_level(logging.DEBUG):
        assert not problem.satisfy(sol_preempted)
    assert "forbidden" in caplog.text


def test_tasks_bounds_preemptible():
    problem = GenericSchedulingImplProblem(
        horizon=6,
        durations_per_mode={"task": {0: 2, 1: 5}},
        nb_max_preemptions={"task": 3},
        min_duration_per_subtask={"task": 1},
    )
    expected_task_bound = (0, 2, 4, 6)
    assert problem.compute_tighter_task_bounds()["task"] == expected_task_bound

    subtasks_bounds = problem.compute_subtasks_bounds(
        use_cpm_for_subtask_bounds=False, absent_subtask_as_zero_duration=False
    )["task"]
    print(subtasks_bounds)
    assert subtasks_bounds[0] == (0, 1, 4, 6)
    assert subtasks_bounds[-1] == (0, 2, 5, 6)
    assert subtasks_bounds[1] == (0, 1, 5, 6)

    subtasks_bounds = problem.compute_subtasks_bounds(
        use_cpm_for_subtask_bounds=False, absent_subtask_as_zero_duration=True
    )["task"]
    print(subtasks_bounds)
    assert subtasks_bounds[0] == (0, 1, 4, 6)
    assert subtasks_bounds[-1] == (0, 2, 6, 6)
    assert subtasks_bounds[1] == (0, 0, 6, 6)

    subtasks_bounds = problem.compute_subtasks_bounds(
        use_cpm_for_subtask_bounds=True, absent_subtask_as_zero_duration=False
    )["task"]
    print(subtasks_bounds)
    assert subtasks_bounds[0] == (0, 1, 2, 3)
    assert subtasks_bounds[-1] == (3, 4, 5, 6)
    assert subtasks_bounds[1] == (1, 2, 3, 4)
    subtasks_bounds = problem.compute_subtasks_bounds(
        use_cpm_for_subtask_bounds=True, absent_subtask_as_zero_duration=True
    )["task"]
    print(subtasks_bounds)
    assert subtasks_bounds[0] == (0, 1, 4, 6)
    assert subtasks_bounds[-1] == (1, 2, 6, 6)
    assert subtasks_bounds[1] == (1, 1, 6, 6)
