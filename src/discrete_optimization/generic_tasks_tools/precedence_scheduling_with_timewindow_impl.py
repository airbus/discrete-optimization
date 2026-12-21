#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from collections.abc import Hashable
from dataclasses import dataclass, field
from typing import Iterable

from discrete_optimization.generic_tasks_tools.enums import StartOrEnd
from discrete_optimization.generic_tasks_tools.precedence_scheduling_with_timewindow import (
    PrecedenceSchedulingTimeWindowProblem,
)
from discrete_optimization.generic_tools.do_problem import ObjectiveRegister, Solution

Task = Hashable
TimeWindows = tuple[
    int | None, int | None, int | None, int | None
]  # start_lb, end_lb, start_ub, end_ub


@dataclass
class PrecedenceSchedulingTimeWindowImplProblem(
    PrecedenceSchedulingTimeWindowProblem[Task],
):
    """Simple implementation of a scheduling problem with precedence and time windows constraints.

    Sufficient to apply CPM on it.
    Can be used to tighten bounds on preemptive problem subtasks by creating a

    Attributes:
        horizon: max allowed time to finish the tasks
        min_max_duration: task -> min_duration, max_duration. Tasks durations min and max.
            This is used to know all available tasks.
        successors: maps a task to its successors in the precedence graph.
            Each successor task must start after the given task ends.
            Default to no precedence constraints. Note that a consolidated version of it will
            be constructed using the time lags constraints.
        time_windows: maps task to start_lb, end_lb, start_ub, end_ub s.t.
            start_lb <= start(task) <= start_ub and end_lb <= end(task) <= end_ub
            missing or none value means 0 (lb) or self.horizon (ub)
        optional_tasks:
    """

    horizon: int
    min_max_duration: dict[Task, tuple[int, int]]
    successors: dict[Task, set[Task]] = field(default_factory=dict)
    time_windows: dict[Task, TimeWindows] = field(default_factory=dict)
    optional_tasks: set[Task] = field(default_factory=set)

    def get_precedence_constraints(self) -> dict[Task, Iterable[Task]]:
        return self.successors

    def get_makespan_upper_bound(self) -> int:
        return self.horizon

    def get_max_active_duration(self, task: Task) -> int:
        return self.min_max_duration[task][1]

    def get_min_duration(self, task: Task) -> int:
        return self.min_max_duration[task][0]

    def get_task_start_or_end_lower_bound(
        self, task: Task, start_or_end: StartOrEnd
    ) -> int:
        bounds = self.time_windows.get(task, (None, None, None, None))
        if start_or_end == StartOrEnd.START:
            i_bound = 0
        else:
            i_bound = 1
        bound = bounds[i_bound]
        if bound is None:
            return super().get_task_start_or_end_lower_bound(task, start_or_end)
        else:
            return bound

    def get_task_start_or_end_upper_bound(
        self, task: Task, start_or_end: StartOrEnd
    ) -> int:
        bounds = self.time_windows.get(task, (None, None, None, None))
        if start_or_end == StartOrEnd.START:
            i_bound = 2
        else:
            i_bound = 3
        bound = bounds[i_bound]
        if bound is None:
            return super().get_task_start_or_end_upper_bound(task, start_or_end)
        else:
            return bound

    @property
    def tasks_list(self) -> list[Task]:
        return list(self.min_max_duration)

    def is_optional(self, task: Task) -> bool:
        return task in self.optional_tasks

    # next methods not needed by CPM so not implemented for now
    def evaluate(self, variable: Solution) -> dict[str, float]:
        raise NotImplementedError()

    def satisfy(self, variable: Solution) -> bool:
        raise NotImplementedError()

    def get_solution_type(self) -> type[Solution]:
        raise NotImplementedError()

    def get_objective_register(self) -> ObjectiveRegister:
        raise NotImplementedError()
