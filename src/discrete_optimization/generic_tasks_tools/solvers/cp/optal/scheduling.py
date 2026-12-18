#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.

from __future__ import annotations

from abc import abstractmethod
from typing import Iterable

from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.enums import StartOrEnd
from discrete_optimization.generic_tasks_tools.solvers.cp.base.scheduling import (
    SchedulingCpSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.typing import (
    LinearExpr,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.optal.base import (
    TasksOptalSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.optal.utils import (
    get_interval_start_or_end_variable,
)

try:
    import optalcp as cp
except ImportError:
    cp = None


class SchedulingOptalSolver(TasksOptalSolver[Task], SchedulingCpSolver[Task]):
    """Mixin for optal solvers handling scheduling problems."""

    def get_task_start_or_end_variable(
        self, task: Task, start_or_end: StartOrEnd
    ) -> LinearExpr:
        """Retrieve the variable storing the start or end time of given task.

        For optional tasks, the start and end should be 0/False when absent
        so that the makespan/sum of starts/sum of ends variables do not take them into account.

        Args:
            task:
            start_or_end:

        Returns:

        """
        itv = self.get_task_interval(task)
        return get_interval_start_or_end_variable(itv=itv, start_or_end=start_or_end)

    @abstractmethod
    def get_task_interval(self, task: Task) -> cp.IntervalVar:
        """Return interval variable for the task.

        This variable corresponds to the task schedule, whatever the mode.
        This is the main optal variable (start, end and duration are derived from it)

        If the task is optional, this interval should be also taken into account
        the presence/absence of the task.

        """
        pass

    def get_duration_variable(self, task: Task) -> LinearExpr:
        return self.get_task_interval(task).length()

    def get_global_makespan_variable(self) -> LinearExpr:
        if all(
            self.problem.is_optional(task) for task in self.problem.get_last_tasks()
        ):
            # if all last tasks are optional, we need to include all tasks instead of last tasks
            # to avoid a max on only absent tasks whose end will be potentially set to 0
            return self.cp_model.max(
                tuple(
                    self.get_task_start_or_end_variable(task, StartOrEnd.END)
                    for task in self.problem.tasks_list
                )
            )
        else:
            return self.cp_model.max(
                tuple(
                    self.get_task_start_or_end_variable(task, StartOrEnd.END)
                    for task in self.problem.get_last_tasks()
                )
            )

    def get_tasks_subset_makespan_variable(
        self, tasks_subset: Iterable[Task]
    ) -> LinearExpr:
        return self.cp_model.max(
            tuple(
                self.get_task_start_or_end_variable(task, StartOrEnd.END)
                for task in tasks_subset
            )
        )

    def get_tasks_subset_sum_end_time_variable(
        self, tasks_subset: Iterable[Task]
    ) -> LinearExpr:
        return self.cp_model.sum(
            tuple(
                self.get_task_start_or_end_variable(task, StartOrEnd.END)
                for task in tasks_subset
            )
        )

    def get_tasks_subset_sum_start_time_variable(
        self, tasks_subset: Iterable[Task]
    ) -> LinearExpr:
        return self.cp_model.sum(
            tuple(
                self.get_task_start_or_end_variable(task, StartOrEnd.START)
                for task in tasks_subset
            )
        )
