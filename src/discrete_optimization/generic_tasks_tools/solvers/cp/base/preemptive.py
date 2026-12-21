#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from abc import abstractmethod

from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.enums import StartOrEnd
from discrete_optimization.generic_tasks_tools.preemptive import (
    SchedulingPreemptiveProblem,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.scheduling import (
    SchedulingCpSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.typing import (
    IntervalVar,
    LinearExpr,
)
from discrete_optimization.generic_tasks_tools.utils import optional_override


class SchedulingPreemptiveCpSolver(SchedulingCpSolver[Task]):
    """Mixin for cp solvers handling preemptive scheduling problems."""

    problem: SchedulingPreemptiveProblem[Task]

    @abstractmethod
    def get_subtask_start_or_end_variable(
        self, task: Task, start_or_end: StartOrEnd, i_subtask: int
    ) -> LinearExpr:
        """Retrieve the variable storing the start or end time of i_subtask-th subtask of given task.

        For optional tasks, the start and end should be 0 when absent
        so that the makespan/sum of starts/sum of ends variables do not take them into account.
        When the subtask is absent, the corresponding start/end should be equal to the previous subtask end.

        Args:
            task:
            start_or_end:
            i_subtask:

        Returns:

        """
        ...

    @optional_override
    def get_subtask_is_present_variable(self, task: Task, i_subtask: int) -> LinearExpr:
        """Get the boolean variable whether the given subtask is present.

        Default implementation returns True for the first subtask of a mandatory task.
        To be overriden for optional or preemptible tasks to get an actual boolean variable.

        """
        if self.problem.is_optional(task) or i_subtask > 0:
            raise NotImplementedError()
        return True

    def get_task_start_or_end_variable(
        self, task: Task, start_or_end: StartOrEnd
    ) -> LinearExpr:
        if start_or_end == StartOrEnd.START:
            return self.get_subtask_start_or_end_variable(
                task=task, start_or_end=StartOrEnd.START, i_subtask=0
            )
        else:
            return self.get_subtask_start_or_end_variable(
                task=task,
                start_or_end=StartOrEnd.END,
                i_subtask=self.problem.get_nb_max_subtasks(task) - 1,
            )

    def get_subtask_interval(self, task: Task, i_subtask: int) -> IntervalVar:
        """Return interval variable for the given subtask.

        This variable corresponds to the subtask schedule, whatever the mode, taking into account
        the presence/absence of the task.
        This is needed when wanting to avoid using optional interval,
        e.g. if `self.avoid_interval_optional_for_cumulative_resources` or
        `self.avoid_interval_optional_for_unary_resources` is set to True.

        For a non-preemptible task and i_subtask==0, return the whole task interval.

        """
        raise NotImplementedError

    def get_task_interval(self, task: Task) -> IntervalVar:
        if self.problem.is_preemptible(task=task):
            raise RuntimeError(
                "The task interval has no meaning for a preemptible task. "
                "Use rather the subtask intervals."
            )
        else:
            return self.get_subtask_interval(task=task, i_subtask=0)
