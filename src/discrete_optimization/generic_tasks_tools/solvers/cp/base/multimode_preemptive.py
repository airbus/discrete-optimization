#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.

from abc import abstractmethod
from typing import Generic

from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.multimode_scheduling import (
    MultimodeSchedulingProblem,
    SinglemodeSchedulingProblem,
)
from discrete_optimization.generic_tasks_tools.preemptive import (
    SchedulingPreemptiveProblem,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.multimode_scheduling import (
    MultimodeSchedulingCpSolver,
    SinglemodeSchedulingCpSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.preemptive import (
    SchedulingPreemptiveCpSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.typing import IntervalVar


class MultimodePreemptiveProblem(
    MultimodeSchedulingProblem[Task], SchedulingPreemptiveProblem[Task]
):
    """Multimode scheduling + preemptive problem"""

    ...


class MultimodePreemptiveCpSolver(
    SchedulingPreemptiveCpSolver[Task], MultimodeSchedulingCpSolver[Task], Generic[Task]
):
    """Base class for solvers dealing with scheduling problems whose tasks durations depend only on mode."""

    problem: MultimodePreemptiveProblem[Task]

    @abstractmethod
    def get_subtask_mode_interval(
        self, task: Task, mode: int, i_subtask: int
    ) -> IntervalVar:
        """Get the interval variable corresponding to given subtask and mode.

        Needs to be created if avoid_interval_optional_for_cumulative_resources is False.
        Not necessary else.

        The interval should be optional with the is_present variable being false
        whenever the subtask is optional and absent.

        """
        ...

    def get_task_mode_interval(self, task: Task, mode: int) -> IntervalVar:
        if self.problem.is_preemptible(task=task):
            raise RuntimeError(
                "The task-mode interval has no meaning for a preemptible task. "
                "Use rather the subtask-mode intervals."
            )
        else:
            return self.get_subtask_mode_interval(task=task, mode=mode, i_subtask=0)


class SinglemodePreemptiveProblem(
    SinglemodeSchedulingProblem[Task], MultimodePreemptiveProblem[Task]
):
    """Singlemode scheduling + preemptive problem"""

    ...


class SinglemodePreemptiveCpSolver(
    MultimodePreemptiveCpSolver[Task], SinglemodeSchedulingCpSolver[Task]
):
    """Base class for solvers dealing with single mode scheduling problems with fixed tasks durations."""

    problem: SinglemodePreemptiveProblem[Task]

    @abstractmethod
    def get_subtask_interval(self, task: Task, i_subtask: int) -> IntervalVar:
        """Get the interval variable corresponding to given subtask."""
        ...

    def get_subtask_mode_interval(
        self, task: Task, mode: int, i_subtask: int
    ) -> IntervalVar:
        return self.get_subtask_interval(task=task, i_subtask=i_subtask)

    def get_task_interval(self, task: Task) -> IntervalVar:
        if self.problem.is_preemptible(task=task):
            raise RuntimeError(
                "The task interval has no meaning for a preemptible task. "
                "Use rather the subtask intervals."
            )
        else:
            return self.get_subtask_interval(task=task, i_subtask=0)
