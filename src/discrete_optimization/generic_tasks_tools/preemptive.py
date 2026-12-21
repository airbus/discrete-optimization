#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.

from __future__ import annotations

import logging
import math
from abc import abstractmethod

from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.enums import AbsentValue
from discrete_optimization.generic_tasks_tools.scheduling import (
    SchedulingProblem,
    SchedulingSolution,
)
from discrete_optimization.generic_tasks_tools.utils import optional_override

logger = logging.getLogger(__name__)


class SchedulingPreemptiveProblem(SchedulingProblem[Task]):
    @optional_override
    def get_nb_max_preemptions(self, task: Task) -> int:
        """Get the maximum number of preemptions allowed for the task."""
        return 0

    @optional_override
    def get_min_duration_per_subtask(self, task: Task) -> int:
        """Get minimum duration a task must be performed before being preempted.

        It corresponds to the minimum duration of each subtask when there is preemption.
        (NB: when not preempted, a task can long less than this threshold if it has a smaller duration.)
        Default to 1, i.e. preemption possible at each time step.

        """
        return 1

    @optional_override
    def get_min_timelag_between_subtasks(self, task: Task) -> int:
        """Get minimum timelag between subtasks.

        Default to 1, i.e. subtasks cannot be chained (could be merged in this case).
        Note that it is overriden for preemptive scheduling + allocation problem
        as changing allocation could be a reason to chain subatsks.
        See `AllocationPreemptiveProblem` for more details.

        """
        return 1

    def is_preemptible(self, task: Task) -> bool:
        """Tell wether a task is preemptible, i.e. can be split into several subtasks."""
        # Use rather `self.get_nb_max_subtasks()`, which use a consolidated value,
        # rather than raw `self.get_nb_max_preemptions()`.
        return self.get_nb_max_subtasks(task) > 1

    def get_nb_max_subtasks(self, task: Task) -> int:
        """Get the maximum number of subtasks allowed to perform the task.

        We compute a consolidated number from
        - max number of preemptions
        - min duration per subtask and max duration of the task

        """
        return min(
            self.get_nb_max_preemptions(task) + 1,
            max(
                # max number of subintervals of size min_duration_per_subtask in (0, max_active_duration)
                math.floor(
                    self.get_max_active_duration(task)
                    / self.get_min_duration_per_subtask(task)
                ),
                1,  # at least one subtask, even if min_duration_per_task > max_active_duration
            ),
        )

    def get_max_duration(self, task: Task) -> int:
        """Get max duration of a task.

        In case of preemption, as it takes into account potential breaks,
        it is equal to horizon - min_start

        """
        if self.is_preemptible(task):
            return self.get_makespan_upper_bound()
        else:
            return super().get_max_duration(task)

    def has_preemptible_tasks(self) -> bool:
        """The problem has any preemptible task."""
        return any(self.is_preemptible(task) for task in self.tasks_list)


class SchedulingPreemptiveSolution(SchedulingSolution[Task]):
    problem: SchedulingPreemptiveProblem[Task]

    @abstractmethod
    def get_subtasks_intervals(self, task: Task) -> list[tuple[int, int]]:
        """Get start and end times of each subtask required to perform the given task.

        Will return a list of the form
            [(start_1, end_1), ..., (start_k, end_k)]
        with start_i, end_i being the start and end times of i-th subtask,
        and k being the number of subtasks (i.e. number of preemptions + 1).

        The times must be increasing and verify:
            start_i < end_i for all i if k>1
            start_1 <= end_1 if k==1
            end_i < start_j if i<j

        If the task is optional and not present, must return an empty list.

        Args:
            task: task if interest

        Returns:
            [(start_1, end_1), ..., (start_k, end_k)]

        """
        ...

    def get_nb_subtasks(self, task) -> int:
        """Get number of subasks required to perform the task."""
        return len(self.get_subtasks_intervals(task))

    def get_nb_preemptions(self, task) -> int:
        """Get number of times the task has been preempted.

        Null if the task is absent (no subtask interval).

        """
        return max(self.get_nb_subtasks(task) - 1, 0)

    def get_total_nb_preemptions(self) -> int:
        """Get number of preemptions over all tasks."""
        return sum(self.get_nb_preemptions(task) for task in self.problem.tasks_list)

    def get_end_time(self, task: Task) -> int | AbsentValue:
        intervals = self.get_subtasks_intervals(task)
        if len(intervals) > 0:
            return intervals[-1][-1]
        else:
            return AbsentValue.ABSENT

    def get_start_time(self, task: Task) -> int | AbsentValue:
        intervals = self.get_subtasks_intervals(task)
        if len(intervals) > 0:
            return intervals[0][0]
        else:
            return AbsentValue.ABSENT

    def is_scheduled(self, task: Task) -> bool:
        return len(self.get_subtasks_intervals(task)) > 0

    def get_active_duration(self, task: Task) -> int | AbsentValue:
        intervals = self.get_subtasks_intervals(task)
        if len(intervals) > 0:
            return sum((end_i - start_i) for start_i, end_i in intervals)
        else:
            return AbsentValue.ABSENT

    def check_preemption(self) -> bool:
        """Check that preemption thresholds.

        - nb of preemptions <= nb max of preemptions
        - duration of each subtask >= min duration subtask

        nb of preemption is below threshold defined in problem."""
        for task in self.problem.tasks_list:
            nb_subtasks = self.get_nb_subtasks(task)
            if nb_subtasks > self.problem.get_nb_max_subtasks(task):
                logger.debug(
                    f"The number of subtasks is over max number allowed for task {task}."
                )
                return False
            if nb_subtasks > 1:
                min_duration = self.problem.get_min_duration_per_subtask(task)
                min_timelag = self.problem.get_min_timelag_between_subtasks(task)
                previous_end = -min_timelag
                for start, end in self.get_subtasks_intervals(task):
                    if end - start < min_duration:
                        logger.debug(
                            "The duration of a subtask "
                            f"is below the minimum duration required for preempted task {task}."
                        )
                        return False
                    if start - previous_end < min_timelag:
                        logger.debug(
                            "The timelag between two subtasks "
                            f"is below the minimum timelag required for preempted task {task}."
                        )
                        return False
                    previous_end = end

        return True


class WithoutPreemptionSolution(SchedulingPreemptiveSolution[Task]):
    """Mixin to simplify deriving from GenericSchedulingSolution when no preemption is possible."""

    @abstractmethod
    def get_end_time(self, task: Task) -> int | AbsentValue:
        """Get end time of the task

        Hypothesis:
            The returned time can have AbsentValue.ABSENT only if `self.is_present(task) is False`.

        Args:
            task:

        Returns:

        """
        ...

    @abstractmethod
    def get_start_time(self, task: Task) -> int | AbsentValue:
        """Get start time of the task

        Hypothesis:
            The returned time can have AbsentValue.ABSENT only if `self.is_present(task) is False`.

        Args:
            task:

        Returns:

        """
        ...

    def get_subtasks_intervals(self, task: Task) -> list[tuple[int, int]]:
        start = self.get_start_time(task)
        end = self.get_end_time(task)
        if start is AbsentValue.ABSENT or end is AbsentValue.ABSENT:
            return []
        else:
            return [(start, end)]
