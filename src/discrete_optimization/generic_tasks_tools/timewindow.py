#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
import logging
from typing import Generic

from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.enums import MinOrMax, StartOrEnd
from discrete_optimization.generic_tasks_tools.scheduling import (
    SchedulingProblem,
    SchedulingSolution,
)
from discrete_optimization.generic_tasks_tools.utils import optional_override

logger = logging.getLogger(__name__)


class TimewindowProblem(SchedulingProblem[Task], Generic[Task]):
    """Class for problem having time windows between tasks."""

    def get_task_bound(
        self, task: Task, start_or_end: StartOrEnd, min_or_max: MinOrMax
    ) -> int:
        """Get a lower or upper bound on a task start or end.

        Args:
            task:
            start_or_end:
            min_or_max: min -> lower bound, max -> upper bound

        Returns:

        """
        if min_or_max == MinOrMax.MIN:
            return self.get_task_start_or_end_lower_bound(
                task=task, start_or_end=start_or_end
            )
        else:
            return self.get_task_start_or_end_upper_bound(
                task=task, start_or_end=start_or_end
            )

    @optional_override
    def get_task_start_or_end_lower_bound(
        self, task: Task, start_or_end: StartOrEnd
    ) -> int:
        """Get a lower bound on start or end of a given task as specified by the problem.

        For tighter computed bounds, see `GenericSchedulingProblem.get_tight_task_start_or_end_lower_bound()` and
        `GenericSchedulingProblem.compute_task_bounds()`.

        Default implementation: 0

        Args:
            task:
            start_or_end:

        Returns:

        """
        return 0

    @optional_override
    def get_task_start_or_end_upper_bound(
        self, task: Task, start_or_end: StartOrEnd
    ) -> int:
        """Get an upper bound on start or end of a given task as specified by the problem.

        For tighter computed bounds, see `GenericSchedulingProblem.get_tight_task_start_or_end_upper_bound()` and
        `GenericSchedulingProblem.compute_task_bounds()`.

        Default implementation: makespan upper bound

        Args:
            task:
            start_or_end:

        Returns:

        """
        return self.get_makespan_upper_bound()

    def get_makespan_lower_bound(self, **kwargs) -> int:
        """Get a lower bound on global makespan.

        Tight bounds on last tasks can be used to get a better makespan lower bound.

        """
        last_mandatory_tasks = tuple(
            task for task in self.get_last_tasks() if not self.is_optional(task)
        )
        if len(last_mandatory_tasks) > 0:
            # look only mandatory last tasks
            return max(
                self.get_task_start_or_end_tighter_lower_bound(
                    task=task, start_or_end=StartOrEnd.END, **kwargs
                )
                for task in last_mandatory_tasks
            )
        else:
            # look all mandatory tasks (as only optional tasks in last tasks)
            mandatory_tasks = tuple(
                task for task in self.tasks_list if not self.is_optional(task)
            )
            if len(mandatory_tasks) > 0:
                return max(
                    self.get_task_start_or_end_tighter_lower_bound(
                        task=task, start_or_end=StartOrEnd.END, **kwargs
                    )
                    for task in self.tasks_list
                    if not self.is_optional(task)
                )
            else:
                return 0

    def get_task_start_or_end_tighter_lower_bound(
        self,
        task: Task,
        start_or_end: StartOrEnd,
        horizon: int | None = None,
    ) -> int:
        """Get a tighter lower bound on task start or end using possible durations.

        Args:
            horizon: new horizon to take into account when computing tighter bounds,
                default to problem horizon.

        """
        if horizon is None:
            horizon = self.get_makespan_upper_bound()
        if start_or_end == StartOrEnd.START:
            return max(  # best bound between:
                # default bound
                0,
                # initial pb bound
                self.get_task_start_or_end_lower_bound(
                    task=task, start_or_end=StartOrEnd.START
                ),
                # bound deduced from initial end lower bound and max duration
                self.get_task_start_or_end_lower_bound(
                    task=task, start_or_end=StartOrEnd.END
                )
                - self.get_max_duration(task=task),
            )
        else:
            return max(  # best bound between:
                # default bound
                0,
                # initial pb bound
                self.get_task_start_or_end_lower_bound(
                    task=task, start_or_end=StartOrEnd.END
                ),
                # bound deduced from initial start lower bound and min duration
                max(
                    self.get_task_start_or_end_lower_bound(
                        task=task, start_or_end=StartOrEnd.START
                    ),
                    0,  # clip at 0
                )
                + self.get_min_duration(task=task),
            )

    def get_task_start_or_end_tighter_upper_bound(
        self,
        task: Task,
        start_or_end: StartOrEnd,
        horizon: int | None = None,
    ) -> int:
        """Get a tighter upper bound on task start or end using possible durations.

        Args:
            horizon: new horizon to take into account when computing tighter bounds,
                default to problem horizon.

        """
        if horizon is None:
            horizon = self.get_makespan_upper_bound()
        if start_or_end == StartOrEnd.START:
            return min(  # best bound between:
                # initial pb bound
                self.get_task_start_or_end_upper_bound(
                    task=task, start_or_end=StartOrEnd.START
                ),
                # bound deduced from initial end upper bound (clipped at new horizon) and min duration
                min(
                    self.get_task_start_or_end_upper_bound(
                        task=task, start_or_end=StartOrEnd.END
                    ),
                    horizon,  # new horizon
                )
                - self.get_min_duration(task=task),
            )
        else:
            return min(  # best bound between:
                # default bound: new horizon
                horizon,
                # initial pb bound
                self.get_task_start_or_end_upper_bound(
                    task=task, start_or_end=StartOrEnd.END
                ),
                # bound deduced from initial start upper bound and max duration
                self.get_task_start_or_end_upper_bound(
                    task=task, start_or_end=StartOrEnd.START
                )
                + self.get_max_duration(task=task),
            )

    def compute_tighter_task_bounds(
        self, horizon: int | None = None
    ) -> dict[Task, tuple[int, int, int, int]]:
        """Compute tighter task bounds from problem time windows and min-max tak durations.

        Args:
            horizon: new horizon to take into account when computing tighter bounds,
                default to problem horizon.

        Returns:
            {task: (start_lower_bound, end_lower_bound, start_upper_bound, end_upper_bound)}

        """
        if horizon is None:
            horizon = self.get_makespan_upper_bound()
        return {
            task: (
                self.get_task_start_or_end_tighter_lower_bound(
                    task=task,
                    start_or_end=StartOrEnd.START,
                    horizon=horizon,
                ),
                self.get_task_start_or_end_tighter_lower_bound(
                    task=task,
                    start_or_end=StartOrEnd.END,
                    horizon=horizon,
                ),
                self.get_task_start_or_end_tighter_upper_bound(
                    task=task,
                    start_or_end=StartOrEnd.START,
                    horizon=horizon,
                ),
                self.get_task_start_or_end_tighter_upper_bound(
                    task=task,
                    start_or_end=StartOrEnd.END,
                    horizon=horizon,
                ),
            )
            for task in self.tasks_list
        }


class TimewindowSolution(SchedulingSolution[Task], Generic[Task]):
    """Class for solution of problems having time windows between tasks."""

    problem: TimewindowProblem[Task]

    def check_time_windows(self) -> bool:
        """check whether time windows are respected."""
        for task in self.get_present_tasks():
            start = self.get_start_time(task)
            if start < self.problem.get_task_start_or_end_lower_bound(
                task=task, start_or_end=StartOrEnd.START
            ) or start > self.problem.get_task_start_or_end_upper_bound(
                task=task, start_or_end=StartOrEnd.START
            ):
                logger.debug(f"Window for start of {task} is not respected.")
                return False
            end = self.get_end_time(task)
            if end < self.problem.get_task_start_or_end_lower_bound(
                task=task, start_or_end=StartOrEnd.END
            ) or end > self.problem.get_task_start_or_end_upper_bound(
                task=task, start_or_end=StartOrEnd.END
            ):
                logger.debug(f"Window for end of {task} is not respected.")
                return False

        return True
