#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from abc import abstractmethod
from typing import Generic

from discrete_optimization.generic_tasks_tools.allocation import (
    AllocationProblem,
    AllocationSolution,
    NoUnaryResource,
    UnaryResource,
    WithoutAllocationProblem,
    WithoutAllocationSolution,
)
from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.preemptive import (
    SchedulingPreemptiveProblem,
    SchedulingPreemptiveSolution,
)
from discrete_optimization.generic_tasks_tools.utils import (
    optional_override_implem,
)


class AllocationPreemptiveProblem(
    SchedulingPreemptiveProblem[Task],
    AllocationProblem[Task, UnaryResource],
    Generic[Task, UnaryResource],
):
    """Mixin for allocation problems with preemtible tasks.

    The allocated unary resources can change from a subtask to another one, when a task is preempted.

    """

    same_allocation_after_preemption: bool = False
    """Flag telling whether the allocation must remain the same between subtasks of a given task."""

    @optional_override_implem
    def get_min_timelag_between_subtasks(self, task: Task) -> int:
        """ "Get minimum timelag between subtasks.

        Default to 1 if the allocation do not change between task (chaining subtasks can be merged),
        and to 0 if the allocation changes (new subtask can be created to allocated another resource).

        """
        if self.same_allocation_after_preemption:
            return super().get_min_timelag_between_subtasks(task)
        else:
            # If the allocated unary resources can change, allow chaining subtasks
            return 0


class AllocationPreemptiveSolution(
    SchedulingPreemptiveSolution[Task],
    AllocationSolution[Task, UnaryResource],
    Generic[Task, UnaryResource],
):
    """Mixin for solution to allocation problems with preemtible tasks."""

    @abstractmethod
    def is_allocated_to_subtask(
        self, task: Task, unary_resource: UnaryResource, i_subtask: int = 0
    ) -> bool:
        """Return the usage of the unary resource for the given task and subtask in case of preemption.

        Args:
            task:
            unary_resource:
            i_subtask: index of the subtask considered

        Returns:

        """
        ...

    def is_allocated(self, task: Task, unary_resource: UnaryResource) -> bool:
        return any(
            self.is_allocated_to_subtask(
                task=task, unary_resource=unary_resource, i_subtask=i_subtask
            )
            for i_subtask in range(self.get_nb_subtasks(task))
        )

    def get_subtask_allocation(self, task: Task, i_subtask: int) -> set[UnaryResource]:
        return {
            unary_resource
            for unary_resource in self.problem.unary_resources_list
            if self.is_allocated_to_subtask(
                task=task, unary_resource=unary_resource, i_subtask=i_subtask
            )
        }


class WithoutAllocationPreemptiveProblem(
    WithoutAllocationProblem[Task],
    AllocationPreemptiveProblem[Task, NoUnaryResource],
    Generic[Task],
):
    """Mixin to simplify deriving from GenericSchedulingProblem when no allocation is needed."""

    ...


class WithoutAllocationPreemptiveSolution(
    WithoutAllocationSolution[Task],
    AllocationPreemptiveSolution[Task, NoUnaryResource],
    Generic[Task],
):
    """Mixin to simplify deriving from GenericSchedulingSolution when no allocation is needed."""

    def is_allocated_to_subtask(
        self, task: Task, unary_resource: NoUnaryResource, i_subtask: int = 0
    ) -> bool:
        return False
