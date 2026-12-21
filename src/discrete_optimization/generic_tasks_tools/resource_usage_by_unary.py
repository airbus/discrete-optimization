#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from __future__ import annotations

from typing import Generic

from discrete_optimization.generic_tasks_tools.allocation import (
    Task,
    UnaryResource,
)
from discrete_optimization.generic_tasks_tools.allocation_preemptive import (
    AllocationPreemptiveProblem,
    AllocationPreemptiveSolution,
)
from discrete_optimization.generic_tasks_tools.cumulative_resource import (
    CumulativeResource,
    CumulativeResourceProblem,
    CumulativeResourceSolution,
    OtherCalendarResource,
    Resource,
)
from discrete_optimization.generic_tasks_tools.utils import optional_override


class CumulativeResourceUsageByUnaryResourceProblem(
    AllocationPreemptiveProblem[Task, UnaryResource],
    CumulativeResourceProblem[Task, CumulativeResource, OtherCalendarResource],
    Generic[Task, CumulativeResource, OtherCalendarResource, UnaryResource],
):
    @optional_override
    def get_resource_consumption_when_unary_resource_allocated(
        self,
        task: Task,
        mode: int,
        resource: CumulativeResource,
        unary_resource: UnaryResource,
    ):
        return 0

    def has_any_resource_consumption_depend_on_unary_resource(self):
        return any(
            len(self.get_non_zero_mode_res_unary(task)) > 0 for task in self.tasks_list
        )

    def get_tasks_of_interest_with_unary_resource_dependency_for_resource(
        self, resource: CumulativeResource
    ):
        return set(
            [
                t
                for t in self.tasks_list
                if any(
                    self.get_resource_consumption_when_unary_resource_allocated(
                        task=t, mode=m, resource=resource, unary_resource=ur
                    )
                    > 0
                    for m in self.get_task_modes(t)
                    for ur in self.unary_resources_list
                )
            ]
        )

    def get_non_zero_mode_res_unary(
        self, task: Task
    ) -> list[tuple[int, CumulativeResource, UnaryResource]]:
        return [
            (mode, res, unary)
            for mode in self.get_task_modes(task)
            for res in self.cumulative_resources_list
            for unary in self.unary_resources_list
            if self.get_resource_consumption_when_unary_resource_allocated(
                task, mode, res, unary
            )
            > 0
        ]


class CumulativeResourceUsageByUnaryResourceSolution(
    AllocationPreemptiveSolution[Task, UnaryResource],
    CumulativeResourceSolution[Task, CumulativeResource, OtherCalendarResource],
    Generic[Task, CumulativeResource, OtherCalendarResource, UnaryResource],
):
    problem: CumulativeResourceUsageByUnaryResourceProblem[
        Task, CumulativeResource, OtherCalendarResource, UnaryResource
    ]

    def get_resource_consumption_by_unary_allocation(
        self, task: Task, resource: CumulativeResource, i_subtask: int = 0
    ):
        if not self.is_present(task):
            return 0
        mode = self.get_mode(task)
        allocated = self.get_subtask_allocation(task=task, i_subtask=i_subtask)
        value = 0
        for unary in allocated:
            value += (
                self.problem.get_resource_consumption_when_unary_resource_allocated(
                    task=task, mode=mode, resource=resource, unary_resource=unary
                )
            )
        return value

    def get_calendar_resource_consumption(
        self, resource: Resource, task: Task, i_subtask: int = 0
    ) -> int:
        return super().get_calendar_resource_consumption(
            resource=resource, task=task, i_subtask=i_subtask
        ) + self.get_resource_consumption_by_unary_allocation(
            task=task, resource=resource, i_subtask=i_subtask
        )
