#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
import logging
from abc import abstractmethod
from functools import reduce
from typing import Generic

from discrete_optimization.generic_tasks_tools.allocation import (
    MultimodeAllocationProblem,
    UnaryResource,
)
from discrete_optimization.generic_tasks_tools.allocation_preemptive import (
    AllocationPreemptiveProblem,
)
from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.solvers.cp.base.allocation import (
    AllocationCpSolver,
    MultimodeAllocationCpSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.preemptive import (
    SchedulingPreemptiveCpSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.typing import LinearExpr
from discrete_optimization.generic_tasks_tools.solvers.cp.utils import is_a_trivial_zero

logger = logging.getLogger(__name__)


class AllocationPreemptiveCpSolver(
    SchedulingPreemptiveCpSolver[Task],
    AllocationCpSolver[Task, UnaryResource],
    Generic[Task, UnaryResource],
):
    """Mixin for cp solvers for allocation problems with preemtible tasks.

    The allocated unary resources can change from a subtask to another one, when a task is preempted.

    """

    problem: AllocationPreemptiveProblem[Task, UnaryResource]

    @abstractmethod
    def get_subtask_unary_resource_is_present_variable(
        self, task: Task, unary_resource: UnaryResource, i_subtask: int
    ) -> LinearExpr:
        """Return a 0-1 variable/expression telling if the unary_resource is used for the given subtask.

        This variable should be 0 whenever the subtask is absent.

        NB: sometimes the given resource is never to be used by a task and the variable has not been created.
        The convention is to return 0 in that case.

        """
        ...

    def get_task_unary_resource_is_present_variable(
        self, task: Task, unary_resource: UnaryResource
    ) -> LinearExpr:
        if (
            not self.problem.is_preemptible(task)
            or self.problem.same_allocation_after_preemption
        ):
            # first subtask allocation is the allocation for the task
            return self.get_subtask_unary_resource_is_present_variable(
                task=task, unary_resource=unary_resource, i_subtask=0
            )
        else:
            # take union of all subtasks allocations
            is_present_subtasks = tuple(
                is_present_subtask
                for i_subtask in range(self.problem.get_nb_max_subtasks(task))
                if not is_a_trivial_zero(
                    (
                        is_present_subtask
                        := self.get_subtask_unary_resource_is_present_variable(
                            task=task,
                            unary_resource=unary_resource,
                            i_subtask=i_subtask,
                        )
                    )
                )
            )
            if len(is_present_subtasks) > 0:
                return self.at_least_one(is_present_subtasks)
            else:
                return 0

    def add_unary_resources_per_task_constraints(self):
        """Add constraints on number min/max of allocated resources per *subtask*.

        According to options `at_most_one_unary_resource_per_task` and `exactly_one_unary_resource_per_task`.

        """
        if (
            self.exactly_one_unary_resource_per_task
            and not self.at_most_one_unary_resource_per_task
        ):
            # warning if not exactly => at_most
            logger.warning(
                "`at_most_one_unary_resource_per_task` is False while `exactly_one_unary_resource_per_task` is True. "
                "`exactly_one_unary_resource_per_task` will take the precedence."
            )
        if (
            self.exactly_one_unary_resource_per_task
            or self.at_most_one_unary_resource_per_task
        ):
            for task in self.problem.tasks_list:
                for i_subtask in range(self.problem.get_nb_max_subtasks(task)):
                    list_is_allocated_variables = [
                        is_present
                        for unary_resource in self.subset_unaryresources_allowed
                        # filter out trivial 0's corresponding to incompatible (task, resource)
                        if not (
                            is_a_trivial_zero(
                                is_present
                                := self.get_subtask_unary_resource_is_present_variable(
                                    task=task,
                                    unary_resource=unary_resource,
                                    i_subtask=i_subtask,
                                )
                            )
                        )
                    ]
                    if (
                        len(list_is_allocated_variables) > 0
                        and self.exactly_one_unary_resource_per_task
                    ):
                        if self.problem.is_optional(task) or i_subtask > 0:
                            # enforce exactly one allocation only if subtask is not absent
                            # NB: only_enforce_if does not work with `add_exactly_one`constraint, so use self.sum()==1 instead
                            # see https://groups.google.com/g/or-tools-discuss/c/2G4Y7AArZks
                            self.add_implication(
                                self.get_subtask_is_present_variable(
                                    task=task, i_subtask=i_subtask
                                ),
                                self.sum(list_is_allocated_variables) == 1,
                            )
                        else:
                            self.add_exactly_one(list_is_allocated_variables)
                    elif (
                        len(list_is_allocated_variables) > 1
                        and self.at_most_one_unary_resource_per_task
                    ):
                        self.add_at_most_one(list_is_allocated_variables)

    def add_same_unary_allocation_constraints(self):
        for set_tasks in self.problem.get_same_unary_allocation():
            common_ur = reduce(
                lambda x, y: x.intersection(self.compatible_unary_resources(y)),
                list(set_tasks),
                set(self.problem.unary_resources_list),
            )
            if all(not self.problem.is_preemptible(task) for task in set_tasks):
                # can only use `add_allowed_assignments()` for literals in some frameworks
                for c_ur in common_ur:
                    self.add_allowed_assignments(
                        [
                            self.get_task_unary_resource_is_present_variable(task, c_ur)
                            for task in set_tasks
                        ],
                        [
                            tuple([1] * len(set_tasks)),
                            tuple([0] * len(set_tasks)),
                        ],
                    )
            # Redundant (but necessary if previous constraint skipped because of preemption)
            list_tasks = list(set_tasks)
            for c_ur in common_ur:
                for i in range(len(list_tasks) - 1):
                    self.add_bool_constraint(
                        self.get_task_unary_resource_is_present_variable(
                            list_tasks[i], c_ur
                        )
                        == self.get_task_unary_resource_is_present_variable(
                            list_tasks[i + 1], c_ur
                        )
                    )

    def add_incompatible_unary_allocation_constraints(self):
        for tasks_subset in self.problem.get_incompatible_unary_allocation():
            if len(tasks_subset) >= 2:
                potential_unary_resources = set().union(
                    *(self.compatible_unary_resources(task) for task in tasks_subset)
                )
                for ur in potential_unary_resources:
                    if any(self.problem.is_preemptible(task) for task in tasks_subset):
                        # cannot use `add_at_most_one` on expressions in some frameworks
                        self.add_bool_constraint(
                            self.sum(
                                self.get_task_unary_resource_is_present_variable(
                                    task=task, unary_resource=ur
                                )
                                for task in tasks_subset
                            )
                            <= 1
                        )
                    else:
                        self.add_at_most_one(
                            self.get_task_unary_resource_is_present_variable(
                                task=task, unary_resource=ur
                            )
                            for task in tasks_subset
                        )


class MultimodeAllocationPreemptiveProblem(
    AllocationPreemptiveProblem[Task, UnaryResource],
    MultimodeAllocationProblem[Task, UnaryResource],
):
    pass


class MultimodeAllocationPreemptiveCpSolver(
    AllocationPreemptiveCpSolver[Task, UnaryResource],
    MultimodeAllocationCpSolver[Task, UnaryResource],
):
    problem: MultimodeAllocationPreemptiveProblem[Task, UnaryResource]

    def create_compatibility_task_mode_unary_resource_constraint(self):
        for task in self.problem.tasks_list:
            ur = self.compatible_unary_resources(task)
            for u in ur:
                forbidden_modes = (
                    self.problem.get_forbidden_modes_for_task_and_unary_resource(
                        task, unary_resource=u
                    )
                )
                for fm in forbidden_modes:
                    lit1 = self.get_task_mode_is_present_variable(task=task, mode=fm)
                    for i_subtask in range(self.problem.get_nb_max_subtasks(task)):
                        lit2 = self.get_subtask_unary_resource_is_present_variable(
                            task=task, unary_resource=u, i_subtask=i_subtask
                        )
                        self.add_at_most_one([lit1, lit2])
