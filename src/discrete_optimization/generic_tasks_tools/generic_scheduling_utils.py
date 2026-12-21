#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections import defaultdict
from collections.abc import Container
from dataclasses import dataclass, field
from typing import Any, Generic

from discrete_optimization.generic_tasks_tools.allocation import UnaryResource
from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.enums import AbsentValue, StartOrEnd
from discrete_optimization.generic_tasks_tools.skill import Skill


@dataclass
class SubTaskVariable(Generic[UnaryResource, Skill]):
    """Subtask characteristic in a generic preemptive scheduling solution."""

    start: int
    end: int
    allocated: dict[UnaryResource, set[Skill]] = field(
        default_factory=dict
    )  # resources allocated to the subtask


@dataclass
class TaskVariable(Generic[UnaryResource, Skill]):
    """Task characteristics found in a generic scheduling solution."""

    mode: int | AbsentValue  # chosen mode for the task
    subtasks: list[SubTaskVariable[UnaryResource, Skill]] = field(default_factory=list)
    batch_assignment: Any | None = None  # batch ID if task is assigned to a batch
    info: dict[str, Any] = field(
        default_factory=dict
    )  # additional information if needed

    @property
    def nb_preemptions(self) -> int:
        return max(len(self.subtasks) - 1, 0)

    @property
    def start(self) -> int | AbsentValue:
        if self.subtasks:
            return self.subtasks[0].start
        else:
            return AbsentValue.ABSENT

    @property
    def end(self) -> int | AbsentValue:
        if self.subtasks:
            return self.subtasks[-1].end
        else:
            return AbsentValue.ABSENT

    @property
    def is_present(self) -> bool:
        return len(self.subtasks) > 0 and not isinstance(self.mode, AbsentValue)

    @property
    def allocated(self) -> dict[UnaryResource, set[Skill]]:
        if len(self.subtasks) == 1:
            return self.subtasks[0].allocated
        elif len(self.subtasks) > 1:
            merged_allocated = defaultdict(set)
            for subtask in self.subtasks:
                for k, values in subtask.allocated.items():
                    merged_allocated[k].update(values)
            return merged_allocated
        else:
            return {}

    def get_start_or_end(self, start_or_end: StartOrEnd) -> int | AbsentValue:
        if start_or_end == StartOrEnd.START:
            return self.start
        else:
            return self.end


@dataclass
class RawSolution(Generic[Task, UnaryResource, Skill]):
    """Raw format for a generic scheduling solution

    Does not inherit from d-o `Solution` class.

    You can do `raw_sol_1 | raw_sol_2`, it will return another raw solution merging both `task_variables` dictionaries,
    but dropping metadata.

    ."""

    task_variables: dict[Task, TaskVariable[UnaryResource, Skill]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __or__(
        self, other: RawSolution[Task, UnaryResource, Skill]
    ) -> RawSolution[Task, UnaryResource, Skill]:
        return RawSolution(
            task_variables=self.task_variables | other.task_variables,
            metadata=self.metadata | other.metadata,
        )

    def take_subset(
        self, tasks: Container[Task]
    ) -> RawSolution[Task, UnaryResource, Skill]:
        """Take a subset of the solution by keeping only variables associated to given tasks

        Args:
            tasks: subset of tasks to keep

        Returns:
            The raw solution with variables for given tasks. Any metadata is dropped.

        """
        return RawSolution(
            task_variables={
                task: task_variable
                for task, task_variable in self.task_variables.items()
                if task in tasks
            },
            metadata=self.metadata,
        )


class Objective:
    """Names of possible objective for a generic scheduling problem.

    Will be used by the objective computers and thus be found in
    - ObjectiveRegister
    - ParamsObjectiveFunction
    - problem.evaluate() output keys

    """

    MAKESPAN = "makespan"
    """Global makespan of the schedule, to minimize."""
    NB_TASKS_ALLOCATED = "nb_tasks_allocated"
    """Number of tasks with at least one resource allocated, to maximize."""
    NB_TASKS_SCHEDULED = "nb_tasks_scheduled"
    """Number of tasks actually scheduled, to maximize (usually)."""
    NB_UNARY_RESOURCES_USED = "nb_unary_resources_used"
    """Number of allocated unary resources, to minimize."""
    CALENDAR_RESOURCES_LEVELS = "calendar_resources_levels"
    """Weighted sum of resources levels (i.e. needed capacities), to minimize.
    """
    # DISPERSION_WORKLOAD = "dispersion_workload"
    NON_RENEWABLE_RESOURCES_LEVELS = "non_renewable_resources_levels"
    """Weighted sum of non-renewable resources levels (i.e. needed capacities), to minimize.
    """
    ALLOCATION_CHANGES = "allocation_changes"
    ALLOCATION_COST = "allocation_cost"
    MODE_COST = "mode_cost"
    EARLINESS_TARDINESS = "earliness_tardiness"
    EARLINESS_ONLY = "earliness_only"
    TARDINESS_ONLY = "tardiness_only"
    SCHEDULE_CHANGES = "scheduling_changes"

    NB_CAL_PREEMPTED_TASKS = "nb_cal_preempted_tasks"
    COST_ON_ALTERNATIVE_SUBPROBLEMS = "cost_on_alternatives_subproblem"
    CUMUL_COST = "cumulative_cost"
    TIME_PENALTY = "time_penalty"
    # Generalize makespan notably.
    WEIGHTED_SUM_START_OR_END = "weighted_sum_start_or_end"
    WEIGHTED_SUM_START_OR_END_ENTITIES = "weighted_sum_start_or_end_entities"

    WEIGHTED_NB_LATE_TASKS = "weighted_nb_late_tasks"
    # correct the end of task when part of a batch: different cpsat modeling
    WEIGHTED_NB_LATE_TASKS_BATCH = "weighted_nb_late_tasks_batch"
    ROUTING_COSTS = "routing_costs"

    NB_PREEMPTIONS = "nb_preemptions"

    CUSTOM = "custom_objective"

    @classmethod
    def get_list_objectives(cls) -> list[str]:
        """Get list of available objectives for a scheduling problem."""
        return [
            obj
            for k, obj in vars(cls).items()
            if not k.startswith("_") and k[0].isupper()
        ]
