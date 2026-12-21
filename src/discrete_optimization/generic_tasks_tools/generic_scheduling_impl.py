#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from __future__ import annotations

from collections.abc import Container, Hashable, Iterable
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import wrapt

from discrete_optimization.generic_tasks_tools.alternative_subproblems import (
    AlternativeSchedulingSubProblem,
)
from discrete_optimization.generic_tasks_tools.batching import Batch
from discrete_optimization.generic_tasks_tools.calendar_resource import (
    convert_availability_intervals_to_calendar,
    convert_calendar_to_availability_intervals,
)
from discrete_optimization.generic_tasks_tools.entities import SchedulingEntity
from discrete_optimization.generic_tasks_tools.enums import (
    AbsentValue,
    MinOrMax,
    StartOrEnd,
)
from discrete_optimization.generic_tasks_tools.generic_scheduling import (
    GenericSchedulingProblem,
    GenericSchedulingSolution,
)
from discrete_optimization.generic_tasks_tools.generic_scheduling_utils import (
    RawSolution,
)
from discrete_optimization.generic_tasks_tools.multimode import ModeConstraintType
from discrete_optimization.generic_tasks_tools.objectives.makespan import (
    MakespanObjectiveComputer,
)
from discrete_optimization.generic_tasks_tools.objectives.objective_computer import (
    ObjectiveComputer,
)
from discrete_optimization.generic_tasks_tools.resource_blocking import (
    FlexibleGapBlockingConstraint,
    SpanBlockingConstraint,
)
from discrete_optimization.generic_tasks_tools.routing import (
    OrderedRoutingEntity,
    RoutingEntity,
)
from discrete_optimization.generic_tasks_tools.utils import optional_override_implem
from discrete_optimization.generic_tools.do_problem import (
    Solution,
)
from discrete_optimization.generic_tools.encoding_register import EncodingRegister

# types for annotations
Skill = Hashable
NonSkillCumulativeResource = Hashable
NonRenewableResource = Hashable
UnaryResource = Hashable
Task = Hashable
CumulativeResource = NonSkillCumulativeResource | Skill
Resource = CumulativeResource | UnaryResource  # calendar resources
ExclusionResource = Hashable
AnyResource = NonRenewableResource | Resource
UnaryAvailabilityIntervals = list[tuple[int, int]]  # start, end
AvailabilityIntervals = list[tuple[int, int, int]]  # start, end, value
TimeWindows = tuple[
    int | None, int | None, int | None, int | None
]  # start_lb, end_lb, start_ub, end_ub


@dataclass
class BatchingData:
    """Container for all batching-related data.

    This dataclass groups all batching parameters together for cleaner problem specification.
    """

    # Batch membership and constraints
    fixed_batches: list[Batch] = field(default_factory=list)
    batch_size_bounds: dict[Hashable, tuple[int | None, int | None]] = field(
        default_factory=dict
    )
    batch_optional: dict[Hashable, bool] = field(default_factory=dict)

    # Task properties
    task_sizes: dict[Task, int | float | tuple[int | float, ...]] = field(
        default_factory=dict
    )
    task_attributes: dict[Task, Hashable] = field(default_factory=dict)
    task_batching_mandatory: set[Task] = field(default_factory=set)
    task_batching_forbidden: set[Task] = field(default_factory=set)

    # Batch properties
    batch_capacities: dict[Hashable, int | float | tuple[int | float, ...]] = field(
        default_factory=dict
    )
    batch_duration_bounds: dict[
        Hashable, dict[frozenset[Task], tuple[int | None, int | None]]
    ] = field(default_factory=dict)
    # Task compatibility
    incompatible_task_pairs: set[frozenset[Task]] = field(default_factory=set)
    # Setup times/costs
    # setup_times: dict[tuple[Hashable | None, Hashable | None], int] = field(default_factory=dict)
    # setup_costs: dict[tuple[Hashable | None, Hashable | None], float] = field(default_factory=dict)

    # Symmetry breaking
    batch_presence_chains: list[list[Hashable]] = field(default_factory=list)

    # Default values
    default_task_size: int | float | tuple[int | float, ...] = 1
    default_batch_capacity: int | float | tuple[int | float, ...] = float("inf")
    default_batch_optional: bool = True


@dataclass
class GenericSchedulingImplProblem(
    GenericSchedulingProblem[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ]
):
    """Generic implementation of a scheduling problem.

    It implements the abstract class `GenericSchedulingProblem`.

    Attributes:
        horizon: max allowed time to finish the tasks
        durations_per_mode: task -> mode -> duration. Tasks durations, mode by mode.
            This is used to know all available tasks, all available modes for a given task, and corresponding durations.
        nb_max_preemptions: maximum number of preemptions for each task
        min_duration_per_subtask: minimum duration of a subtask when the task is preempted
        min_timelag_between_subtasks: minimum time lag to respect between subtasks when the task is preempted
        resource_consumptions: task -> mode -> resource -> conso.
            Cumulative or non-renewable resource consumption, task by task, mode by mode. The resource can be a skill.
            Missing key => conso = 0
        successors: maps a task to its successors in the precedence graph.
            Each successor task must start after the given task ends.
            Default to no precedence constraints. Note that a consolidated version of it will
            be constructed using the time lags constraints.
        unary_resources: available unary resources.  Default to none.
        unary_resources_skills: skill values of each unary resource. Missing key => skill value = 0
        unary_resources_availabilities: availability of unary resources on the form of list of intervals (start, end)
            Missing key => always available.
        unary_resources_task_compatibility: maps a task to its compatible unary resources. Missing key => all unary resources allowed.
        skills: available skills
        non_skill_cumulative_resources: cumulative resources (excluding skills) availabilities.
            Format: either int => always available at the given max capacity,
            or list of intervals + capacity (start, end, value)
        non_renewable_resources: non-renewable resources max capacities
        time_windows: maps task to start_lb, end_lb, start_ub, end_ub s.t.
            start_lb <= start(task) <= start_ub and end_lb <= end(task) <= end_ub
            missing or none value means 0 (lb) or self.horizon (ub)
        start_to_start_min_time_lags: min time lags constraints between task starts.
            task1, task2, offset meaning start(task1) + offset <= start(task2)
            Note that using negative offset can model start-to-start max time lags.
        start_to_end_min_time_lags: min time lags constraints first task start and second task end.
            task1, task2, offset meaning start(task1) + offset <= end(task2)
            Note that using negative offset can model end-to-start max time lags.
        end_to_start_min_time_lags: min time lags constraints between first task end and second task start.
            task1, task2, offset meaning end(task1) + offset <= start(task2)
            Note that using negative offset can model start-to-end max time lags.
        end_to_end_min_time_lags: min time lags constraints between task ends.
            task1, task2, offset meaning end(task1) + offset <= end(task2)
            Note that using negative offset can model end-to-end max time lags.
        no_overlap_sets: a set of (set of tasks that should not overlap together)
        forbidden_intervals: maps task to forbidden intervals that cannot overlap with it. Missing key => no forbidden intervals.
        flexible_gap_blocking_constraints: list of blocking constraints between entity points.
            Each constraint is (entity1, point1, entity2, point2, resources, metadata).
            Default to no blocking constraints.
        span_blocking_constraints: list of span blocking constraints.
            Each constraint is (tasks, resources, metadata) where tasks is a frozenset.
            Default to no blocking constraints.
        same_unary_allocation: list of tasks subsets that must have same allocation
        incompatible_unary_allocation: list of tasks subsets that can not share same allocated unary resource
        same_allocation_after_preemption: Flag telling whether the allocation must remain the same between subtasks of a given task

    """

    horizon: int
    durations_per_mode: dict[Task, dict[int, int]]
    nb_max_preemptions: dict[Task, int] = field(default_factory=dict)
    min_duration_per_subtask: dict[Task, int] = field(default_factory=dict)
    min_timelag_between_subtasks: dict[Task, int] = field(default_factory=dict)
    resource_consumptions: dict[
        Task, dict[int, dict[CumulativeResource | NonRenewableResource, int]]
    ] = field(default_factory=dict)
    resource_consumptions_dependent: dict[
        Task,
        dict[
            int,
            dict[
                CumulativeResource | NonRenewableResource,
                dict[frozenset[tuple[Task, int]], int],
            ],
        ],
    ] = field(default_factory=dict)
    unary_resource_consumptions_dependent: dict[
        Task,
        dict[
            int,
            dict[CumulativeResource | NonRenewableResource, dict[UnaryResource, int]],
        ],
    ] = field(default_factory=dict)
    successors: dict[Task, set[Task]] = field(default_factory=dict)
    unary_resources: set[UnaryResource] = field(default_factory=set)
    unary_resources_skills: dict[UnaryResource, dict[Skill, int]] = field(
        default_factory=dict
    )
    unary_resources_availabilities: dict[
        UnaryResource,
        UnaryAvailabilityIntervals,
    ] = field(default_factory=dict)
    unary_resources_task_compatibility: dict[Task, set[UnaryResource]] = field(
        default_factory=dict
    )
    unary_resources_task_mode_compatibility: dict[
        Task, dict[UnaryResource, set[int]]
    ] = field(default_factory=dict)
    skills: set[Skill] = field(default_factory=set)
    non_skill_cumulative_resources: dict[
        NonSkillCumulativeResource, int | AvailabilityIntervals
    ] = field(default_factory=dict)
    non_renewable_resources: dict[NonRenewableResource, int] = field(
        default_factory=dict
    )
    time_windows: dict[Task, TimeWindows] = field(default_factory=dict)
    start_to_start_min_time_lags: list[tuple[Task, Task, int]] = field(
        default_factory=list
    )
    start_to_end_min_time_lags: list[tuple[Task, Task, int]] = field(
        default_factory=list
    )
    end_to_start_min_time_lags: list[tuple[Task, Task, int]] = field(
        default_factory=list
    )
    end_to_end_min_time_lags: list[tuple[Task, Task, int]] = field(default_factory=list)
    no_overlap_sets: set[frozenset[Task]] = field(default_factory=set)
    forbidden_intervals: dict[Task, list[tuple[int, int]]] = field(default_factory=dict)
    flexible_gap_blocking_constraints: list[FlexibleGapBlockingConstraint] = field(
        default_factory=list
    )
    span_blocking_constraints: list[SpanBlockingConstraint] = field(
        default_factory=list
    )
    mode_constraints: list[tuple[ModeConstraintType, list[tuple[Task, int]]]] = field(
        default_factory=list
    )
    mode_subset_constraints: list[
        tuple[ModeConstraintType, list[tuple[Task, set[int]]]]
    ] = field(default_factory=list)
    same_unary_allocation: list[set[Task]] = field(default_factory=list)
    incompatible_unary_allocation: list[set[Task]] = field(default_factory=list)
    optional_tasks: set[Task] = field(default_factory=set)
    list_objective_computer: list[ObjectiveComputer] = field(
        compare=False, default=None
    )
    alternative_scheduling_subproblems: list[AlternativeSchedulingSubProblem] = field(
        default_factory=list
    )
    calendar_preemptive_tasks: set[Task] = field(default_factory=set)
    exclusion_resource_capacity: dict[ExclusionResource, int] = field(
        default_factory=dict
    )
    exclusion_resource_consumptions: dict[
        Task, dict[int, dict[ExclusionResource, int]]
    ] = field(default_factory=dict)
    exclusion_resource_boolean: dict[
        Task,
        dict[int, dict[ExclusionResource, bool]],
    ] = field(default_factory=dict)
    # Specify custom constraint on presence of tasks
    linear_cstrs_presence_tasks: list[
        tuple[list[tuple[Task, int]], int | None, int | None]
    ] = field(default_factory=list)
    # Entity constraints: precedence, time lags, time windows on any SchedulingEntity
    entity_precedence_constraints: dict[
        SchedulingEntity, Iterable[SchedulingEntity]
    ] = field(default_factory=dict)
    entity_start_to_start_min_time_lags: list[
        tuple[SchedulingEntity, SchedulingEntity, int]
    ] = field(default_factory=list)
    entity_start_to_start_max_time_lags: list[
        tuple[SchedulingEntity, SchedulingEntity, int]
    ] = field(default_factory=list)
    entity_end_to_start_min_time_lags: list[
        tuple[SchedulingEntity, SchedulingEntity, int]
    ] = field(default_factory=list)
    entity_end_to_start_max_time_lags: list[
        tuple[SchedulingEntity, SchedulingEntity, int]
    ] = field(default_factory=list)
    entity_end_to_end_min_time_lags: list[
        tuple[SchedulingEntity, SchedulingEntity, int]
    ] = field(default_factory=list)
    entity_end_to_end_max_time_lags: list[
        tuple[SchedulingEntity, SchedulingEntity, int]
    ] = field(default_factory=list)
    entity_start_to_end_min_time_lags: list[
        tuple[SchedulingEntity, SchedulingEntity, int]
    ] = field(default_factory=list)
    entity_start_to_end_max_time_lags: list[
        tuple[SchedulingEntity, SchedulingEntity, int]
    ] = field(default_factory=list)
    entity_time_window_bounds: dict[
        tuple[SchedulingEntity, StartOrEnd], tuple[int | None, int | None]
    ] = field(default_factory=dict)
    no_overlap_sets_entities: list[set[SchedulingEntity]] = field(default_factory=list)
    # Batching: variable batch assignment with capacity, compatibility, setup constraints
    batch_entities: list = field(default_factory=list)  # list[VariableBatchEntity]
    task_to_batch_assignment: dict[Task, Hashable] = field(default_factory=dict)
    batching_data: BatchingData = field(default_factory=BatchingData)
    list_routing_entities: list[RoutingEntity] = field(default_factory=list)
    list_ordered_routing_entities: list[OrderedRoutingEntity] = field(
        default_factory=list
    )
    same_allocation_after_preemption: bool = False

    def __post_init__(self):
        self.update_problem()

    @property
    def default_objective_computer_list(self) -> list[ObjectiveComputer[Task]]:
        """Default objective: makespan."""
        return [MakespanObjectiveComputer()]

    def update_problem(self):
        """Method to call when some attributes of the problem are modified."""
        self._tasks_list = list(self.durations_per_mode)
        self._skills_list = list(self.skills)
        self._non_skill_cumulative_resources_list = list(
            self.non_skill_cumulative_resources
        )
        self._non_renewable_resources_list = list(self.non_renewable_resources)
        self._unary_resources_list = list(self.unary_resources)
        self.check_resources_lists()
        self.update_tasks_list()
        self.update_skills()
        self.update_resource_availabilities()
        self.update_task_bounds()
        self.update_time_lags()
        self.update_precedence_constraints()
        self.update_calendar_preemptive_tasks()
        self.update_allocation_compatibility()
        # some objective computers need everything completely set in problem
        # so we must update computers at the end
        self.update_objective_computer_list()

    def update_objective_computer_list(self):
        if self.list_objective_computer is None:
            self.list_objective_computer = self.default_objective_computer_list
        for l in self.list_objective_computer:
            l.set_problem(self)

    def update_allocation_compatibility(self):
        if len(self.unary_resources_task_mode_compatibility) == 0:
            for task in self.tasks_list:
                self.unary_resources_task_mode_compatibility[task] = {}
                for ur in self.unary_resources_list:
                    self.unary_resources_task_mode_compatibility[task][ur] = set(
                        self.get_task_modes(task)
                    )

    def update_resource_availabilities(self) -> None:
        self.get_resource_availabilities.cache_clear()
        super().update_resource_availabilities()

    def update_calendar_preemptive_tasks(self):
        self.get_all_tasks_calendar_preempted.cache_clear()
        self.has_any_calendar_preempted.cache_clear()

    def check_resources_lists(self) -> None:
        """Check duplicates in resources."""
        resources_list = (
            self.calendar_resources_list + self.non_renewable_resources_list
        )
        assert len(resources_list) == len(set(resources_list)), (
            "There are duplicates in resources list, "
            "potentially because calendar and non-renewable resources intersect."
        )

    @optional_override_implem
    def get_nb_max_preemptions(self, task: Task) -> int:
        try:
            return self.nb_max_preemptions[task]
        except KeyError:
            return super().get_nb_max_preemptions(task)

    @optional_override_implem
    def get_min_duration_per_subtask(self, task: Task) -> int:
        try:
            return self.min_duration_per_subtask[task]
        except KeyError:
            return super().get_min_duration_per_subtask(task)

    @optional_override_implem
    def get_min_timelag_between_subtasks(self, task: Task) -> int:
        try:
            return self.min_timelag_between_subtasks[task]
        except KeyError:
            return super().get_min_timelag_between_subtasks(task)

    @optional_override_implem
    def linear_constraints_presence_tasks(
        self,
    ) -> list[tuple[list[tuple[Task, int]], int | None, int | None]]:
        return self.linear_cstrs_presence_tasks

    @optional_override_implem
    def is_compatible_task_mode_unary_resource(
        self, task: Task, mode: int, unary_resource: UnaryResource
    ):
        if task in self.unary_resources_task_mode_compatibility:
            if unary_resource in self.unary_resources_task_mode_compatibility[task]:
                return (
                    mode
                    in self.unary_resources_task_mode_compatibility[task][
                        unary_resource
                    ]
                )
        return False

    @optional_override_implem
    def get_resource_consumption_when_unary_resource_allocated(
        self,
        task: Task,
        mode: int,
        resource: CumulativeResource,
        unary_resource: UnaryResource,
    ):
        if task in self.unary_resource_consumptions_dependent:
            if mode in self.unary_resource_consumptions_dependent[task]:
                if resource in self.unary_resource_consumptions_dependent[task][mode]:
                    if (
                        unary_resource
                        in self.unary_resource_consumptions_dependent[task][mode][
                            resource
                        ]
                    ):
                        return self.unary_resource_consumptions_dependent[task][mode][
                            resource
                        ][unary_resource]
        return 0

    @optional_override_implem
    def get_nr_resource_consumption_when_unary_resource_allocated(
        self,
        task: Task,
        mode: int,
        resource: NonRenewableResource,
        unary_resource: UnaryResource,
    ):
        # Same data placeholder for both resource.
        return self.get_resource_consumption_when_unary_resource_allocated(
            task=task, mode=mode, resource=resource, unary_resource=unary_resource
        )

    @optional_override_implem
    def is_task_mode_excluding_others(
        self, task: Task, mode: int, resource: ExclusionResource
    ) -> bool:
        if task in self.exclusion_resource_boolean:
            if mode in self.exclusion_resource_boolean[task]:
                if resource in self.exclusion_resource_boolean[task][mode]:
                    return self.exclusion_resource_boolean[task][mode][resource]
        return False

    @optional_override_implem
    def get_task_consumption_exclusion_resource(
        self, resource: ExclusionResource, task: Task, mode: int
    ):
        if task in self.exclusion_resource_consumptions:
            if mode in self.exclusion_resource_consumptions[task]:
                if resource in self.exclusion_resource_consumptions[task][mode]:
                    return self.exclusion_resource_consumptions[task][mode][resource]
        return 0

    @property
    @optional_override_implem
    def exclusion_resources_list(self) -> list[ExclusionResource]:
        return list(self.exclusion_resource_capacity.keys())

    @optional_override_implem
    def get_capacity_exclusion_resource(self, resource: ExclusionResource):
        return self.exclusion_resource_capacity[resource]

    def is_task_calendar_preempted(self, task: Task) -> bool:
        return task in self.calendar_preemptive_tasks

    def get_alternative_scheduling_subproblem(
        self,
    ) -> list[AlternativeSchedulingSubProblem]:
        return self.alternative_scheduling_subproblems

    @optional_override_implem
    def get_routing_entities(self) -> list[RoutingEntity]:
        return self.list_routing_entities

    @optional_override_implem
    def get_ordered_routing_entities(self) -> list[OrderedRoutingEntity]:
        return self.list_ordered_routing_entities

    def is_cumulative_resource_task_mode_consumption_dependent(
        self, resource: CumulativeResource, task: Task, mode: int
    ) -> bool:
        try:
            return resource in self.resource_consumptions_dependent[task][mode]
        except KeyError:
            return False

    def get_cumulative_resource_consumption_mapping(
        self, resource: CumulativeResource, task: Task, mode: int
    ) -> dict[frozenset[tuple[Task, int]], int]:
        if self.is_cumulative_resource_task_mode_consumption_dependent(
            resource, task, mode
        ):
            return self.resource_consumptions_dependent[task][mode][resource]
        return super().get_cumulative_resource_consumption_mapping(resource, task, mode)

    def is_non_renewable_resource_task_mode_consumption_dependent(
        self, resource: NonRenewableResource, task: Task, mode: int
    ) -> bool:
        try:
            return resource in self.resource_consumptions_dependent[task][mode]
        except KeyError:
            return False

    def get_non_renewable_resource_consumption_mapping(
        self, resource: CumulativeResource, task: Task, mode: int
    ) -> dict[frozenset[tuple[Task, int]], int]:
        if self.is_non_renewable_resource_task_mode_consumption_dependent(
            resource, task, mode
        ):
            return self.resource_consumptions_dependent[task][mode][resource]
        return super().get_non_renewable_resource_consumption_mapping(
            resource, task, mode
        )

    @property
    def skills_list(self) -> list[Skill]:
        return self._skills_list

    @property
    def non_skill_cumulative_resources_list(self) -> list[NonSkillCumulativeResource]:
        return self._non_skill_cumulative_resources_list

    def get_unary_resource_skill_value(
        self, unary_resource: UnaryResource, skill: Skill
    ) -> int:
        try:
            return self.unary_resources_skills[unary_resource][skill]
        except KeyError:
            return 0

    def is_compatible_task_unary_resource(
        self, task: Task, unary_resource: UnaryResource
    ) -> bool:
        compatible_unary_resources = self.unary_resources_task_compatibility.get(
            task, None
        )
        if compatible_unary_resources is None:
            return super().is_compatible_task_unary_resource(task, unary_resource)
        else:
            return unary_resource in compatible_unary_resources

    def get_cumulative_resource_consumption(
        self, resource: CumulativeResource, task: Task, mode: int
    ) -> int:
        try:
            return self.resource_consumptions[task][mode][resource]
        except KeyError:
            # logging.warning(
            #    f"Cumulative resource consumption requested on {resource}, {task}, {mode}, non existing"
            # )
            return 0

    def get_no_overlap(self) -> set[frozenset[Task]]:
        return self.no_overlap_sets

    def get_forbidden_intervals(self, task: Task) -> list[tuple[int, int]]:
        return self.forbidden_intervals.get(task, [])

    def get_flexible_gap_blocking_constraints(
        self,
    ) -> list[FlexibleGapBlockingConstraint]:
        """Return flexible gap blocking constraints."""
        return self.flexible_gap_blocking_constraints

    def get_span_blocking_constraints(self) -> list[SpanBlockingConstraint]:
        """Return span blocking constraints."""
        return self.span_blocking_constraints

    def get_mode_constraints(
        self,
    ) -> list[tuple[ModeConstraintType, list[tuple[Task, int]]]]:
        return self.mode_constraints

    def get_mode_subset_constraints(
        self,
    ) -> list[tuple[ModeConstraintType, list[tuple[Task, set[int]]]]]:
        return self.mode_subset_constraints

    def get_same_unary_allocation(self) -> list[set[Task]]:
        return self.same_unary_allocation

    def get_incompatible_unary_allocation(self) -> list[set[Task]]:
        return self.incompatible_unary_allocation

    # Entity constraints implementation
    @optional_override_implem
    def get_entity_precedence_constraints(
        self,
    ) -> dict[SchedulingEntity, Iterable[SchedulingEntity]]:
        return self.entity_precedence_constraints

    @optional_override_implem
    def get_entity_start_to_start_min_time_lags(
        self,
    ) -> list[tuple[SchedulingEntity, SchedulingEntity, int]]:
        return self.entity_start_to_start_min_time_lags

    @optional_override_implem
    def get_entity_start_to_start_max_time_lags(
        self,
    ) -> list[tuple[SchedulingEntity, SchedulingEntity, int]]:
        return self.entity_start_to_start_max_time_lags

    @optional_override_implem
    def get_entity_end_to_start_min_time_lags(
        self,
    ) -> list[tuple[SchedulingEntity, SchedulingEntity, int]]:
        return self.entity_end_to_start_min_time_lags

    @optional_override_implem
    def get_entity_end_to_start_max_time_lags(
        self,
    ) -> list[tuple[SchedulingEntity, SchedulingEntity, int]]:
        return self.entity_end_to_start_max_time_lags

    @optional_override_implem
    def get_entity_end_to_end_min_time_lags(
        self,
    ) -> list[tuple[SchedulingEntity, SchedulingEntity, int]]:
        return self.entity_end_to_end_min_time_lags

    @optional_override_implem
    def get_entity_end_to_end_max_time_lags(
        self,
    ) -> list[tuple[SchedulingEntity, SchedulingEntity, int]]:
        return self.entity_end_to_end_max_time_lags

    @optional_override_implem
    def get_entity_start_to_end_min_time_lags(
        self,
    ) -> list[tuple[SchedulingEntity, SchedulingEntity, int]]:
        return self.entity_start_to_end_min_time_lags

    @optional_override_implem
    def get_entity_start_to_end_max_time_lags(
        self,
    ) -> list[tuple[SchedulingEntity, SchedulingEntity, int]]:
        return self.entity_start_to_end_max_time_lags

    @optional_override_implem
    def get_entity_time_window_lower_bound(
        self, entity: SchedulingEntity, start_or_end: StartOrEnd
    ) -> int | None:
        bounds = self.entity_time_window_bounds.get((entity, start_or_end), None)
        if bounds is None:
            return None
        return bounds[0]  # lower bound

    @optional_override_implem
    def get_entity_time_window_upper_bound(
        self, entity: SchedulingEntity, start_or_end: StartOrEnd
    ) -> int | None:
        bounds = self.entity_time_window_bounds.get((entity, start_or_end), None)
        if bounds is None:
            return None
        return bounds[1]  # upper bound

    @optional_override_implem
    def get_no_overlap_set_entities(self) -> list[set[SchedulingEntity[Task]]]:
        return self.no_overlap_sets_entities

    # Batching implementation
    @optional_override_implem
    def get_batch_entities(self):
        return self.batch_entities

    @optional_override_implem
    def get_fixed_batches(self) -> list[Batch]:
        return self.batching_data.fixed_batches

    @optional_override_implem
    def get_batch_size_bounds(
        self, batch_id: Hashable
    ) -> tuple[int | None, int | None]:
        return self.batching_data.batch_size_bounds.get(batch_id, (None, None))

    @optional_override_implem
    def get_task_size(self, task: Task) -> int | float | tuple[int | float, ...]:
        return self.batching_data.task_sizes.get(
            task, self.batching_data.default_task_size
        )

    @optional_override_implem
    def get_batch_capacity(
        self, batch_id: Hashable
    ) -> int | float | tuple[int | float, ...]:
        return self.batching_data.batch_capacities.get(
            batch_id, self.batching_data.default_batch_capacity
        )

    @optional_override_implem
    def is_batch_optional(self, batch_id: Hashable) -> bool:
        return self.batching_data.batch_optional.get(
            batch_id, self.batching_data.default_batch_optional
        )

    @optional_override_implem
    def get_task_attribute(self, task: Task) -> Hashable | None:
        return self.batching_data.task_attributes.get(task, None)

    @optional_override_implem
    def can_batch_together(self, task1: Task, task2: Task) -> bool:
        # Check if explicitly marked as incompatible
        pair = frozenset([task1, task2])
        if pair in self.batching_data.incompatible_task_pairs:
            return False
        # Default: tasks can batch together
        return True

    @optional_override_implem
    def get_batch_duration_bounds(
        self, batch_id: Hashable, tasks: frozenset[Task]
    ) -> tuple[int | None, int | None]:
        if batch_id in self.batching_data.batch_duration_bounds:
            return self.batching_data.batch_duration_bounds[batch_id].get(
                tasks, (None, None)
            )
        return None, None

    @optional_override_implem
    def must_be_batched(self, task: Task) -> bool:
        return task in self.batching_data.task_batching_mandatory

    @optional_override_implem
    def can_be_batched(self, task: Task) -> bool:
        return task not in self.batching_data.task_batching_forbidden

    @optional_override_implem
    def get_batch_presence_chains(self) -> list[list[Hashable]]:
        return self.batching_data.batch_presence_chains

    @wrapt.lru_cache(maxsize=None)
    def get_resource_availabilities(
        self, resource: Resource
    ) -> list[tuple[int, int, int]]:
        if resource in self.skills:
            return self.compute_skill_availabilities(resource)
        elif resource in self.unary_resources:
            try:
                return [
                    (start, end, 1)
                    for start, end in self.unary_resources_availabilities[resource]
                ]
            except KeyError:
                return [(0, self.horizon, 1)]
        elif resource in self.non_skill_cumulative_resources:
            intervals_or_max_capacity = self.non_skill_cumulative_resources[resource]
            if isinstance(intervals_or_max_capacity, int):
                return [(0, self.horizon, intervals_or_max_capacity)]
            else:
                return intervals_or_max_capacity
        else:
            raise ValueError(
                f"{resource} is neither an actual cumulative resource, nor a skill, nor a unary resource."
            )

    def get_task_mode_duration(self, task: Task, mode: int) -> int:
        return self.durations_per_mode[task][mode]

    @property
    def non_renewable_resources_list(self) -> list[NonRenewableResource]:
        return self._non_renewable_resources_list

    def get_non_renewable_resource_capacity(
        self, resource: NonRenewableResource
    ) -> int:
        return self.non_renewable_resources[resource]

    def get_non_renewable_resource_consumption(
        self, resource: NonRenewableResource, task: Task, mode: int
    ) -> int:
        try:
            return self.resource_consumptions[task][mode][resource]
        except KeyError:
            return 0

    def get_start_to_start_min_time_lags(self) -> list[tuple[Task, Task, int]]:
        return self.start_to_start_min_time_lags

    def get_end_to_start_min_time_lags(self) -> list[tuple[Task, Task, int]]:
        return self.end_to_start_min_time_lags

    def get_end_to_end_min_time_lags(self) -> list[tuple[Task, Task, int]]:
        return self.end_to_end_min_time_lags

    def get_start_to_end_min_time_lags(self) -> list[tuple[Task, Task, int]]:
        return self.start_to_end_min_time_lags

    @optional_override_implem
    def get_start_to_start_max_time_lags(self) -> list[tuple[Task, Task, int]]:
        """Get start-to-start max time lags (encoded as negative min lags)."""
        return []

    @optional_override_implem
    def get_start_to_end_max_time_lags(self) -> list[tuple[Task, Task, int]]:
        """Get start-to-end max time lags (encoded as negative min lags)."""
        return []

    @optional_override_implem
    def get_end_to_start_max_time_lags(self) -> list[tuple[Task, Task, int]]:
        """Get end-to-start max time lags (encoded as negative min lags)."""
        return []

    @optional_override_implem
    def get_end_to_end_max_time_lags(self) -> list[tuple[Task, Task, int]]:
        """Get end-to-end max time lags (encoded as negative min lags)."""
        return []

    def get_task_start_or_end_lower_bound(
        self, task: Task, start_or_end: StartOrEnd
    ) -> int:
        try:
            start_lb, end_lb, start_ub, end_ub = self.time_windows[task]
            if start_or_end == StartOrEnd.START:
                lb = start_lb
            else:
                lb = end_lb
            if lb is not None:
                return lb
        except KeyError:
            pass
        return super().get_task_start_or_end_lower_bound(task, start_or_end)

    def get_task_start_or_end_upper_bound(
        self, task: Task, start_or_end: StartOrEnd
    ) -> int:
        try:
            start_lb, end_lb, start_ub, end_ub = self.time_windows[task]
            if start_or_end == StartOrEnd.START:
                ub = start_ub
            else:
                ub = end_ub
            if ub is not None:
                return ub
        except KeyError:
            pass
        return super().get_task_start_or_end_upper_bound(task, start_or_end)

    def get_precedence_constraints(self) -> dict[Task, Iterable[Task]]:
        return self.successors

    def get_makespan_upper_bound(self) -> int:
        return self.horizon

    def get_task_modes(self, task: Task) -> set[int]:
        return set(self.durations_per_mode[task])

    @property
    def unary_resources_list(self) -> list[UnaryResource]:
        return self._unary_resources_list

    @property
    def tasks_list(self) -> list[Task]:
        return self._tasks_list

    def is_optional(self, task: Task) -> bool:
        return task in self.optional_tasks

    def get_solution_type(self) -> type[Solution]:
        return GenericSchedulingImplSolution

    def get_attribute_register(self) -> EncodingRegister:
        raise NotImplementedError()

    def set_fixed_attributes(self, attribute_name: str, solution: Solution) -> None:
        raise NotImplementedError()

    def get_list_objective_computer(self) -> list[ObjectiveComputer]:
        return self.list_objective_computer

    def get_dummy_solution(self) -> Solution:
        raise NotImplementedError()

    def create_subproblem_from_partial_solution(
        self, partial_solution: RawSolution[Task, UnaryResource, Skill]
    ) -> GenericSchedulingImplProblem:
        """Create a subproblem according to a partial solution.

        - Tasks already scheduled are removed from subproblem.
        - Add time windows constraints to model timelags/precedence constraints with removed tasks.
        - Update resource calendars with scheduled allocations
        - Update non-renewable resources max capacities
        - Transform no_overlap constraints into forbidden intervals constraints

        """
        scheduled_tasks = {
            task: task_variable
            for task, task_variable in partial_solution.task_variables.items()
            if task_variable.is_present
        }

        # restrict tasks list
        new_tasks_list = [
            task for task in self.tasks_list if task not in scheduled_tasks
        ]
        new_successors = {
            task: {
                next_task
                for next_task in next_tasks
                if next_task not in scheduled_tasks
            }
            for task, next_tasks in self.successors.items()
            if task not in scheduled_tasks
        }
        new_start_to_start_min_time_lags = _restrict_timelags(
            self.start_to_start_min_time_lags, tasks_to_remove=scheduled_tasks
        )
        new_end_to_start_min_time_lags = _restrict_timelags(
            self.end_to_start_min_time_lags, tasks_to_remove=scheduled_tasks
        )
        new_start_to_end_min_time_lags = _restrict_timelags(
            self.start_to_end_min_time_lags, tasks_to_remove=scheduled_tasks
        )
        new_end_to_end_min_time_lags = _restrict_timelags(
            self.end_to_end_min_time_lags, tasks_to_remove=scheduled_tasks
        )

        # translate time lags/precedence constraints involving missing tasks into time windows constraints
        new_time_windows_nested: dict[tuple[Task, StartOrEnd, MinOrMax], set[int]] = {
            (task, start_or_end, min_or_max): {
                # at least the original bound
                self.get_task_bound(
                    task=task,
                    start_or_end=start_or_end,
                    min_or_max=min_or_max,
                )
            }
            for task in new_tasks_list
            for start_or_end in StartOrEnd
            for min_or_max in MinOrMax
        }
        for task1_start_or_end in StartOrEnd:
            for task2_start_or_end in StartOrEnd:
                for min_or_max in MinOrMax:
                    for task1, task2, offset in self.get_consolidated_time_lags(
                        task1_start_or_end=task1_start_or_end,
                        task2_start_or_end=task2_start_or_end,
                        min_or_max=min_or_max,
                    ):
                        if task1 in scheduled_tasks and task2 not in scheduled_tasks:
                            scheduled_task = task1
                            task = task2
                            scheduled_task_start_or_end = task1_start_or_end
                            task_start_or_end = task2_start_or_end
                            scheduled_offset = offset
                            task_min_or_max = min_or_max
                        elif task1 not in scheduled_tasks and task2 in scheduled_tasks:
                            scheduled_task = task2
                            task = task1
                            scheduled_task_start_or_end = task2_start_or_end
                            task_start_or_end = task1_start_or_end
                            scheduled_offset = -offset
                            task_min_or_max = ~min_or_max

                        else:
                            continue

                        bound_from_schedule = (
                            scheduled_tasks[scheduled_task].get_start_or_end(
                                scheduled_task_start_or_end
                            )
                            + scheduled_offset
                        )
                        new_time_windows_nested[
                            (task, task_start_or_end, task_min_or_max)
                        ].add(bound_from_schedule)
        new_time_windows: dict[Task, TimeWindows] = {
            task: (
                max(new_time_windows_nested[(task, StartOrEnd.START, MinOrMax.MIN)]),
                max(new_time_windows_nested[(task, StartOrEnd.END, MinOrMax.MIN)]),
                min(new_time_windows_nested[(task, StartOrEnd.START, MinOrMax.MAX)]),
                min(new_time_windows_nested[(task, StartOrEnd.END, MinOrMax.MAX)]),
            )
            for task in new_tasks_list
        }

        # Update non-renewable resources max capacities
        new_non_renewable_resources = {
            resource: old_max_capacity
            - sum(
                self.get_non_renewable_resource_consumption(
                    resource=resource, task=task, mode=task_variable.mode
                )
                for task, task_variable in scheduled_tasks.items()
            )
            for resource, old_max_capacity in self.non_renewable_resources.items()
        }

        # Update resources availabilities
        calendar_resources = (
            self.unary_resources_list + self.non_skill_cumulative_resources_list
        )
        resources_calendars = {
            resource: np.array(
                convert_availability_intervals_to_calendar(
                    intervals=self.get_resource_availabilities(resource=resource),
                    horizon=self.horizon,
                ),
                dtype=int,
            )
            for resource in calendar_resources
        }
        for task, task_variable in scheduled_tasks.items():
            for subtask_variable in task_variable.subtasks:
                start = subtask_variable.start
                end = subtask_variable.end
                for resource in self.unary_resources_list:
                    if resource in subtask_variable.allocated:
                        resources_calendars[resource][start:end] -= 1
                for resource in self.non_skill_cumulative_resources_list:
                    conso = self.get_cumulative_resource_consumption(
                        resource=resource, task=task, mode=task_variable.mode
                    )
                    resources_calendars[resource][start:end] -= conso
        new_non_skill_cumulative_resources: dict[
            NonSkillCumulativeResource, int | AvailabilityIntervals
        ] = {
            resource: convert_calendar_to_availability_intervals(
                calendar=resources_calendars[resource],
                horizon=self.horizon,
            )
            for resource in self.non_skill_cumulative_resources_list
        }
        new_unary_resources_availabilities = {
            resource: [
                (start, end)
                for start, end, value in convert_calendar_to_availability_intervals(
                    calendar=resources_calendars[resource],
                    horizon=self.horizon,
                )
                if value > 0
            ]
            for resource in self.unary_resources_list
        }

        # Transform no_overlap constraints into forbidden intervals constraints
        new_no_overlap_sets: set[frozenset[Task]] = set()
        new_forbidden_intervals: dict[Task, list[tuple[int, int]]] = {
            task: list(self.get_forbidden_intervals(task=task))
            for task in self.tasks_list
        }
        for not_overlapping_tasks in self.get_no_overlap():
            if not_overlapping_tasks.isdisjoint(scheduled_tasks):
                # no removed tasks in it => ok
                new_no_overlap_sets.add(not_overlapping_tasks)
            else:
                # remove scheduled tasks and replace them by forbidden intervals
                new_not_overlapping_tasks = not_overlapping_tasks.difference(
                    scheduled_tasks
                )
                scheduled_tasks_in_not_overlapping_tasks = (
                    not_overlapping_tasks.difference(new_not_overlapping_tasks)
                )
                if len(new_not_overlapping_tasks) > 0:
                    new_no_overlap_sets.add(new_not_overlapping_tasks)
                for task in new_not_overlapping_tasks:
                    new_forbidden_intervals[task].extend(
                        [
                            (
                                scheduled_subtask.start,
                                scheduled_subtask.end,
                            )
                            for scheduled_task in scheduled_tasks_in_not_overlapping_tasks
                            for scheduled_subtask in scheduled_tasks[
                                scheduled_task
                            ].subtasks
                        ]
                    )

        return GenericSchedulingImplProblem(
            horizon=self.horizon,
            durations_per_mode=_restrict_task_dict(
                self.durations_per_mode, new_tasks_list
            ),
            optional_tasks=_restrict_task_set(self.optional_tasks, new_tasks_list),
            nb_max_preemptions=_restrict_task_dict(
                self.nb_max_preemptions, new_tasks_list
            ),
            min_duration_per_subtask=_restrict_task_dict(
                self.min_duration_per_subtask, new_tasks_list
            ),
            resource_consumptions=_restrict_task_dict(
                self.resource_consumptions, new_tasks_list
            ),
            resource_consumptions_dependent=_restrict_task_dict(
                self.resource_consumptions_dependent, new_tasks_list
            ),
            successors=new_successors,
            unary_resources=self.unary_resources,
            unary_resources_skills=self.unary_resources_skills,
            unary_resources_availabilities=new_unary_resources_availabilities,
            unary_resources_task_compatibility=_restrict_task_dict(
                self.unary_resources_task_compatibility, new_tasks_list
            ),
            skills=self.skills,
            non_skill_cumulative_resources=new_non_skill_cumulative_resources,
            non_renewable_resources=new_non_renewable_resources,
            time_windows=new_time_windows,
            start_to_start_min_time_lags=new_start_to_start_min_time_lags,
            start_to_end_min_time_lags=new_start_to_end_min_time_lags,
            end_to_start_min_time_lags=new_end_to_start_min_time_lags,
            end_to_end_min_time_lags=new_end_to_end_min_time_lags,
            no_overlap_sets=new_no_overlap_sets,
            forbidden_intervals=new_forbidden_intervals,
            list_objective_computer=self.list_objective_computer,
        )


def _restrict_task_dict(
    task_dict: dict[Task, Any], new_tasks_list: Container[Task]
) -> dict[Task, Any]:
    return {task: val for task, val in task_dict.items() if task in new_tasks_list}


def _restrict_task_set(
    task_set: set[Task], new_tasks_list: Container[Task]
) -> set[Task]:
    return {task for task in task_set if task in new_tasks_list}


def _restrict_timelags(
    timelags: list[tuple[Task, Task, int]], tasks_to_remove: Container[Task]
) -> list[tuple[Task, Task, int]]:
    return [
        (task1, task2, offset)
        for task1, task2, offset in timelags
        if (task1 not in tasks_to_remove) and (task2 not in tasks_to_remove)
    ]


class GenericSchedulingImplSolution(
    GenericSchedulingSolution[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ]
):
    """Generic implementation of a solution to a scheduling problem.

    It implements the abstract class `GenericSchedulingSolution`.

    """

    problem: GenericSchedulingImplProblem

    def __init__(
        self,
        problem: GenericSchedulingImplProblem,
        raw_sol: RawSolution[Task, UnaryResource, Skill],
    ):
        super().__init__(problem)
        self.raw_sol = raw_sol

    def is_skill_used(
        self,
        task: Task,
        unary_resource: UnaryResource,
        skill: Skill,
        i_subtask: int = 0,
    ) -> bool:
        try:
            return (
                skill
                in self.raw_sol.task_variables[task]
                .subtasks[i_subtask]
                .allocated[unary_resource]
            )
        except (IndexError, KeyError):
            return False

    def get_subtasks_intervals(self, task: Task) -> list[tuple[int, int]]:
        if task not in self.raw_sol.task_variables:
            return []
        return [
            (subtask.start, subtask.end)
            for subtask in self.raw_sol.task_variables[task].subtasks
        ]

    def is_allocated_to_subtask(
        self, task: Task, unary_resource: UnaryResource, i_subtask: int = 0
    ) -> bool:
        try:
            return (
                unary_resource
                in self.raw_sol.task_variables[task].subtasks[i_subtask].allocated
            )
        except (IndexError, KeyError):
            return False

    def get_end_time(self, task: Task) -> int | AbsentValue:
        if task not in self.raw_sol.task_variables:
            return AbsentValue.ABSENT
        return self.raw_sol.task_variables[task].end

    def get_start_time(self, task: Task) -> int | AbsentValue:
        if task not in self.raw_sol.task_variables:
            return AbsentValue.ABSENT
        return self.raw_sol.task_variables[task].start

    def get_mode(self, task: Task) -> int | AbsentValue:
        if task not in self.raw_sol.task_variables:
            return AbsentValue.ABSENT
        return self.raw_sol.task_variables[task].mode

    def is_present(self, task: Task) -> bool:
        if task not in self.raw_sol.task_variables:
            return False
        return self.raw_sol.task_variables[task].is_present

    def get_subtask_allocation(self, task: Task, i_subtask: int) -> set[UnaryResource]:
        try:
            return set(self.raw_sol.task_variables[task].subtasks[i_subtask].allocated)
        except (IndexError, KeyError):
            return set()

    def get_task_allocation(self, task: Task) -> set[UnaryResource]:
        if task not in self.raw_sol.task_variables:
            return set()
        return set(self.raw_sol.task_variables[task].allocated)

    # Batching solution implementation
    @optional_override_implem
    def get_task_batch_assignment(self, task: Task) -> Hashable | None:
        """Get which batch a task is assigned to."""
        task_var = self.raw_sol.task_variables.get(task)
        if task_var is None:
            return None
        return task_var.batch_assignment

    @optional_override_implem
    def get_choice_of_resource_blocking(
        self,
        blocking_constraint: SpanBlockingConstraint | FlexibleGapBlockingConstraint,
    ) -> int | None:
        if not blocking_constraint.has_a_choice():
            return None
        tag = blocking_constraint.metadata.name_choice
        return self.raw_sol.metadata[tag]

    def copy(self) -> Solution:
        return GenericSchedulingImplSolution(
            problem=self.problem, raw_sol=deepcopy(self.raw_sol)
        )

    def lazy_copy(self) -> Solution:
        return GenericSchedulingImplSolution(problem=self.problem, raw_sol=self.raw_sol)
