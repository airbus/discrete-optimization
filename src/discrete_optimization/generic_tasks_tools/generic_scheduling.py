#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from __future__ import annotations

import math
from abc import abstractmethod
from collections import defaultdict
from typing import Generic, Optional

import wrapt

from discrete_optimization.generic_tasks_tools.allocation import (
    MultimodeAllocationProblem,
    MultimodeAllocationSolution,
    UnaryResource,
)
from discrete_optimization.generic_tasks_tools.alternative_subproblems import (
    AlternativeSchedulingProblem,
    AlternativeSchedulingSolution,
)
from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.batching import (
    BatchingProblem,
    BatchingSolution,
)
from discrete_optimization.generic_tasks_tools.calendar_preemptive import (
    CalendarPreemptiveProblem,
    CalendarPreemptiveSolution,
)
from discrete_optimization.generic_tasks_tools.enums import MinOrMax, StartOrEnd
from discrete_optimization.generic_tasks_tools.exclusions import (
    ExclusionProblem,
    ExclusionResource,
    ExclusionSolution,
)
from discrete_optimization.generic_tasks_tools.no_overlap import (
    NoOverlapProblem,
    NoOverlapSolution,
)
from discrete_optimization.generic_tasks_tools.non_renewable_resource import (
    NonRenewableResource,
    NonRenewableResourceProblem,
    NonRenewableResourceSolution,
)
from discrete_optimization.generic_tasks_tools.objectives.objective_computer import (
    ObjectiveComputer,
)
from discrete_optimization.generic_tasks_tools.precedence_scheduling_with_timewindow import (
    PrecedenceSchedulingTimeWindowProblem,
    PrecedenceSchedulingTimeWindowSolution,
)
from discrete_optimization.generic_tasks_tools.precedence_scheduling_with_timewindow_impl import (
    PrecedenceSchedulingTimeWindowImplProblem,
)
from discrete_optimization.generic_tasks_tools.resource_blocking import (
    ResourceBlockingProblem,
    ResourceBlockingSolution,
)
from discrete_optimization.generic_tasks_tools.resource_usage_by_unary import (
    CumulativeResourceUsageByUnaryResourceProblem,
    CumulativeResourceUsageByUnaryResourceSolution,
)
from discrete_optimization.generic_tasks_tools.routing import (
    RoutingProblem,
    RoutingSolution,
)
from discrete_optimization.generic_tasks_tools.skill import (
    NonSkillCumulativeResource,
    Skill,
    SkillProblem,
    SkillSolution,
)
from discrete_optimization.generic_tasks_tools.solvers.cpm import Cpm
from discrete_optimization.generic_tasks_tools.timelag import (
    TimelagProblem,
    TimelagSolution,
    consolidate_min_time_lags,
)
from discrete_optimization.generic_tools.do_problem import (
    ModeOptim,
    ObjectiveDoc,
    ObjectiveHandling,
    ObjectiveRegister,
    TypeObjective,
)

CumulativeResource = Skill | NonSkillCumulativeResource
Resource = CumulativeResource | UnaryResource
AnyResource = NonRenewableResource | Resource


class GenericSchedulingProblem(
    RoutingProblem[Task],
    BatchingProblem[Task],
    ResourceBlockingProblem[Task, CumulativeResource, UnaryResource],
    ExclusionProblem[Task, ExclusionResource],
    MultimodeAllocationProblem[Task, UnaryResource],
    SkillProblem[Task, UnaryResource, Skill, NonSkillCumulativeResource, UnaryResource],
    CalendarPreemptiveProblem[Task, CumulativeResource, UnaryResource],
    CumulativeResourceUsageByUnaryResourceProblem[
        Task, CumulativeResource, UnaryResource, UnaryResource
    ],
    NonRenewableResourceProblem[Task, NonRenewableResource, UnaryResource],
    PrecedenceSchedulingTimeWindowProblem[Task],
    TimelagProblem[Task],
    NoOverlapProblem[Task],
    AlternativeSchedulingProblem[Task],
    Generic[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ],
):
    """Scheduling problem with all optional features

    This class derives from other mixins to provide utilities that require that mix:
    - scheduling: tasks need to be scheduled
    - calendar: the renewable resources have their own calendar that will be used for constraining allocations and schedule
    - multimode: the tasks have several mode on which the duration depends
    - cumulative: the tasks consume cumulative resources according to the chosen mode
    - allocation: the tasks can have unary resources allocated to them
    - skill: some cumulative resource are skills that are brought to tasks by allocated unary resources
    - non-renewable: the tasks consume non-renewable resources according to the chosen mode
    - precedence: precedence constraints between tasks
    - resource blocking: resources blocked during non-execution periods (gaps, spans)
    - entity constraints: precedence, time lags, and time windows for any SchedulingEntity (tasks, groups, batches, etc.)
    - batching: tasks grouped into batches with capacity, compatibility, and setup constraints
    - cost: the choice of a mode or of an allocation has a given cost
    - preemptive: tasks can be preempted

    Even though this class is generic but encompasses also more specific cases:
    - singlemode: actually only one mode per task
    - no skills: if skills_list is empty
    - no allocation: unary_resources is empty
    - no cumulative ressources: if resources_list list only unary resources
    - no calendar: resource capacity can be given as a constant on [0, horizon)
    - no non-renewable ressources: if non_renewable_resources_list empty
    - no precedence constraints: precedence constraints empty
    - no resource blocking: no blocking constraints defined
    - no entity constraints: no entity precedence/time lags/time windows defined
    - no batching: no batch entities or variable batch assignment
    - no cost: cost = 0
    - no preemption: nb_max_preemption = 0

    We suppose that all renewable resources are
    - either cumulative ones
    - or unary resources

    This generic class is to be used to construct generic automatic solvers (e.g. ).

    """

    @property
    def calendar_resources_list(self) -> list[Resource]:
        return self.unary_resources_list + self.cumulative_resources_list

    def check_calendar_resources_list(self) -> None:
        """Check calendar resources list.

        Raises:
            AssertionError: if duplicates appear in the list

        Returns:

        """
        calendar_resources_list = (
            self.unary_resources_list + self.cumulative_resources_list
        )
        assert len(calendar_resources_list) == len(set(calendar_resources_list)), (
            "There are duplicates in calendar resources list, "
            "potentially because unary and cumulative resources intersect."
        )

    def update_resource_availabilities(self) -> None:
        super().update_resource_availabilities()
        self.check_calendar_resources_list()

    def is_unary_resource(self, resource: Resource) -> bool:
        """Check if given resource is a unary resource."""
        return resource in self.unary_resources_list

    def get_max_duration(self, task: Task) -> int:
        """Get max duration of a task.

        In case of preemption, as it takes into account potential breaks,
        it is equal to horizon - min_start

        """
        if self.is_preemptible(task):
            return (
                self.get_makespan_upper_bound()
                - self.get_task_start_or_end_lower_bound(
                    task=task, start_or_end=StartOrEnd.START
                )
            )
        else:
            return super().get_max_duration(task)

    @wrapt.lru_cache(maxsize=None)
    def get_task_start_or_end_tighter_lower_bound(
        self,
        task: Task,
        start_or_end: StartOrEnd,
        horizon: Optional[int] = None,
        use_cpm: bool = False,
    ) -> int:
        """Get a tighter lower bound on task start or end using possible durations.

        Args:
            horizon: new horizon to take into account when computing tighter bounds,
                default to problem horizon.
            use_cpm: whether to use CPM propagating bounds through precedence graph

        """
        if horizon is None:
            horizon = self.get_makespan_upper_bound()
        if use_cpm:
            tasks_bounds = self.compute_tighter_task_bounds(
                use_cpm=True, horizon=horizon
            )
            start_lower_bound, end_lower_bound, start_upper_bound, end_upper_bound = (
                tasks_bounds[task]
            )
            match start_or_end:
                case StartOrEnd.START:
                    return start_lower_bound
                case _:
                    return end_lower_bound
        else:
            # no propagation, only using problem bounds + possible durations + new horizon
            return super().get_task_start_or_end_tighter_lower_bound(
                task=task,
                start_or_end=start_or_end,
                horizon=horizon,
            )

    @wrapt.lru_cache(maxsize=None)
    def get_task_start_or_end_tighter_upper_bound(
        self,
        task: Task,
        start_or_end: StartOrEnd,
        horizon: Optional[int] = None,
        use_cpm: bool = False,
    ) -> int:
        """Get a tighter upper bound on task start or end using possible durations.

        Args:
            horizon: new horizon to take into account when computing tighter bounds,
                default to problem horizon.
            use_cpm: whether to use CPM propagating bounds through precedence graph

        """
        if horizon is None:
            horizon = self.get_makespan_upper_bound()
        if use_cpm:
            tasks_bounds = self.compute_tighter_task_bounds(
                use_cpm=True, horizon=horizon
            )
            start_lower_bound, end_lower_bound, start_upper_bound, end_upper_bound = (
                tasks_bounds[task]
            )
            match start_or_end:
                case StartOrEnd.START:
                    return start_upper_bound
                case _:
                    return end_upper_bound
        else:
            # no propagation, only using problem bounds + possible durations + new horizon
            return super().get_task_start_or_end_tighter_upper_bound(
                task=task,
                start_or_end=start_or_end,
                horizon=horizon,
            )

    def update_task_bounds(self) -> None:
        """Method to be called when problem time windows are updated.

        It clears necessary cache on computed tighter bounds.

        """
        self.get_task_start_or_end_tighter_upper_bound.cache_clear()
        self.get_task_start_or_end_tighter_lower_bound.cache_clear()
        self.compute_tighter_task_bounds.cache_clear()

    @wrapt.lru_cache(maxsize=None)
    def compute_tighter_task_bounds(
        self,
        horizon: Optional[int] = None,
        use_cpm: bool = False,
    ) -> dict[Task, tuple[int, int, int, int]]:
        """Compute tighter task bounds from problem time windows and min-max tak durations.

        Args:
            horizon: new horizon to take into account when computing tighter bounds,
                default to problem horizon.
            use_cpm: whether to use CPM propagating bounds through precedence graph


        Returns:
            {task: (start_lower_bound, end_lower_bound, start_upper_bound, end_upper_bound)}

        """
        if use_cpm and self.has_preemptible_tasks():
            raise NotImplementedError("CPM not yet adapted for preemptible tasks.")
        if horizon is None:
            horizon = self.get_makespan_upper_bound()
        if use_cpm:
            cpm = Cpm(problem=self, horizon=horizon)
            cpm.compute_task_bounds()
            return cpm.get_task_bounds()
        else:
            return super().compute_tighter_task_bounds(horizon=horizon)

    def get_min_duration_subtask(
        self, task: Task, i_subtask: int, absent_subtask_as_zero_duration: bool = False
    ) -> int:
        """Compute the minimum duration of given subtask.

        To be used by `compute_subtasks_bounds()` and solvers modeling subtask duration

        Args:
            task:
            i_subtask:
            absent_subtask_as_zero_duration: if a subtask is absent (because no preemption), it is modeled
                as a 0-duration subtask scheduled at the end of previous subtask.
                This modeling will bypass the min-duration-per-subtask and min-timelag-between-subtasks constraints.
                This can be useful when initializing variables for subtasks start/end in a cp solver

        """
        if i_subtask == 0:
            # first subtask: min between actual task min duration (if no preemption) and min duration per subtask
            return min(
                self.get_min_duration(task),
                self.get_min_duration_per_subtask(task),
            )
        else:
            # next subtasks: 0 if modeling absent subtask as 0-duration subtask
            return (
                0
                if absent_subtask_as_zero_duration
                else self.get_min_duration_per_subtask(task)
            )

    def get_max_duration_subtask(self, task: Task, i_subtask: int) -> int:
        """Compute the maximum duration of given subtask.

        To be used by `compute_subtasks_bounds()` and solvers modeling subtask duration

        Args:
            task:
            i_subtask:

        """
        return self.get_max_active_duration(task)

    def get_min_duration_subtask_mode(
        self,
        task: Task,
        i_subtask: int,
        mode: int,
        absent_subtask_as_zero_duration: bool = False,
    ) -> int:
        """Compute the minimum duration of given subtask in given mode.

        To be used solvers modeling subtask duration in a given mode.

        Args:
            task:
            i_subtask:
            mode:
            absent_subtask_as_zero_duration: if a subtask is absent (because no preemption), it is modeled
                as a 0-duration subtask scheduled at the end of previous subtask.
                This modeling will bypass the min-duration-per-subtask and min-timelag-between-subtasks constraints.
                This can be useful when initializing variables for subtasks start/end in a cp solver

        """
        if i_subtask == 0:
            # first subtask: min between actual task min duration (if no preemption) and min duration per subtask
            return min(
                self.get_task_mode_duration(task=task, mode=mode),
                self.get_min_duration_per_subtask(task),
            )
        else:
            # next subtasks: 0 if modeling absent subtask as 0-duration subtask
            return (
                0
                if absent_subtask_as_zero_duration
                else self.get_min_duration_per_subtask(task)
            )

    def get_max_duration_subtask_mode(
        self, task: Task, i_subtask: int, mode: int
    ) -> int:
        """Compute the maximum duration of given subtask in given mode.

        To be used solvers modeling subtask duration in a given mode.

        """
        return self.get_task_mode_duration(task=task, mode=mode)

    def compute_subtasks_bounds(
        self,
        horizon: Optional[int] = None,
        tasks_bounds: Optional[dict[Task, tuple[int, int, int, int]]] = None,
        use_cpm_for_task_bounds: bool = False,
        absent_subtask_as_zero_duration: bool = False,
        use_cpm_for_subtask_bounds: bool = True,
    ) -> dict[Task, list[tuple[int, int, int, int]]]:
        """Get bounds for each subtask of given task.

        Initial subtasks bounds are their corresponding task bounds, but tighter bounds can be computed by using
        - minimum/maximum duration of a subtask: using task min/max duration + min duration per subtask
        - precedence: each subtask must be done before the other (by CPM propagation)

        Note: the first subtask can last less than `self.get_min_duration_per_subtask(task)` in case of no preemption.

        Args:
            horizon: new horizon to take into account when computing tighter bounds,
                default to problem horizon.
            tasks_bounds: if provided, use these bounds for the tasks to initiate subtasks bounds instead of computing them
            use_cpm_for_task_bounds: whether to use a CPM to propagate bounds through precedence graph
                for tight task bounds. Ignored if `tasks_bounds` is provided.
            absent_subtask_as_zero_duration: if a subtask is absent (because no preemption), it is modeled
                as a 0-duration subtask scheduled at the end of previous subtask.
                This modeling will bypass the min-duration-per-subtask and min-timelag-between-subtasks constraints.
                This can be useful when initializing variables for subtasks start/end in a cp solver
            use_cpm_for_subtask_bounds: whether to use a CPM to propagate subtasks bounds
                (via crude precedence graph subtask i -> subtask i+1)


        """
        if tasks_bounds is None:
            tasks_bounds = self.compute_tighter_task_bounds(
                horizon=horizon, use_cpm=use_cpm_for_task_bounds
            )
        subtasks_bounds: dict[Task, list[tuple[int, int, int, int]]] = {}
        for task, task_bounds in tasks_bounds.items():
            nb_max_subtasks = self.get_nb_max_subtasks(task)
            if nb_max_subtasks == 1:
                # no preemption keep task bounds
                subtasks_bounds[task] = [task_bounds]
                continue
            # initial bounds for subtasks
            start_lb, end_lb, start_ub, end_ub = task_bounds
            subtasks_time_windows: dict[int, tuple[int, int, int, int]] = {
                # worse cases: subtasks of duration 0 => end_subtask = start_lb or start_subtask = end_ub)
                # actual min-duration will be taken into account in subproblem.compute_tighter_task_bounds()
                i_subtask: (
                    start_lb,
                    end_lb
                    if i_subtask == nb_max_subtasks - 1
                    else start_lb,  # only last subtask must satisfy end lower bound
                    start_ub
                    if i_subtask == 0
                    else end_ub,  # only first subtask must satisfy start upper bound
                    end_ub,
                )
                for i_subtask in range(nb_max_subtasks)
            }
            subproblem = PrecedenceSchedulingTimeWindowImplProblem(
                horizon=end_ub,
                min_max_duration={
                    i_subtask: (
                        self.get_min_duration_subtask(
                            task=task,
                            i_subtask=i_subtask,
                            absent_subtask_as_zero_duration=absent_subtask_as_zero_duration,
                        ),
                        self.get_max_duration_subtask(task=task, i_subtask=i_subtask),
                    )
                    for i_subtask in range(nb_max_subtasks)
                },
                successors={
                    i_subtask: {i_subtask + 1}
                    if i_subtask < nb_max_subtasks - 1
                    else set()
                    for i_subtask in range(nb_max_subtasks)
                },
                optional_tasks={i_subtask for i_subtask in range(1, nb_max_subtasks)},
                time_windows=subtasks_time_windows,
            )
            if use_cpm_for_subtask_bounds:
                cpm = Cpm(problem=subproblem)
                cpm.compute_task_bounds()
                task_subtasks_bounds: dict[int, tuple[int, int, int, int]] = (
                    cpm.get_task_bounds()
                )
            else:
                task_subtasks_bounds = subproblem.compute_tighter_task_bounds()
            subtasks_bounds[task] = [
                task_subtasks_bounds[i_subtask] for i_subtask in range(nb_max_subtasks)
            ]
        return subtasks_bounds

    def get_consolidated_time_lags(
        self,
        task1_start_or_end: StartOrEnd,
        task2_start_or_end: StartOrEnd,
        min_or_max: MinOrMax,
    ):
        """Get consolidated time lags.

        Same normalization as in `TimelagProblem` parent class.
        Also taking into account precedence constraints to enrich end to start min time lags.

        Args:
            task1_start_or_end:
            task2_start_or_end:
            min_or_max:

        Returns:

        """
        timelags = super().get_consolidated_time_lags(
            task1_start_or_end=task1_start_or_end,
            task2_start_or_end=task2_start_or_end,
            min_or_max=min_or_max,
        )
        if (task1_start_or_end, task2_start_or_end, min_or_max) == (
            StartOrEnd.END,
            StartOrEnd.START,
            MinOrMax.MIN,
        ):
            # end to start min time lags: we add precedence constraints and keep only max(resulting offsets)
            timelags = consolidate_min_time_lags(
                timelags
                + [
                    (task1, task2, 0)
                    for task1, next_tasks in self.get_precedence_constraints().items()
                    for task2 in next_tasks
                ]
            )
        return timelags

    def get_makespan_lower_bound(self) -> int:
        """Get a lower bound on global makespan.

        Computed tighter lower bounds on last tasks can be used to get a better makespan lower bound.

        """
        return max(
            self.get_task_start_or_end_tighter_lower_bound(
                task=task, start_or_end=StartOrEnd.END
            )
            for task in self.get_last_tasks()
        )

    def get_makespan_tighter_lower_bound(
        self, use_cpm: bool = False, horizon: Optional[int] = None
    ) -> int:
        """Get a tighter lower bound on global makespan.

        Args:
            use_cpm: whether to use CPM bound propagation through precedence graph to improve tightness
            horizon: new horizon to take into account when computing tighter bounds,
                default to problem horizon.
                NB: The choice of horizon should not affect the result for the lower bound, but it could avoid
                CPM complete recomputation thanks to caching if it was already launched with same horizon.

        """
        if horizon is None:
            horizon = self.get_makespan_tighter_upper_bound()
        return max(
            self.get_task_start_or_end_tighter_lower_bound(
                task=task, start_or_end=StartOrEnd.END, use_cpm=use_cpm, horizon=horizon
            )
            for task in self.get_last_tasks()
        )

    def get_makespan_tighter_upper_bound(self) -> int:
        """Compute a tighter upper bound on makespan.

        The original makespan upper bound is used when computing tighter bounds for tasks starts and ends,
        via `self.compute_tighter_task_bounds()` or `self.get_task_start_or_end_tighter_upper_bound()`.
        From that tighter bounds, we can derive a new makespan upper bound.

        """
        return max(
            # do not use CPM (not necessary as last tasks horizon are just computed from horizon + time windows even in CPM)
            self.get_task_start_or_end_tighter_upper_bound(
                task=task, start_or_end=StartOrEnd.END, use_cpm=False
            )
            for task in self.get_last_tasks()
        )

    @wrapt.lru_cache(maxsize=None)
    def get_consolidated_precedence_constraints(self) -> dict[Task, set[Task]]:
        """Consolidate precedence constraints defined by problem.

        It takes into account time lags constraints.
        - end to start min constraint with non-negative offsets => precedence constraint
        - start synchronization => corresponding tasks should appear together in successors
        - end synchornization => corresponding tasks should share their successors

        """
        successors = defaultdict(set)

        # end to task min timelag with offset >=0  => precedence constraint
        # (original ones already included in consolidated time lags)
        for task1, task2, offset in self.get_consolidated_time_lags(
            task1_start_or_end=StartOrEnd.END,
            task2_start_or_end=StartOrEnd.START,
            min_or_max=MinOrMax.MIN,
        ):
            if offset >= 0:
                successors[task1].add(task2)

        # end together => same successors
        min_end_to_end_timelags_0_offset = [
            (t1, t2)
            for t1, t2, offset in self.get_consolidated_time_lags(
                task1_start_or_end=StartOrEnd.END,
                task2_start_or_end=StartOrEnd.END,
                min_or_max=MinOrMax.MIN,
            )
            if offset == 0
        ]
        max_end_to_end_timelags_0_offset = [
            (t1, t2) for t2, t1 in min_end_to_end_timelags_0_offset
        ]
        end_together = set(min_end_to_end_timelags_0_offset).intersection(
            max_end_to_end_timelags_0_offset
        )
        for task1, task2 in end_together:
            successors[task1].update(successors[task2])
            # the reverse will be done during the loop as (task2, task1) should also be in end_together

        # start together => same predecessors
        min_start_to_start_timelags_0_offset = [
            (t1, t2)
            for t1, t2, offset in self.get_consolidated_time_lags(
                task1_start_or_end=StartOrEnd.START,
                task2_start_or_end=StartOrEnd.START,
                min_or_max=MinOrMax.MIN,
            )
            if offset == 0
        ]
        max_start_to_start_timelags_0_offset = [
            (t1, t2) for t2, t1 in min_start_to_start_timelags_0_offset
        ]
        start_together = set(min_start_to_start_timelags_0_offset).intersection(
            max_start_to_start_timelags_0_offset
        )
        for task, next_tasks in successors.items():
            for task1, task2 in start_together:
                if task1 in next_tasks:
                    next_tasks.add(task2)

        return successors

    def update_time_lags(self) -> None:
        """Method to call when time lags have been updated.

        Clear cache from consolidated precedence constraints and time lags.

        Returns:

        """
        super().get_consolidated_time_lags.cache_clear()  # beware: parent class method also using cache !
        self.get_consolidated_precedence_constraints.cache_clear()

    def update_precedence_constraints(self) -> None:
        """Method to call when precedence constraints have been updated.

        Clear cache from consolidated precedence constraints and time lags.

        Returns:

        """
        self.update_time_lags()

    def get_nb_max_subtasks(self, task: Task) -> int:
        """Get the maximum number of subtasks allowed to perform the task.

        We compute here a consolidated number from
        - max number of preemptions
        - min duration per subtask and max duration of the task

        """
        max_duration = max(
            self.get_task_mode_duration(task, mode)
            for mode in self.get_task_modes(task)
        )
        return min(
            super().get_nb_max_subtasks(task),
            math.floor(max_duration / self.get_min_duration_per_subtask(task)),
        )

    def satisfy(self, variable: "GenericSchedulingSolution") -> bool:
        return self.satisfy_partial(variable=variable)

    def satisfy_partial(
        self,
        variable: "GenericSchedulingSolution",
        *,
        duration: bool = True,
        preemption: bool = True,
        calendar: bool = True,
        non_renewable_capacity: bool = True,
        precedence: bool = True,
        skill: bool = True,
        allocation: bool = True,
        time_lags: bool = True,
        time_windows: bool = True,
        no_overlap: bool = True,
        forbidden_intervals: bool = True,
        resource_blocking: bool = True,
        mode_constraints: bool = True,
        optional_tasks: bool = True,
        alternative_scheduling: bool = True,
        exclusion_resources: bool = True,
        entity_constraints: bool = True,
        batching: bool = True,
        routing: bool = True,
    ) -> bool:
        """Partial checks on solution.

        One can switch off some checks by setting the corresponding parameter to False.

        Args:
            variable:
            duration:
            preemption:
            calendar:
            non_renewable_capacity:
            precedence:
            skill:
            allocation:
            time_lags:
            time_windows:
            no_overlap:
            forbidden_intervals:
            resource_blocking:
            mode_constraints:
            optional_tasks:
            alternative_scheduling:
            exclusion_resources:
            entity_constraints:
            batching:
        Returns:

        """
        return (
            # presence of tasks
            (not optional_tasks or variable.check_present_tasks())
            and (not optional_tasks or variable.check_present_tasks_relation())
            # duration consistency
            and (not duration or variable.check_duration_constraints())
            # preemption
            and (not preemption or variable.check_preemption())
            # calendar resources capacity violations (unary resources + skills + cumulative resources)
            and (
                not calendar
                or variable.check_all_calendar_resource_capacity_constraints()
            )
            # non-renewable resource violation
            and (
                not non_renewable_capacity
                or variable.check_all_non_renewable_resource_capacity_constraints()
            )
            # precedence relations
            and (not precedence or variable.check_precedence_constraints())
            # skill constraints
            and (
                not skill
                or (
                    variable.check_skill_constraints()
                    and variable.check_only_one_skill_per_task_and_unary_resource()
                    # Check consistency between compatibility/allocation/skill usage
                    and variable.check_skill_usage_and_allocation_consistency()
                )
            )
            and (not allocation or variable.check_allocation_consistency())
            # time lags
            and (not time_lags or variable.check_time_lags())
            # time window
            and (not time_windows or variable.check_time_windows())
            # no overlap
            and (not no_overlap or variable.check_no_overlap())
            # forbidden intervals
            and (not forbidden_intervals or variable.check_forbidden_intervals())
            # resource blocking
            and (not resource_blocking or variable.check_blocking_constraints())
            and (not mode_constraints or variable.check_mode_constraint())
            and (
                not alternative_scheduling
                or variable.check_alternative_scheduling_subproblem()
            )
            and (not exclusion_resources or variable.check_exclusion_constraint())
            and (not allocation or variable.check_forbidden_mode_unary_resource())
            # entity constraints
            and (
                not entity_constraints
                or (
                    variable.check_entity_precedence_constraints()
                    and variable.check_entity_time_lags()
                    and variable.check_entity_time_windows()
                    and variable.check_no_overlap_set_entities()
                )
            )
            # batching constraints
            and (
                not batching
                or (
                    variable.check_batch_size_constraints()
                    and variable.check_task_batch_uniqueness()
                    and variable.check_batch_compatibility()
                    and variable.check_batch_attributes()
                    and variable.check_batch_capacity()
                )
            )
            and (not routing or variable.check_transition_time_constraint())
        )

    @abstractmethod
    def get_list_objective_computer(self) -> list[ObjectiveComputer]: ...

    def get_objective_computer(self, objective: str) -> list[ObjectiveComputer]:
        mapping = {}
        for obj in self.get_list_objective_computer():
            if (obj_name := obj.get_objective_name()) not in mapping:
                mapping[obj_name] = []
            mapping[obj_name].append(obj)
        return mapping.get(objective, [])

    def evaluate(self, variable: GenericSchedulingSolution) -> dict[str, float]:
        dict_eval = {}
        for objective_computer in self.get_list_objective_computer():
            key = objective_computer.get_objective_name()
            if key not in dict_eval:
                dict_eval[key] = 0
            dict_eval[key] += objective_computer.compute_objective(variable)
        return dict_eval

    def get_objective_register(self) -> ObjectiveRegister:
        if len(self.get_list_objective_computer()) == 1:
            handling = ObjectiveHandling.SINGLE
        else:
            handling = ObjectiveHandling.AGGREGATE
        dict_objective = {
            objective_computer.get_objective_name(): ObjectiveDoc(
                type=TypeObjective.OBJECTIVE,
                default_weight=objective_computer.weight_objective,
            )
            for objective_computer in self.get_list_objective_computer()
        }
        return ObjectiveRegister(
            objective_sense=ModeOptim.MINIMIZATION,
            objective_handling=handling,
            dict_objective_to_doc=dict_objective,
        )


class GenericSchedulingSolution(
    RoutingSolution[Task],
    BatchingSolution[Task],
    ResourceBlockingSolution[Task, CumulativeResource, UnaryResource],
    ExclusionSolution[Task, ExclusionResource],
    MultimodeAllocationSolution[Task, UnaryResource],
    SkillSolution[
        Task, UnaryResource, Skill, NonSkillCumulativeResource, UnaryResource
    ],
    CalendarPreemptiveSolution[Task, CumulativeResource, UnaryResource],
    CumulativeResourceUsageByUnaryResourceSolution[
        Task, CumulativeResource, UnaryResource, UnaryResource
    ],
    NonRenewableResourceSolution[Task, NonRenewableResource, UnaryResource],
    PrecedenceSchedulingTimeWindowSolution[Task],
    TimelagSolution[Task],
    NoOverlapSolution[Task],
    AlternativeSchedulingSolution[Task],
    Generic[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ],
):
    """Solution type associated to GenericSchedulingProblem."""

    problem: GenericSchedulingProblem[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ]

    def get_calendar_resource_consumption(
        self, resource: Resource, task: Task, i_subtask: int = 0
    ) -> int:
        """"""
        if self.problem.is_unary_resource(resource=resource):
            # unary resources: 0 (not allocated) or 1 (allocated)
            return int(
                self.is_allocated_to_subtask(
                    task=task, unary_resource=resource, i_subtask=i_subtask
                )
            )
        else:
            # cumulative resources
            return super().get_calendar_resource_consumption(
                resource=resource, task=task, i_subtask=i_subtask
            )

    def compute_workload_dispersion(self) -> int:
        workload = [0 for i in range(len(self.problem.unary_resources_list))]
        for task in self.get_present_tasks():
            urs = self.get_task_allocation(task)
            duration = self.get_duration(task)
            for ur in urs:
                workload[self.problem.get_index_from_unary_resource(ur)] += duration
        nz = [w for w in workload if w > 0]
        if nz:
            return max(nz) - min(nz)
        return 0

    def is_present(self, task: Task) -> bool:
        return self.is_scheduled(task) and self.has_a_mode(task)
