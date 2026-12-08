#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
#  This is where the real cumulative constraint is happening
#  It is there to handle the resource blocking,
#  the calendar preemptive,
#  the classic ones.
from typing import Generic

from discrete_optimization.generic_tasks_tools.allocation import UnaryResource
from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.calendar_preemptive import (
    CalendarPreemptiveProblem,
)
from discrete_optimization.generic_tasks_tools.calendar_resource import (
    Resource,
)
from discrete_optimization.generic_tasks_tools.cumulative_resource import (
    CumulativeResource,
    OtherCalendarResource,
)
from discrete_optimization.generic_tasks_tools.resource_blocking import (
    ResourceBlockingProblem,
)
from discrete_optimization.generic_tasks_tools.resource_usage_by_unary import (
    CumulativeResourceUsageByUnaryResourceProblem,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.calendar_preemptive import (
    CalendarPreemptiveCpSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.resource_blocking import (
    ResourceBlockingCpSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.resource_usage_by_unary import (
    ResourceUsageByUnaryResourceCpSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.typing import (
    IntervalVar,
    LinearExpr,
)
from discrete_optimization.generic_tasks_tools.utils import optional_override_implem


class ProblemWithCalendarPreemptiveAndResourceBlockingAndUnaryResource(
    ResourceBlockingProblem[Task, CumulativeResource, OtherCalendarResource],
    CalendarPreemptiveProblem[Task, CumulativeResource, OtherCalendarResource],
    CumulativeResourceUsageByUnaryResourceProblem[
        Task, CumulativeResource, OtherCalendarResource, UnaryResource
    ],
    Generic[Task, CumulativeResource, OtherCalendarResource, UnaryResource],
):
    pass


class CalendarResourceGenericCpSolver(
    ResourceBlockingCpSolver[Task, CumulativeResource, OtherCalendarResource],
    CalendarPreemptiveCpSolver[Task, CumulativeResource, OtherCalendarResource],
    ResourceUsageByUnaryResourceCpSolver[
        Task, CumulativeResource, OtherCalendarResource, UnaryResource
    ],
    Generic[Task, CumulativeResource, OtherCalendarResource, UnaryResource],
):
    problem: ProblemWithCalendarPreemptiveAndResourceBlockingAndUnaryResource[
        Task, CumulativeResource, OtherCalendarResource, UnaryResource
    ]
    use_no_overlap_for_capa_1: bool = True
    """Flag to use rather no_overlap constraint when resource capacity is 1."""
    use_cumulative_for_capa_1: bool = False
    """Flag to use rather cumulative constraint when resource capacity is 1."""
    merged_demand_var_for_task: dict[tuple[Task, CumulativeResource, int], LinearExpr]
    initialized_merged_demand_var_for_task: bool = False

    def get_resource_interval_and_consumption_for_subtask(
        self, resource: Resource, task: Task, i_subtask: int
    ) -> tuple[IntervalVar, LinearExpr]:
        conso = self.merged_demand_var_for_task[(task, resource, i_subtask)]
        return self.get_subtask_interval(task=task, i_subtask=i_subtask), conso

    # Warning : this impacts the create_calendar_resources_constraint(),
    # including the unary resource dependent consumption
    @optional_override_implem
    def get_resource_consumption_intervals(
        self, resource: Resource
    ) -> list[tuple[IntervalVar, LinearExpr]]:
        if self.problem.is_cumulative_resource(resource):
            if (
                self.avoid_interval_optional_for_cumulative_resources
                or self.problem.has_any_cumulative_consumption_dependent()
                or self.problem.has_any_resource_consumption_depend_on_unary_resource()
            ):
                # no optional interval, use rather demand variables
                return [
                    (self.get_subtask_interval(task=task, i_subtask=i_subtask), conso)
                    for task in self.problem.tasks_list
                    for i_subtask in range(self.problem.get_nb_max_subtasks(task))
                    if not isinstance(
                        (
                            conso := self.merged_demand_var_for_task[
                                (task, resource, i_subtask)
                            ]
                        ),
                        int,
                    )
                    or conso > 0
                ]
            else:
                return [
                    (
                        self.get_subtask_mode_interval(
                            task=task, mode=mode, i_subtask=i_subtask
                        ),
                        conso,
                    )
                    for task in self.problem.tasks_list
                    for i_subtask in range(self.problem.get_nb_max_subtasks(task))
                    for mode in self.problem.get_task_modes(task=task)
                    if (
                        conso := self.problem.get_cumulative_resource_consumption(
                            resource=resource, task=task, mode=mode
                        )
                    )
                    > 0
                ]
        else:
            raise NotImplementedError(
                f"{resource} is not a cumulative resource whose consumption depends only on task mode."
            )

    def get_resource_consumption_intervals_with_removal(
        self, resource: Resource, apply_remove: bool = True
    ) -> list[tuple[IntervalVar, LinearExpr]]:
        if self.problem.is_cumulative_resource(resource):
            if apply_remove:
                _, remove = (
                    self.get_individual_task_consumption_resource_to_be_included(
                        resource
                    )
                )
            else:
                remove = set()
            if (
                self.avoid_interval_optional_for_cumulative_resources
                or self.problem.has_any_cumulative_consumption_dependent()
                or self.problem.has_any_resource_consumption_depend_on_unary_resource()
            ):
                # no optional interval, use rather demand variables
                return [
                    (self.get_subtask_interval(task=task, i_subtask=i_subtask), conso)
                    for task in self.problem.tasks_list
                    for i_subtask in range(self.problem.get_nb_max_subtasks(task))
                    if not isinstance(
                        (
                            conso := self.merged_demand_var_for_task[
                                (task, resource, i_subtask)
                            ]
                        ),
                        int,
                    )
                    or conso > 0
                    and (not apply_remove or task not in remove)
                ]
            else:
                return [
                    (
                        self.get_subtask_mode_interval(
                            task=task, mode=mode, i_subtask=i_subtask
                        ),
                        conso,
                    )
                    for task in self.problem.tasks_list
                    for i_subtask in range(self.problem.get_nb_max_subtasks(task))
                    for mode in self.problem.get_task_modes(task=task)
                    if (
                        conso := self.problem.get_cumulative_resource_consumption(
                            resource=resource, task=task, mode=mode
                        )
                    )
                    > 0
                    and (not apply_remove or task not in remove)
                ]
        else:
            raise NotImplementedError(
                f"{resource} is not a cumulative resource whose consumption depends only on task mode."
            )

    def get_resource_interval_and_consumption_for_subtask_and_mode(
        self, resource: Resource, task: Task, mode: int, i_subtask: int
    ) -> tuple[IntervalVar, LinearExpr]:
        if self.problem.is_cumulative_resource_task_mode_consumption_dependent(
            resource, task, mode
        ):
            return (
                self.get_subtask_mode_interval(
                    task=task, mode=mode, i_subtask=i_subtask
                ),
                self.merged_demand_var_for_task[(task, resource, i_subtask)],
            )
        return (
            self.get_subtask_mode_interval(task=task, mode=mode, i_subtask=i_subtask),
            self.merged_demand_var_for_task[(task, resource, i_subtask)],
        )

    def initialize_merged_demand_var(self):
        self.merged_demand_var_for_task = {}
        for task in self.problem.tasks_list:
            for resource in self.problem.cumulative_resources_list:
                for i_subtask in range(self.problem.get_nb_max_subtasks(task)):
                    unary_demand = self.get_resource_demand_from_unary(
                        task=task, resource=resource, i_subtask=i_subtask
                    )
                    if isinstance(unary_demand, int):
                        self.merged_demand_var_for_task[(task, resource, i_subtask)] = (
                            unary_demand
                            + self.get_cumulative_resource_demand_variable(
                                task=task, resource=resource
                            )
                        )
                    else:
                        # TODO reduce domain
                        domain = self.problem.get_possible_cumulative_resource_consumption_all_modes(
                            resource=resource, task=task
                        )
                        possible_unary_demand = [
                            self.problem.get_resource_consumption_when_unary_resource_allocated(
                                task=task,
                                mode=mode,
                                unary_resource=ur,
                                resource=resource,
                            )
                            for mode in self.problem.get_task_modes(task)
                            for ur in self.problem.unary_resources_list
                        ]
                        max_val = max(domain)
                        max_unary_demand = max(possible_unary_demand)
                        self.merged_demand_var_for_task[(task, resource, i_subtask)] = (
                            self.create_int_var(
                                lb=0,
                                ub=max_val + max_unary_demand,
                                name=f"merged_conso_{resource}_{task}_{i_subtask}",
                            )
                        )
                        self.add_bool_constraint(
                            self.merged_demand_var_for_task[(task, resource, i_subtask)]
                            == unary_demand
                            + self.get_cumulative_resource_demand_variable(
                                task=task, resource=resource
                            )
                        )
        self.initialized_merged_demand_var_for_task = True

    def create_calendar_resources_constraint(self, resource: Resource):
        if not self.initialized_merged_demand_var_for_task:
            self.initialize_merged_demand_var()
        if (
            not self.problem.has_any_calendar_preempted()
            or resource not in self.problem.cumulative_resources_list
        ):
            super().create_calendar_resources_constraint(resource)
            return
        decomposition = (
            self.problem.compute_calendar_break_and_task_for_cumulative_decomposition(
                resource
            )
        )
        capacity = self.problem.get_resource_max_capacity(resource)
        reservation_blocking, active_blocking = self.get_blocking_intervals_and_demands(
            resource
        )
        tasks_of_interest_with_unary_dependent = self.problem.get_tasks_of_interest_with_unary_resource_dependency_for_resource(
            resource
        )
        _, to_remove = self.get_individual_task_consumption_resource_to_be_included(
            resource
        )
        for decomp in decomposition:
            subset_tasks_all = set([x[0] for x in decomp["set_task_mode_conso"]])
            subset_tasks = set([x for x in subset_tasks_all if x not in to_remove])
            task_mode_of_interest_all = set(
                [(x[0], x[1]) for x in decomp["set_task_mode_conso"]]
            )
            task_mode_of_interest = set(
                [x for x in task_mode_of_interest_all if x[0] not in to_remove]
            )
            task_to_include_as_one = set()
            task_mode_to_include = set()
            task_to_include_as_one_all = set()
            task_mode_to_include_as_one_all = set()
            for t in subset_tasks:
                modes = self.problem.get_task_modes(t)
                if all((t, m) in task_mode_of_interest for m in modes):
                    task_to_include_as_one.add(t)
                else:
                    for m in modes:
                        if (t, m) in task_mode_of_interest:
                            task_mode_to_include.add((t, m))
            for t in subset_tasks_all:
                modes = self.problem.get_task_modes(t)
                if all((t, m) in task_to_include_as_one_all for m in modes):
                    task_to_include_as_one_all.add(t)
                else:
                    for m in modes:
                        if (t, m) in task_to_include_as_one_all:
                            task_mode_to_include_as_one_all.add((t, m))
            task_to_include_as_one_all.update(tasks_of_interest_with_unary_dependent)
            task_to_include_as_one.update(tasks_of_interest_with_unary_dependent)
            # Include with blocking
            itvs = [
                self.get_resource_interval_and_consumption_for_subtask(
                    resource=resource, task=t, i_subtask=i_subtask
                )
                for t in task_to_include_as_one
                for i_subtask in range(self.problem.get_nb_max_subtasks(t))
            ]
            itvs.extend(
                [
                    self.get_resource_interval_and_consumption_for_subtask_and_mode(
                        resource=resource, task=x[0], mode=x[1], i_subtask=i_subtask
                    )
                    for x in task_mode_to_include
                    for i_subtask in range(self.problem.get_nb_max_subtasks(x[0]))
                ]
            )
            calendar_intervals = [
                (
                    self.create_interval_var(
                        start=f[0], duration=f[1] - f[0], name=f"res_"
                    ),
                    f[2],
                )
                for f in decomp["calendar_tasks"]
            ]
            # current_reservation = [
            #    x
            #    for x in reservation_blocking
            #    if x[1] + decomp["val"] <= capacity
            # ]
            current_reservation = []
            all_intervals = []
            all_intervals.extend(itvs)
            all_intervals.extend(active_blocking)
            all_intervals.extend(current_reservation)
            all_intervals.extend(calendar_intervals)
            if itvs or active_blocking or current_reservation:
                if capacity == 1 and all(
                    isinstance(v[1], int) and v[1] == 1 for v in all_intervals
                ):
                    if (
                        self.use_no_overlap_for_capa_1
                        or not self.use_cumulative_for_capa_1
                    ):
                        self.add_no_overlap([x[0] for x in all_intervals])
                    if self.use_cumulative_for_capa_1:
                        self.add_cumulative_with_scheduling(
                            intervals=[x[0] for x in all_intervals],
                            demands=[x[1] for x in all_intervals],
                            capacity=capacity,
                        )
                else:
                    self.add_cumulative_with_scheduling(
                        [x[0] for x in all_intervals],
                        [x[1] for x in all_intervals],
                        capacity,
                    )
            # without removed task =
            itvs = [
                self.get_resource_interval_and_consumption_for_subtask(
                    resource=resource, task=t, i_subtask=i_subtask
                )
                for t in task_to_include_as_one_all
                for i_subtask in range(self.problem.get_nb_max_subtasks(t))
            ]
            itvs.extend(
                [
                    self.get_resource_interval_and_consumption_for_subtask_and_mode(
                        resource=resource, task=x[0], mode=x[1], i_subtask=i_subtask
                    )
                    for x in task_mode_to_include_as_one_all
                    for i_subtask in range(self.problem.get_nb_max_subtasks(x[0]))
                ]
            )
            all_intervals = []
            all_intervals.extend(itvs)
            all_intervals.extend(calendar_intervals)
            if capacity == 1 and all(
                isinstance(v[1], int) and v[1] == 1 for v in all_intervals
            ):
                if self.use_no_overlap_for_capa_1 or not self.use_cumulative_for_capa_1:
                    self.add_no_overlap([x[0] for x in all_intervals])
                if self.use_cumulative_for_capa_1:
                    self.add_cumulative(
                        intervals=[x[0] for x in all_intervals],
                        demands=[x[1] for x in all_intervals],
                        capacity=capacity,
                    )
            else:
                self.add_cumulative(
                    [x[0] for x in all_intervals],
                    [x[1] for x in all_intervals],
                    capacity,
                )

        if self.problem.has_any_blocking():
            actual_tasks_intervals_n_consumptions = (
                self.get_resource_consumption_intervals_with_removal(
                    resource, apply_remove=True
                )
            )
            # MORE
            # CLASSICAL
            # CONSTRAINT
            intervals_no_calendar = []
            intervals_no_calendar.extend(actual_tasks_intervals_n_consumptions)
            intervals_no_calendar.extend(reservation_blocking)
            intervals_no_calendar.extend(active_blocking)
            intervals_1 = [
                interval
                for interval, demand in intervals_no_calendar
                if not isinstance(demand, int) or demand > 0
            ]
            demands_1 = [
                demand
                for interval, demand in intervals_no_calendar
                if not isinstance(demand, int) or demand > 0
            ]
            if len(intervals_1) > 0:
                if capacity == 1 and all(
                    isinstance(v, int) and v == 1 for v in demands_1
                ):
                    if (
                        self.use_no_overlap_for_capa_1
                        or not self.use_cumulative_for_capa_1
                    ):
                        self.add_no_overlap(intervals_1)
                    if self.use_cumulative_for_capa_1:
                        self.add_cumulative_with_scheduling(
                            intervals=intervals_1, demands=demands_1, capacity=capacity
                        )
                else:
                    self.add_cumulative_with_scheduling(
                        intervals=intervals_1, demands=demands_1, capacity=capacity
                    )
            # Get fake tasks for calendar gaps
            actual_tasks_intervals_n_consumptions = (
                self.get_resource_consumption_intervals_with_removal(
                    resource, apply_remove=False
                )
            )
            intervals_no_calendar = []
            intervals_no_calendar.extend(actual_tasks_intervals_n_consumptions)
            intervals_1 = [
                interval
                for interval, demand in intervals_no_calendar
                if not isinstance(demand, int) or demand > 0
            ]
            demands_1 = [
                demand
                for interval, demand in intervals_no_calendar
                if not isinstance(demand, int) or demand > 0
            ]
            if len(intervals_1) > 0:
                if capacity == 1 and all(
                    isinstance(v, int) and v == 1 for v in demands_1
                ):
                    if (
                        self.use_no_overlap_for_capa_1
                        or not self.use_cumulative_for_capa_1
                    ):
                        self.add_no_overlap(intervals_1)
                    if self.use_cumulative_for_capa_1:
                        self.add_cumulative(
                            intervals=intervals_1, demands=demands_1, capacity=capacity
                        )
                else:
                    self.add_cumulative(
                        intervals=intervals_1, demands=demands_1, capacity=capacity
                    )
            fake_tasks_intervals = [
                (
                    self.create_interval_var(
                        start=start,
                        duration=end - start,
                        name=f"fake_task_{resource}_{i_task}",
                    ),
                    value,
                )
                for i_task, (start, end, value) in enumerate(
                    self.problem.get_fake_tasks(resource=resource)
                )
            ]
            if active_blocking or fake_tasks_intervals:
                intervals_with_calendar = []
                intervals_with_calendar.extend(
                    [
                        self.get_resource_interval_and_consumption_for_subtask(
                            resource=resource, task=task, i_subtask=i_subtask
                        )
                        for task in self.problem.tasks_list
                        for i_subtask in range(self.problem.get_nb_max_subtasks(task))
                        if not self.problem.is_task_calendar_preempted(task)
                        and task not in to_remove
                    ]
                )
                intervals_with_calendar.extend(active_blocking)
                intervals_with_calendar.extend(fake_tasks_intervals)
                intervals_2 = [
                    interval
                    for interval, demand in intervals_with_calendar
                    if not isinstance(demand, int) or demand > 0
                ]
                demands_2 = [
                    demand
                    for interval, demand in intervals_with_calendar
                    if not isinstance(demand, int) or demand > 0
                ]

                if len(intervals_2) > 0:
                    if capacity == 1 and all(
                        isinstance(v, int) and v == 1 for v in demands_2
                    ):
                        if (
                            self.use_no_overlap_for_capa_1
                            or not self.use_cumulative_for_capa_1
                        ):
                            self.add_no_overlap(intervals_2)
                        if self.use_cumulative_for_capa_1:
                            self.add_cumulative_with_scheduling(
                                intervals=intervals_2,
                                demands=demands_2,
                                capacity=capacity,
                            )
                    else:
                        self.add_cumulative_with_scheduling(
                            intervals=intervals_2, demands=demands_2, capacity=capacity
                        )
