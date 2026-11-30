#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from copy import deepcopy
from typing import Hashable, Iterable, Optional, Union

import numpy as np
import wrapt

from discrete_optimization.generic_tasks_tools.allocation import (
    NoUnaryResource,
    WithoutAllocationProblem,
)
from discrete_optimization.generic_tasks_tools.allocation_preemptive import (
    WithoutAllocationPreemptiveSolution,
)
from discrete_optimization.generic_tasks_tools.calendar_resource import (
    convert_calendar_to_availability_intervals,
)
from discrete_optimization.generic_tasks_tools.exclusions import NoExclusionResource
from discrete_optimization.generic_tasks_tools.generic_scheduling import (
    GenericSchedulingProblem,
    GenericSchedulingSolution,
)
from discrete_optimization.generic_tasks_tools.objectives.makespan import (
    MakespanObjectiveComputer,
)
from discrete_optimization.generic_tasks_tools.objectives.objective_computer import (
    ObjectiveComputer,
)
from discrete_optimization.generic_tasks_tools.preemptive import (
    WithoutPreemptionSolution,
)
from discrete_optimization.generic_tasks_tools.skill import (
    NoSkill,
    WithoutSkillProblem,
    WithoutSkillSolution,
)
from discrete_optimization.generic_tools.do_problem import (
    Solution,
)

Resource = str
NonRenewableResource = str
CumulativeResource = Resource
NonSkillCumulativeResource = CumulativeResource
Task = Hashable


class RcpspResourceDependentSolution(
    GenericSchedulingSolution[
        Task,
        NoUnaryResource,
        NoSkill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        NoExclusionResource,
    ],
    WithoutSkillSolution[
        Task, NoUnaryResource, NonSkillCumulativeResource, NoUnaryResource
    ],
    WithoutAllocationPreemptiveSolution[Task],
    WithoutPreemptionSolution[Task],
):
    def get_end_time(self, task: Task) -> int:
        return self.schedule[task][1]

    def get_start_time(self, task: Task) -> int:
        return self.schedule[task][0]

    def get_mode(self, task: Task) -> int:
        return self.modes[task]

    def copy(self) -> Solution:
        return RcpspResourceDependentSolution(
            problem=self.problem,
            schedule=deepcopy(self.schedule),
            modes=deepcopy(self.modes),
        )

    def __init__(
        self,
        problem: "RcpspResourceDependentProblem",
        schedule: dict[Task, tuple[int, int]],
        modes: dict[Task, int],
    ):
        super().__init__(problem)
        self.problem = problem
        self.schedule = schedule
        self.modes = modes


class RcpspResourceDependentProblem(
    GenericSchedulingProblem[
        Task,
        NoUnaryResource,
        NoSkill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        NoExclusionResource,
    ],
    WithoutSkillProblem[
        Task, NoUnaryResource, NonSkillCumulativeResource, NoUnaryResource
    ],
    WithoutAllocationProblem[Task],
):
    """RCPSP with resource-dependent consumption.

    Supports consumption that depends on other tasks' modes.

    **Encoding in mode_details:**

    Fixed consumption (int):

        >>> mode_details = {
        ...     "task_A": {0: {"duration": 5, "electricity": 10}}
        ... }

    Dependent consumption (dict mapping):

        >>> mode_details = {
        ...     "task_A": {
        ...         0: {
        ...             "duration": 5,
        ...             "electricity": {
        ...                 frozenset([("task_B", 0)]): 10,  # B in mode 0: use 10
        ...                 frozenset([("task_B", 1)]): 8,   # B in mode 1: use 8
        ...             }
        ...         }
        ...     }
        ... }

    See `CumulativeResourceProblem` for full documentation.
    """

    @property
    def non_skill_cumulative_resources_list(self) -> list[NonSkillCumulativeResource]:
        return [r for r in self.resources if r not in self.non_renewable_resources]

    def is_non_renewable_resource_task_mode_consumption_dependent(
        self, resource: NonRenewableResource, task: Task, mode: int
    ):
        if isinstance(self.mode_details[task][mode].get(resource, 0), int):
            return False
        if isinstance(self.mode_details[task][mode].get(resource, 0), dict):
            return True
        return None

    def is_cumulative_resource_task_mode_consumption_dependent(
        self, resource: CumulativeResource, task: Task, mode: int
    ) -> bool:
        """Check if consumption depends on other tasks' modes.

        Determined by type in mode_details: int → False, dict → True, missing → None.
        """
        if isinstance(self.mode_details[task][mode].get(resource, 0), int):
            return False
        if isinstance(self.mode_details[task][mode].get(resource, 0), dict):
            return True
        return None

    def get_cumulative_resource_consumption_mapping(
        self, resource: CumulativeResource, task: Task, mode: int
    ) -> dict[frozenset[tuple[Task, int]], int]:
        """Get resource consumption mapping from mode_details.

        Returns the dict for dependent tasks, or {frozenset([]): value} for standard tasks.
        """
        if self.is_cumulative_resource_task_mode_consumption_dependent(
            resource, task, mode
        ):
            return self.mode_details[task][mode][resource]
        return super().get_cumulative_resource_consumption_mapping(resource, task, mode)

    def get_non_renewable_resource_consumption_mapping(
        self, resource: NonRenewableResource, task: Task, mode: int
    ) -> dict[frozenset[tuple[Task, int]], int]:
        if self.is_non_renewable_resource_task_mode_consumption_dependent(
            resource, task, mode
        ):
            return self.mode_details[task][mode][resource]
        return super().get_non_renewable_resource_consumption_mapping(
            resource, task, mode
        )

    def get_cumulative_resource_consumption(
        self, resource: CumulativeResource, task: Task, mode: int
    ) -> int:
        return self.mode_details[task][mode].get(resource, 0)

    @wrapt.lru_cache(maxsize=None)
    def get_resource_availabilities(
        self, resource: Resource
    ) -> list[tuple[int, int, int]]:
        return convert_calendar_to_availability_intervals(
            calendar=self.resources[resource], horizon=self.horizon
        )

    def get_task_mode_duration(self, task: Task, mode: int) -> int:
        return self.mode_details[task][mode]["duration"]

    @property
    def non_renewable_resources_list(self) -> list[NonRenewableResource]:
        return self.non_renewable_resources

    def get_non_renewable_resource_capacity(
        self, resource: NonRenewableResource
    ) -> int:
        capacity = self.resources[resource]
        if np.isscalar(capacity):
            return capacity
        else:
            return capacity[0]

    def get_non_renewable_resource_consumption(
        self, resource: NonRenewableResource, task: Task, mode: int
    ) -> int:
        return self.mode_details[task][mode].get(resource, 0)

    def get_precedence_constraints(self) -> dict[Task, Iterable[Task]]:
        return self.successors

    def get_makespan_upper_bound(self) -> int:
        return self.horizon

    def get_task_modes(self, task: Task) -> set[int]:
        return list(self.mode_details[task].keys())

    @property
    def tasks_list(self) -> list[Task]:
        return self._tasks_list

    def get_solution_type(self) -> type[Solution]:
        return RcpspResourceDependentSolution

    def get_list_objective_computer(self) -> list[ObjectiveComputer]:
        return self.list_objective_computer

    def __init__(
        self,
        resources: dict[str, Union[int, list[int]]],
        non_renewable_resources: list[str],
        mode_details: dict[Hashable, dict[int, dict[str, int]]],
        successors: dict[Hashable, list[Hashable]],
        horizon: int,
        tasks_list: Optional[list[Hashable]] = None,
        source_task: Optional[Hashable] = None,
        sink_task: Optional[Hashable] = None,
        list_objective_computer: list[ObjectiveComputer] = None,
    ):
        self.resources = resources
        self.non_renewable_resources = non_renewable_resources
        self.mode_details = mode_details
        self.successors = successors
        self.horizon = horizon
        self._tasks_list = tasks_list
        if tasks_list is None:
            self._tasks_list = list(self.mode_details.keys())
        self.source_task = source_task
        self.sink_task = sink_task
        if list_objective_computer is None:
            self.list_objective_computer = [
                MakespanObjectiveComputer(self, weight_objective=1)
            ]
        else:
            self.list_objective_computer = list_objective_computer
