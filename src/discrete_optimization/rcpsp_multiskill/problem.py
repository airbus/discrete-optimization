#  Copyright (c) 2022 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.

from __future__ import annotations

import logging
import math
from collections import defaultdict
from collections.abc import Hashable
from copy import deepcopy
from enum import Enum
from functools import partial
from typing import Optional, Union

import numpy as np
import scipy.stats as ss
import wrapt

from discrete_optimization.generic_rcpsp_tools.attribute_type import (
    ListIntegerRcpsp,
    PermutationRcpsp,
)
from discrete_optimization.generic_tasks_tools.calendar_resource import (
    convert_calendar_to_availability_intervals,
    merge_resources_calendars,
)
from discrete_optimization.generic_tasks_tools.enums import AbsentValue, StartOrEnd
from discrete_optimization.generic_tasks_tools.exclusions import NoExclusionResource
from discrete_optimization.generic_tasks_tools.generic_scheduling import (
    GenericSchedulingProblem,
    GenericSchedulingSolution,
)
from discrete_optimization.generic_tasks_tools.generic_scheduling_utils import Objective
from discrete_optimization.generic_tasks_tools.objectives.makespan import (
    MakespanObjectiveComputer,
)
from discrete_optimization.generic_tasks_tools.objectives.objective_computer import (
    ObjectiveComputer,
)
from discrete_optimization.generic_tasks_tools.objectives.soft_time_penalty import (
    SoftTimePenaltyComputer,
)
from discrete_optimization.generic_tasks_tools.preemptive import (
    WithoutPreemptionSolution,
)
from discrete_optimization.generic_tools.do_problem import (
    ModeOptim,
    ObjectiveDoc,
    ObjectiveHandling,
    ObjectiveRegister,
    Problem,
    Solution,
    TupleFitness,
    TypeObjective,
)
from discrete_optimization.generic_tools.encoding_register import EncodingRegister
from discrete_optimization.generic_tools.graph_api import Graph
from discrete_optimization.rcpsp.problem import (
    RcpspProblem,
)
from discrete_optimization.rcpsp.special_constraints import (
    SpecialConstraintsDescription,
)
from discrete_optimization.rcpsp.utils import TOO_BIG_TIME
from discrete_optimization.rcpsp_multiskill.fast_function_ms_rcpsp import (
    sgs_fast_ms,
    sgs_fast_ms_partial_schedule,
    sgs_fast_ms_preemptive,
    sgs_fast_ms_preemptive_partial_schedule,
    sgs_fast_ms_preemptive_some_special_constraints,
)

logger = logging.getLogger(__name__)

NB_EMPLOYEES_LB = "nb_employees_lower_bound"


def tree():
    return defaultdict(tree)


class ScheduleGenerationScheme(Enum):
    SERIAL_SGS = 0
    PARALLEL_SGS = 1


class TaskDetails:
    def __init__(self, start, end, resource_units_used: list[int]):
        self.start = start
        self.end = end
        self.resource_units_used = resource_units_used

    def __str__(self):
        return (
            "Start :"
            + str(self.start)
            + " End : "
            + str(self.end)
            + " Resource "
            + str(self.resource_units_used)
        )


class TaskDetailsPreemptive:
    def __init__(
        self,
        starts: list[int],
        ends: list[int],
        resource_units_used: list[list[Hashable]],
    ):
        self.starts = starts
        self.ends = ends
        self.resource_units_used = resource_units_used

    def __str__(self):
        return (
            "Start :"
            + str(self.starts)
            + " End : "
            + str(self.ends)
            + " Resource "
            + str(self.resource_units_used)
        )


Task = Hashable
UnaryResource = Hashable
Skill = str
NonSkillCumulativeResource = str
CumulativeResource = Skill | NonSkillCumulativeResource
Resource = CumulativeResource | UnaryResource
NonRenewableResource = str


class MultiskillRcpspSolution(
    GenericSchedulingSolution[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        NoExclusionResource,
    ],
    WithoutPreemptionSolution[Task],
):
    problem: MultiskillRcpspProblem

    def __init__(
        self,
        problem: Problem,
        modes: dict[Hashable, int],
        schedule: dict[
            Hashable, dict[str, int]
        ],  # (task: {"start_time": start, "end_time": }}
        employee_usage: dict[Hashable, dict[Hashable, set[str]]],
    ):  # {task: {employee: set(skills})}):
        super().__init__(problem=problem)
        self.modes = modes
        self.schedule = schedule
        self.employee_usage = employee_usage

    def get_number_of_part(self, task):
        return 1

    def get_start_times_list(self, task):
        return [self.get_start_time(task)]

    def get_end_times_list(self, task):
        return [self.get_end_time(task)]

    def employee_used(self, task):
        if task not in self.employee_usage:
            return [[] for i in range(self.get_number_of_part(task))]
        else:
            return [
                [
                    e
                    for e in self.employee_usage[task]
                    if len(self.employee_usage[task][e]) > 0
                ]
            ]

    def copy(self):
        return MultiskillRcpspSolution(
            problem=self.problem,
            modes=deepcopy(self.modes),
            schedule=deepcopy(self.schedule),
            employee_usage=deepcopy(self.employee_usage),
        )

    def get_start_time(self, task) -> int | AbsentValue:
        if task in self.schedule:
            time = self.schedule[task]["start_time"]
            if time != TOO_BIG_TIME:
                return time
            else:
                return AbsentValue.ABSENT
        return AbsentValue.ABSENT

    def get_end_time(self, task) -> int | AbsentValue:
        if task in self.schedule:
            time = self.schedule[task]["end_time"]
            if time != TOO_BIG_TIME:
                return time
            else:
                return AbsentValue.ABSENT
        return AbsentValue.ABSENT

    def get_active_time(self, task):
        if self.is_present(task):
            return list(range(self.get_start_time(task), self.get_end_time(task)))
        else:
            return []

    def is_allocated_to_subtask(
        self, task: Task, unary_resource: UnaryResource, i_subtask: int = 0
    ) -> bool:
        if i_subtask > 0:
            raise RuntimeError(
                "You should use PreemptiveMultiskillRcpspSolution when tasks can be preempted."
            )
        return (
            task in self.employee_usage
            and unary_resource in self.employee_usage[task]
            and len(self.employee_usage[task][unary_resource]) > 0
        )

    def get_mode(self, task: Task) -> int:
        return self.modes[task]

    def is_skill_used(
        self,
        task: Task,
        unary_resource: UnaryResource,
        skill: Skill,
        i_subtask: int = 0,
    ) -> bool:
        if i_subtask > 0:
            raise RuntimeError(
                "You should use PreemptiveMultiskillRcpspSolution when tasks can be preempted."
            )
        return (
            task in self.employee_usage
            and unary_resource in self.employee_usage[task]
            and skill in self.employee_usage[task][unary_resource]
        )


class PreemptiveMultiskillRcpspSolution(MultiskillRcpspSolution):
    def __init__(
        self,
        problem: Problem,
        modes: dict[Hashable, int],
        schedule: dict[Hashable, dict[str, list[int]]],
        employee_usage: dict[Hashable, list[dict[Hashable, set[str]]]],
    ):  # {task: {employee: set(skills})}):
        super().__init__(problem, modes, schedule, None)
        self.employee_usage = employee_usage

    def copy(self):
        return PreemptiveMultiskillRcpspSolution(
            problem=self.problem,
            modes=deepcopy(self.modes),
            schedule=deepcopy(self.schedule),
            employee_usage=deepcopy(self.employee_usage),
        )

    def get_start_time(self, task) -> int | AbsentValue:
        return self.schedule.get(task, {"starts": [None]})["starts"][0]

    def get_start_times_list(self, task):
        return self.schedule.get(task, {"starts": [None]})["starts"]

    def get_end_time(self, task) -> int | AbsentValue:
        return self.schedule.get(task, {"ends": [None]})["ends"][-1]

    def get_end_times_list(self, task):
        return self.schedule.get(task, {"ends": [None]})["ends"]

    def get_active_time(self, task):
        l = []
        for s, e in zip(self.schedule[task]["starts"], self.schedule[task]["ends"]):
            l += list(range(s, e))
        return l

    def get_nb_task_preemption(self):
        return len([t for t in self.schedule if len(self.schedule[t]["starts"]) > 1])

    def total_number_of_cut(self):
        return sum([self.get_number_of_part(task) - 1 for task in self.schedule])

    def get_number_of_part(self, task):
        return len(self.schedule.get(task, {"starts": []})["starts"])

    def get_min_duration_subtask(self):
        return min(
            [
                e - s
                for t in self.schedule
                for e, s in zip(self.schedule[t]["ends"], self.schedule[t]["starts"])
                if len(self.schedule[t]["starts"]) > 1
            ],
            default=None,
        )

    def get_max_preempted(self):
        return max([len(self.schedule[t]["starts"]) for t in self.schedule])

    def get_task_preempted(self):
        return [t for t in self.schedule if len(self.schedule[t]["starts"]) > 1]

    def employee_used(self, task):
        if task not in self.employee_usage:
            return [[] for i in range(self.get_number_of_part(task))]
        else:
            return [
                [
                    e
                    for e in self.employee_usage[task][i]
                    if len(self.employee_usage[task][i][e]) > 0
                ]
                for i in range(self.get_number_of_part(task))
            ]


def schedule_solution_to_variant(solution: MultiskillRcpspSolution):
    s: MultiskillRcpspSolution = solution
    priority_list_task = sorted(s.schedule, key=lambda x: s.schedule[x]["start_time"])
    priority_list_task.remove(s.problem.source_task)
    priority_list_task.remove(s.problem.sink_task)
    workers = []
    for i in solution.problem.tasks_list_non_dummy:
        w = []
        if len(s.employee_usage.get(i, {})) > 0:
            w = [w for w in s.employee_usage.get(i)]
        w += [wi for wi in s.problem.employees if wi not in w]
        workers += [w]
    solution = VariantMultiskillRcpspSolution(
        problem=s.problem,
        priority_list_task=[
            solution.problem.index_task_non_dummy[p] for p in priority_list_task
        ],
        priority_worker_per_task=workers,
        modes_vector=[s.modes[i] for i in s.problem.tasks_list_non_dummy],
    )
    return solution


class VariantMultiskillRcpspSolution(MultiskillRcpspSolution):
    problem: VariantMultiskillRcpspProblem

    def __init__(
        self,
        problem: Problem,
        modes_vector: Optional[list[int]] = None,
        modes_vector_from0: Optional[list[int]] = None,
        priority_list_task: Optional[list[int]] = None,
        priority_worker_per_task: Optional[list[list[UnaryResource]]] = None,
        priority_worker_per_task_perm: Optional[list[int]] = None,
        modes: dict[int, int] = None,
        schedule: dict[int, dict[str, int]] = None,
        employee_usage: dict[int, dict[int, set[str]]] = None,
        fast: bool = True,
    ):  # {task: {employee: set(skills})}):
        super().__init__(problem, modes, schedule, employee_usage)
        self.priority_list_task = priority_list_task
        self.modes_vector = modes_vector
        self.modes_vector_from0 = modes_vector_from0
        self.priority_worker_per_task = priority_worker_per_task
        if (
            priority_worker_per_task is None
            and priority_worker_per_task_perm is not None
        ):
            # use priority_worker_per_task_perm only if not priority_worker_per_task set
            # as this is another representation of the same information
            self.priority_worker_per_task_perm = priority_worker_per_task_perm

        if self.modes_vector is None and self.modes_vector_from0 is None:
            if "fixed_modes" in self.problem.__dict__:
                self.modes_vector = self.problem.fixed_modes
                self.modes_vector_from0 = [x - 1 for x in self.problem.fixed_modes]
            else:
                self.modes_vector = [
                    self.modes[x] for x in self.problem.tasks_list_non_dummy
                ]
                self.modes_vector_from0 = [x - 1 for x in self.modes_vector]
        if self.modes_vector is None and self.modes_vector_from0 is not None:
            self.modes_vector = [x + 1 for x in self.modes_vector_from0]
        if self.modes_vector_from0 is None:
            self.modes_vector_from0 = [x - 1 for x in self.modes_vector]
        if self.priority_list_task is None:
            if self.schedule is None:
                self.priority_list_task = self.problem.fixed_permutation
            else:
                sorted_task = [
                    self.problem.index_task_non_dummy[i]
                    for i in sorted(
                        self.schedule, key=lambda x: self.schedule[x]["start_time"]
                    )
                    if i in self.problem.index_task_non_dummy
                ]
                self.priority_list_task = sorted_task
        if self.priority_worker_per_task is None:
            if self.employee_usage is None:
                self.priority_worker_per_task = (
                    self.problem.fixed_priority_worker_per_task
                )
            else:
                workers = []
                for i in sorted(self.problem.tasks_list)[1:-1]:
                    w = []
                    if len(self.employee_usage.get(i, {})) > 0:
                        w = [w for w in self.employee_usage.get(i)]
                    w += [wi for wi in self.problem.employees if wi not in w]
                    workers += [w]
                self.priority_worker_per_task = workers
        self._schedule_to_recompute = self.schedule is None
        self.fast = fast
        if self._schedule_to_recompute:
            self.do_recompute(self.fast)

    @property
    def priority_worker_per_task_perm(self) -> list[int]:
        """Represent `priority_worker_per_task` as a big permutation."""
        return self.problem.convert_fixed_priority_worker_per_task_to_permutation(
            self.priority_worker_per_task
        )

    @priority_worker_per_task_perm.setter
    def priority_worker_per_task_perm(
        self, priority_worker_per_task_perm: list[int]
    ) -> None:
        self.priority_worker_per_task = (
            self.problem.convert_fixed_priority_worker_per_task_from_permutation(
                priority_worker_per_task_perm
            )
        )

    def do_recompute(self, fast=True):
        if not fast:
            (
                rcpsp_schedule,
                modes_extended,
                employee_usage,
                modes_dict,
            ) = sgs_multi_skill(solution=self)
            self.schedule = rcpsp_schedule
            self.modes = modes_dict
            self.employee_usage = employee_usage
            self._schedule_to_recompute = False
        else:
            #  check modes not out-of-bound
            if max(self.modes_vector_from0) >= self.problem.max_number_of_mode:
                rcpsp_schedule = None
                skills_usage = None
                unfeasible_non_renewable_resources = True
            else:
                self.employee_usage = {}
                (
                    rcpsp_schedule,
                    skills_usage,
                    unfeasible_non_renewable_resources,
                ) = self.problem.func_sgs(
                    permutation_task=permutation_do_to_permutation_sgs_fast(
                        rcpsp_problem=self.problem,
                        permutation_do=self.priority_list_task,
                    ),  # permutation_task=array(task)->task index
                    priority_worker_per_task=priority_worker_per_task_do_to_permutation_sgs_fast(
                        rcpsp_problem=self.problem,
                        priority_worker_per_task=self.priority_worker_per_task,
                    ),  # array(task, worker)
                    modes_array=np.array([0] + self.modes_vector_from0 + [0]),
                )
            self.update_infos_from_numba_output(
                rcpsp_schedule=rcpsp_schedule,
                skills_usage=skills_usage,
                unfeasible_non_renewable_resources=unfeasible_non_renewable_resources,
            )

    def run_sgs_partial(
        self,
        current_t,
        completed_tasks: dict[Hashable, TaskDetails],
        scheduled_tasks_start_times: dict[Hashable, TaskDetails],
        fast=True,
    ):
        if not fast:
            (
                rcpsp_schedule,
                modes_extended,
                employee_usage,
                modes_dict,
            ) = sgs_multi_skill_partial_schedule(
                solution=self,
                current_t=current_t,
                completed_tasks=completed_tasks,
                scheduled_tasks_start_times=scheduled_tasks_start_times,
            )
            self.schedule = rcpsp_schedule
            self.modes = modes_dict
            self.employee_usage = employee_usage
            self._schedule_to_recompute = False
        else:
            #  check modes not out-of-bound
            if max(self.modes_vector_from0) >= self.problem.max_number_of_mode:
                rcpsp_schedule = None
                skills_usage = None
                unfeasible_non_renewable_resources = True
            else:
                self.employee_usage = {}
                (
                    scheduled_task_indicator,
                    scheduled_tasks_start_times_vector,
                    scheduled_tasks_end_times_vector,
                    worker_used,
                ) = build_partial_vectors(
                    problem=self.problem,
                    completed_tasks=completed_tasks,
                    scheduled_tasks_start_times=scheduled_tasks_start_times,
                )
                (
                    rcpsp_schedule,
                    skills_usage,
                    unfeasible_non_renewable_resources,
                ) = self.problem.func_sgs_partial(
                    permutation_task=permutation_do_to_permutation_sgs_fast(
                        rcpsp_problem=self.problem,
                        permutation_do=self.priority_list_task,
                    ),
                    priority_worker_per_task=priority_worker_per_task_do_to_permutation_sgs_fast(
                        rcpsp_problem=self.problem,
                        priority_worker_per_task=self.priority_worker_per_task,
                    ),
                    modes_array=np.array([0] + self.modes_vector_from0 + [0]),
                    scheduled_task_indicator=scheduled_task_indicator,
                    scheduled_start_task_times=scheduled_tasks_start_times_vector,
                    scheduled_end_task_times=scheduled_tasks_end_times_vector,
                    worker_used=worker_used,
                    current_time=current_t,
                )
            self.update_infos_from_numba_output(
                rcpsp_schedule=rcpsp_schedule,
                skills_usage=skills_usage,
                unfeasible_non_renewable_resources=unfeasible_non_renewable_resources,
            )

    def update_infos_from_numba_output(
        self,
        rcpsp_schedule: dict[int, tuple[int, int]],
        skills_usage: dict[int, np.ndarray],
        unfeasible_non_renewable_resources,
    ):
        if unfeasible_non_renewable_resources:
            self.schedule = {
                t: {"start_time": TOO_BIG_TIME, "end_time": TOO_BIG_TIME}
                for t in self.problem.tasks_list
            }
            return
        self.schedule = {}
        for k in rcpsp_schedule:
            self.schedule[self.problem.tasks_list[k]] = {
                "start_time": rcpsp_schedule[k][0],
                "end_time": rcpsp_schedule[k][1],
            }
        for act_id in skills_usage:
            non_z = np.nonzero(skills_usage[act_id])
            for i, j in zip(non_z[0], non_z[1]):
                if self.problem.tasks_list[act_id] not in self.employee_usage:
                    self.employee_usage[self.problem.tasks_list[act_id]] = {}
                if (
                    self.problem.employees_list[i]
                    not in self.employee_usage[self.problem.tasks_list[act_id]]
                ):
                    self.employee_usage[self.problem.tasks_list[act_id]][
                        self.problem.employees_list[i]
                    ] = set()
                self.employee_usage[self.problem.tasks_list[act_id]][
                    self.problem.employees_list[i]
                ].add(self.problem.skills_list[j])
        self.modes = {
            self.problem.tasks_list_non_dummy[i]: self.modes_vector[i]
            for i in range(self.problem.n_jobs_non_dummy)
        }
        self.modes[self.problem.sink_task] = 1
        self.modes[self.problem.source_task] = 1
        self._schedule_to_recompute = False

    def copy(self):
        return VariantMultiskillRcpspSolution(
            problem=self.problem,
            priority_list_task=deepcopy(self.priority_list_task),
            modes_vector=deepcopy(self.modes_vector),
            priority_worker_per_task=deepcopy(self.priority_worker_per_task),
            modes=deepcopy(self.modes),
            schedule=deepcopy(self.schedule),
            employee_usage=deepcopy(self.employee_usage),
            fast=self.fast,
        )


class VariantPreemptiveMultiskillRcpspSolution(PreemptiveMultiskillRcpspSolution):
    problem: VariantMultiskillRcpspProblem

    def __init__(
        self,
        problem: Problem,
        modes_vector: Optional[list[int]] = None,
        modes_vector_from0: Optional[list[int]] = None,
        priority_list_task: Optional[list[int]] = None,
        priority_worker_per_task: Optional[list[list[Hashable]]] = None,
        priority_worker_per_task_perm: Optional[list[int]] = None,
        modes: dict[int, int] = None,
        schedule: dict[Hashable, dict[str, list[int]]] = None,
        employee_usage: dict[Hashable, list[dict[Hashable, set[str]]]] = None,
        fast: bool = True,
    ):  # {task: {employee: set(skills})}):
        super().__init__(problem, modes, schedule, employee_usage)
        self.priority_list_task = priority_list_task
        self.modes_vector = modes_vector
        self.modes_vector_from0 = modes_vector_from0
        self.priority_worker_per_task = priority_worker_per_task
        if priority_worker_per_task is None:
            # use priority_worker_per_task_perm only if not priority_worker_per_task set
            # as this is another representation of the same information
            self.priority_worker_per_task_perm = priority_worker_per_task_perm

        if self.modes_vector is None and self.modes_vector_from0 is None:
            self.modes_vector = self.problem.fixed_modes
            self.modes_vector_from0 = [x - 1 for x in self.problem.fixed_modes]
        if self.modes_vector is None and self.modes_vector_from0 is not None:
            self.modes_vector = [x + 1 for x in self.modes_vector_from0]
        if self.modes_vector_from0 is None:
            self.modes_vector_from0 = [x - 1 for x in self.modes_vector]
        if self.priority_list_task is None:
            self.priority_list_task = self.problem.fixed_permutation
        if self.priority_worker_per_task is None:
            self.priority_worker_per_task = self.problem.fixed_priority_worker_per_task
        self._schedule_to_recompute = True
        self.fast = fast
        if self.schedule is None:
            self.do_recompute(self.fast)

    @property
    def priority_worker_per_task_perm(self) -> list[int]:
        """Represent `priority_worker_per_task` as a big permutation."""
        return self.problem.convert_fixed_priority_worker_per_task_to_permutation(
            self.priority_worker_per_task
        )

    @priority_worker_per_task_perm.setter
    def priority_worker_per_task_perm(
        self, priority_worker_per_task_perm: list[int]
    ) -> None:
        self.priority_worker_per_task = (
            self.problem.convert_fixed_priority_worker_per_task_from_permutation(
                priority_worker_per_task_perm
            )
        )

    def do_recompute(self, fast=True):
        if not fast:
            (
                rcpsp_schedule,
                modes_extended,
                employee_usage,
                modes_dict,
            ) = sgs_multi_skill_preemptive(solution=self)
            self.schedule = rcpsp_schedule
            self.modes = modes_dict
            self.employee_usage = employee_usage
            self._schedule_to_recompute = False
        else:
            self.employee_usage = {}
            if max(self.modes_vector_from0) >= self.problem.max_number_of_mode:
                starts_dict = {}
                ends_dict = {}
                skills_usage = None
                unfeasible_non_renewable_resources = True
            else:
                (
                    starts_dict,
                    ends_dict,
                    skills_usage,
                    unfeasible_non_renewable_resources,
                ) = self.problem.func_sgs(
                    permutation_task=permutation_do_to_permutation_sgs_fast(
                        rcpsp_problem=self.problem,
                        permutation_do=self.priority_list_task,
                    ),
                    # permutation_task=array(task)->task index
                    priority_worker_per_task=priority_worker_per_task_do_to_permutation_sgs_fast(
                        rcpsp_problem=self.problem,
                        priority_worker_per_task=self.priority_worker_per_task,
                    ),
                    # array(task, worker)
                    modes_array=np.array([0] + self.modes_vector_from0 + [0]),
                )
            self.update_from_numba_output(
                starts_dict, ends_dict, skills_usage, unfeasible_non_renewable_resources
            )

    def update_from_numba_output(
        self,
        starts_dict: dict[int, np.ndarray],
        ends_dict: dict[int, np.ndarray],
        skills_usage: dict[int, np.ndarray],
        unfeasible_non_renewable_resources,
    ):
        if unfeasible_non_renewable_resources:
            self.schedule = {
                t: {"starts": [TOO_BIG_TIME], "ends": [TOO_BIG_TIME]}
                for t in self.problem.tasks_list
            }
            return
        self.schedule = {}
        for k in starts_dict:
            self.schedule[self.problem.tasks_list[k]] = {
                "starts": starts_dict[k],
                "ends": ends_dict[k],
            }
        for act_id in skills_usage:
            self.employee_usage[self.problem.tasks_list[act_id]] = [
                {}
                for k in range(
                    len(self.schedule[self.problem.tasks_list[act_id]]["starts"])
                )
            ]
            non_z = np.nonzero(skills_usage[act_id])
            for i, j, k in zip(non_z[0], non_z[1], non_z[2]):
                if (
                    self.problem.employees_list[j]
                    not in self.employee_usage[self.problem.tasks_list[act_id]][i]
                ):
                    self.employee_usage[self.problem.tasks_list[act_id]][i][
                        self.problem.employees_list[j]
                    ] = set()
                self.employee_usage[self.problem.tasks_list[act_id]][i][
                    self.problem.employees_list[j]
                ].add(self.problem.skills_list[k])
        self.modes = {
            self.problem.tasks_list_non_dummy[i]: self.modes_vector[i]
            for i in range(self.problem.n_jobs_non_dummy)
        }
        self.modes[self.problem.sink_task] = 1
        self.modes[self.problem.source_task] = 1
        self._schedule_to_recompute = False

    def run_sgs_partial(
        self,
        current_t,
        completed_tasks: dict[Hashable, TaskDetailsPreemptive],
        scheduled_tasks_start_times: dict[Hashable, TaskDetailsPreemptive],
        fast: bool = True,
    ):
        if not fast:
            (
                rcpsp_schedule,
                modes_extended,
                employee_usage,
                modes_dict,
            ) = sgs_multi_skill_preemptive_partial_schedule(
                solution=self,
                current_t=current_t,
                completed_tasks=completed_tasks,
                scheduled_tasks_start_times=scheduled_tasks_start_times,
            )
            self.schedule = rcpsp_schedule
            self.modes = modes_dict
            self.employee_usage = employee_usage
            self._schedule_to_recompute = False
        else:
            if max(self.modes_vector_from0) >= self.problem.max_number_of_mode:
                starts_dict = {}
                ends_dict = {}
                skills_usage = None
                unfeasible_non_renewable_resources = True
            else:
                (
                    scheduled_task_indicator,
                    scheduled_tasks_start_times_array,
                    scheduled_tasks_end_times_array,
                    nb_subparts,
                    worker_used,
                ) = build_partial_vectors_preemptive(
                    problem=self.problem,
                    completed_tasks=completed_tasks,
                    scheduled_tasks_start_times=scheduled_tasks_start_times,
                )
                (
                    starts_dict,
                    ends_dict,
                    skills_usage,
                    unfeasible_non_renewable_resources,
                ) = self.problem.func_sgs_partial(
                    permutation_task=permutation_do_to_permutation_sgs_fast(
                        rcpsp_problem=self.problem,
                        permutation_do=self.priority_list_task,
                    ),
                    priority_worker_per_task=priority_worker_per_task_do_to_permutation_sgs_fast(
                        rcpsp_problem=self.problem,
                        priority_worker_per_task=self.priority_worker_per_task,
                    ),
                    modes_array=np.array([0] + self.modes_vector_from0 + [0]),
                    scheduled_task_indicator=scheduled_task_indicator,
                    scheduled_start_task_times=scheduled_tasks_start_times_array,
                    scheduled_end_task_times=scheduled_tasks_end_times_array,
                    nb_subparts=nb_subparts,
                    worker_used=worker_used,
                    current_time=current_t,
                )
            self.update_from_numba_output(
                starts_dict, ends_dict, skills_usage, unfeasible_non_renewable_resources
            )

    def copy(self):
        return VariantPreemptiveMultiskillRcpspSolution(
            problem=self.problem,
            priority_list_task=deepcopy(self.priority_list_task),
            modes_vector=deepcopy(self.modes_vector),
            priority_worker_per_task=deepcopy(self.priority_worker_per_task),
            modes=deepcopy(self.modes),
            schedule=deepcopy(self.schedule),
            employee_usage=deepcopy(self.employee_usage),
            fast=self.fast,
        )


def schedule_solution_preemptive_to_variant(
    solution: PreemptiveMultiskillRcpspSolution,
):
    s: PreemptiveMultiskillRcpspSolution = solution
    priority_list_task = sorted(s.schedule, key=lambda x: s.get_start_time(x))
    priority_list_task.remove(s.problem.source_task)
    priority_list_task.remove(s.problem.sink_task)
    workers = []
    for i in s.problem.tasks_list_non_dummy:
        w = []
        if len(s.employee_usage.get(i, [{}])[0]) > 0:
            w = [w for w in s.employee_usage.get(i, [{}])[0]]
        w += [wi for wi in s.problem.employees if wi not in w]
        workers += [w]
    solution = VariantPreemptiveMultiskillRcpspSolution(
        problem=s.problem,
        priority_list_task=[
            s.problem.index_task_non_dummy[p] for p in priority_list_task
        ],
        priority_worker_per_task=workers,
        modes_vector=[s.modes[i] for i in s.problem.tasks_list_non_dummy],
    )
    return solution


def sgs_multi_skill(solution: VariantMultiskillRcpspSolution):
    problem: MultiskillRcpspProblem = solution.problem
    activity_end_times = {}
    unfeasible_non_renewable_resources = False
    unfeasible_in_horizon = False
    horizon = problem.horizon
    resource_avail_in_time = {}
    for res in problem.resources_set:
        resource_avail_in_time[res] = np.array(
            problem.resources_availability[res][: horizon + 1]
        )
    worker_avail_in_time = {}
    for i in problem.employees:
        worker_avail_in_time[i] = np.array(
            problem.employees[i].calendar_employee[: horizon + 1], dtype=bool
        )
    minimum_starting_time = {}
    for act in problem.tasks_list:
        minimum_starting_time[act] = 0
        if problem.do_special_constraints:
            if act in problem.special_constraints.start_times_window:
                minimum_starting_time[act] = (
                    problem.special_constraints.start_times_window[act][0]
                    if problem.special_constraints.start_times_window[act][0]
                    is not None
                    else 0
                )
    perm_extended = [
        problem.tasks_list_non_dummy[x] for x in solution.priority_list_task
    ]

    perm_extended.insert(0, problem.source_task)
    perm_extended.append(problem.sink_task)

    modes_dict = problem.build_mode_dict(solution.modes_vector)
    employee_usage = {}
    scheduled = set()
    unfeasible_skills = False
    while (
        len(perm_extended) > 0
        and not unfeasible_non_renewable_resources
        and not unfeasible_in_horizon
    ):
        act_id = None
        for id_successor in perm_extended:
            respected = True
            for pred in problem.predecessors.get(id_successor, set()):
                if pred not in scheduled:
                    respected = False
                    break
            if respected:
                act_id = id_successor
                break
        current_min_time = minimum_starting_time[act_id]
        valid = False
        while not valid:
            valid = True
            mode = modes_dict[act_id]
            range_time = range(
                current_min_time,
                current_min_time + problem.mode_details[act_id][mode]["duration"],
            )
            if (
                current_min_time + problem.mode_details[act_id][mode]["duration"]
                >= problem.horizon
            ):
                unfeasible_in_horizon = True
                break
            for t in range_time:
                for res in resource_avail_in_time.keys():
                    if t < horizon:
                        if resource_avail_in_time[res][t] < problem.mode_details[
                            act_id
                        ][modes_dict[act_id]].get(res, 0):
                            valid = False
                            break
                    else:
                        unfeasible_non_renewable_resources = True
                        valid = False
                        break
                if not valid:
                    break
            if valid:
                required_skills = {
                    s: problem.mode_details[act_id][mode][s]
                    for s in problem.mode_details[act_id][mode]
                    if s in problem.skills_set
                    and problem.mode_details[act_id][mode][s] > 0
                }
                worker_ids = None
                if len(required_skills) > 0:
                    worker_ids = [
                        worker
                        for worker in worker_avail_in_time
                        if all(worker_avail_in_time[worker][t] for t in range_time)
                        if any(
                            s in problem.employees[worker].dict_skill
                            and problem.employees[worker].dict_skill[s].skill_value > 0
                            for s in required_skills
                        )
                    ]
                    if problem.one_unit_per_task_max:
                        good = False
                        ws = []
                        for worker in worker_ids:
                            if any(
                                problem.employees[worker].dict_skill[s].skill_value
                                < required_skills[s]
                                for s in required_skills
                            ):
                                continue
                            else:
                                good = True
                                ws += [worker]
                                break
                        valid = good
                        if good:
                            worker_ids = ws
                    else:
                        if not all(
                            sum(
                                [
                                    problem.employees[worker].dict_skill[s].skill_value
                                    for worker in worker_ids
                                    if s in problem.employees[worker].dict_skill
                                ]
                            )
                            >= required_skills[s]
                            for s in required_skills
                        ):
                            valid = False
            if not valid:
                current_min_time += 1
            if current_min_time > horizon:
                unfeasible_in_horizon = True
                break
        if not unfeasible_non_renewable_resources and not unfeasible_in_horizon:
            end_t = (
                current_min_time
                + problem.mode_details[act_id][modes_dict[act_id]]["duration"]
                - 1
            )
            for res in resource_avail_in_time.keys():
                resource_avail_in_time[res][current_min_time : end_t + 1] -= (
                    problem.mode_details[act_id][modes_dict[act_id]].get(res, 0)
                )
                if res in problem.non_renewable_resources:
                    resource_avail_in_time[res][end_t + 1 :] -= problem.mode_details[
                        act_id
                    ][modes_dict[act_id]].get(res, 0)
                    if resource_avail_in_time[res][-1] < 0:
                        unfeasible_non_renewable_resources = True
            if worker_ids is not None:
                priority_list_this_task = solution.priority_worker_per_task[
                    problem.index_task_non_dummy[act_id]
                ]
                worker_used = []
                current_skills = {s: 0.0 for s in required_skills}
                skills_fulfilled = False
                for w in priority_list_this_task:
                    if w in worker_ids and any(
                        problem.employees[w]
                        .dict_skill.get(s, SkillDetail(0, 0, 0))
                        .skill_value
                        > 0
                        for s in required_skills
                    ):
                        worker_used += [w]
                        for s in problem.employees[w].dict_skill:
                            if s in current_skills:
                                current_skills[s] += (
                                    problem.employees[w].dict_skill[s].skill_value
                                )
                                if act_id not in employee_usage:
                                    employee_usage[act_id] = {}
                                if w not in employee_usage[act_id]:
                                    employee_usage[act_id][w] = set()
                                employee_usage[act_id][w].add(s)
                        worker_avail_in_time[w][
                            current_min_time : current_min_time
                            + problem.mode_details[act_id][modes_dict[act_id]][
                                "duration"
                            ]
                        ] = False
                    if all(
                        current_skills[s] >= required_skills[s] for s in required_skills
                    ):
                        skills_fulfilled = True
                        break
                if not skills_fulfilled:
                    unfeasible_skills = True
                    logger.warning(
                        "You probably didnt give the right worker named in priority_worker_per_task"
                    )
                    break
            if unfeasible_skills:
                break
            activity_end_times[act_id] = (
                current_min_time
                + problem.mode_details[act_id][modes_dict[act_id]]["duration"]
            )
            perm_extended.remove(act_id)
            scheduled.add(act_id)
            for s in problem.successors[act_id]:
                minimum_starting_time[s] = max(
                    minimum_starting_time[s], activity_end_times[act_id]
                )
        worker_ids = None
    rcpsp_schedule = {}
    for act_id in activity_end_times:
        rcpsp_schedule[act_id] = {}
        rcpsp_schedule[act_id]["start_time"] = (
            activity_end_times[act_id]
            - problem.mode_details[act_id][modes_dict[act_id]]["duration"]
        )
        rcpsp_schedule[act_id]["end_time"] = activity_end_times[act_id]
    if unfeasible_non_renewable_resources or unfeasible_in_horizon or unfeasible_skills:
        last_act_id: Task = max(problem.successors.keys())
        rcpsp_schedule[last_act_id] = {
            "start_time": TOO_BIG_TIME,
            "end_time": TOO_BIG_TIME,
        }
    return rcpsp_schedule, [], employee_usage, modes_dict


def sgs_multi_skill_preemptive(solution: VariantPreemptiveMultiskillRcpspSolution):
    problem: MultiskillRcpspProblem = solution.problem
    activity_end_times = {}
    unfeasible_non_renewable_resources = False
    unfeasible_in_horizon = False
    horizon = problem.horizon
    resource_avail_in_time = {}
    for res in problem.resources_set:
        resource_avail_in_time[res] = np.array(
            problem.resources_availability[res][: horizon + 1]
        )
    worker_avail_in_time = {}
    for i in problem.employees:
        worker_avail_in_time[i] = np.array(
            problem.employees[i].calendar_employee[: horizon + 1], dtype=bool
        )
    minimum_starting_time = {}
    for act in problem.tasks_list:
        minimum_starting_time[act] = 0
        if problem.do_special_constraints:
            if act in problem.special_constraints.start_times_window:
                minimum_starting_time[act] = (
                    problem.special_constraints.start_times_window[act][0]
                    if problem.special_constraints.start_times_window[act][0]
                    is not None
                    else 0
                )
    perm_extended = [
        problem.tasks_list_non_dummy[x] for x in solution.priority_list_task
    ]
    perm_extended.insert(0, problem.source_task)
    perm_extended.append(problem.sink_task)
    modes_dict = problem.build_mode_dict(solution.modes_vector)
    employee_usage = {}
    scheduled = set()
    unfeasible_skills = False
    expected_durations_task = {
        k: problem.mode_details[k][modes_dict[k]]["duration"] for k in modes_dict
    }

    def find_workers(required_skills, task, current_min_time):
        valid = True
        if len(required_skills) > 0:
            worker_ids = [
                worker
                for worker in solution.priority_worker_per_task[
                    problem.index_task_non_dummy[task]
                ]
                if worker_avail_in_time[worker][current_min_time]
                if any(
                    s in problem.employees[worker].dict_skill
                    and problem.employees[worker].dict_skill[s].skill_value > 0
                    for s in required_skills
                )
            ]
            if problem.one_unit_per_task_max:
                good = False
                ws = []
                for worker in worker_ids:
                    if any(
                        s not in problem.employees[worker].dict_skill
                        for s in required_skills
                    ) or any(
                        problem.employees[worker].dict_skill[s].skill_value
                        < required_skills[s]
                        for s in required_skills
                    ):
                        continue
                    else:
                        good = True
                        ws += [worker]
                        break
                valid = good
                if good:
                    worker_ids = ws
            else:
                if not all(
                    sum(
                        [
                            problem.employees[worker].dict_skill[s].skill_value
                            for worker in worker_ids
                        ]
                    )
                    >= required_skills[s]
                    for s in required_skills
                ):
                    valid = False
            if valid:
                priority_list_this_task = solution.priority_worker_per_task[
                    problem.index_task_non_dummy[task]
                ]
                worker_used = []
                current_skills = {s: 0.0 for s in required_skills}
                skills_fulfilled = False
                for w in priority_list_this_task:
                    if w in worker_ids:
                        worker_used += [w]
                        for s in problem.employees[w].dict_skill:
                            if s in current_skills:
                                current_skills[s] += (
                                    problem.employees[w].dict_skill[s].skill_value
                                )
                        if all(
                            current_skills[s] >= required_skills[s]
                            for s in required_skills
                        ):
                            skills_fulfilled = True
                            break
                return valid, skills_fulfilled, worker_used
            else:
                return valid, False, []
        return True, True, []

    schedules = {}
    while (
        len(perm_extended) > 0
        and not unfeasible_non_renewable_resources
        and not unfeasible_in_horizon
    ):
        act_id = None
        for id_successor in perm_extended:
            respected = True
            for pred in problem.predecessors.get(id_successor, set()):
                if pred not in scheduled:
                    respected = False
                    break
            if respected:
                act_id = id_successor
                break
        current_min_time = minimum_starting_time[act_id]
        valid = False
        cur_duration = 0
        starts = []
        ends = []
        workers = []
        mode = modes_dict[act_id]
        required_skills = {
            s: problem.mode_details[act_id][mode][s]
            for s in problem.mode_details[act_id][mode]
            if s in problem.skills_set and problem.mode_details[act_id][mode][s] > 0
        }
        while not valid:
            valid = True
            reached_t = None
            if expected_durations_task[act_id] == 0:
                starts += [current_min_time]
                ends += [current_min_time]
                workers += [[]]
                cur_duration += ends[-1] - starts[-1]
            else:
                reached_end = True
                for t in range(
                    current_min_time,
                    current_min_time + expected_durations_task[act_id] - cur_duration,
                ):
                    if t == current_min_time:
                        valid, skills_fulfilled, worker_used = find_workers(
                            required_skills=required_skills,
                            task=act_id,
                            current_min_time=current_min_time,
                        )
                        if not valid or not skills_fulfilled:
                            reached_end = False
                            break
                    if t >= horizon:
                        reached_end = False
                        unfeasible_non_renewable_resources = True
                        break
                    if any(
                        resource_avail_in_time[res][t]
                        < problem.mode_details[act_id][modes_dict[act_id]].get(res, 0)
                        for res in problem.resources_list
                    ):
                        reached_end = False
                        break
                    else:
                        if any(not worker_avail_in_time[w][t] for w in worker_used):
                            reached_end = False
                            break
                        else:
                            reached_t = t
                if reached_t is not None:
                    starts += [current_min_time]
                    ends += [reached_t + 1]
                    workers += [worker_used]
                    cur_duration += ends[-1] - starts[-1]
            valid = cur_duration == expected_durations_task[act_id]
            if not valid:
                current_min_time = next(
                    t
                    for t in range(
                        reached_t + 2
                        if reached_t is not None
                        else current_min_time + 1,
                        horizon,
                    )
                    if all(
                        resource_avail_in_time[res][t]
                        >= problem.mode_details[act_id][modes_dict[act_id]].get(res, 0)
                        for res in problem.resources_list
                    )
                )
            if current_min_time > horizon:
                unfeasible_in_horizon = True
                break
        if not unfeasible_non_renewable_resources and not unfeasible_in_horizon:
            end_t = ends[-1]
            for s, e, ws, j in zip(starts, ends, workers, range(len(starts))):
                for res in resource_avail_in_time.keys():
                    resource_avail_in_time[res][s:e] -= problem.mode_details[act_id][
                        modes_dict[act_id]
                    ].get(res, 0)
                    if res in problem.non_renewable_resources and e == end_t:
                        resource_avail_in_time[res][end_t + 1 :] -= (
                            problem.mode_details[act_id][modes_dict[act_id]].get(res, 0)
                        )
                        if resource_avail_in_time[res][-1] < 0:
                            unfeasible_non_renewable_resources = True
                current_skills = {skill: 0.0 for skill in required_skills}
                for w in ws:
                    for skill in problem.employees[w].dict_skill:
                        if skill in current_skills:
                            current_skills[skill] += (
                                problem.employees[w].dict_skill[skill].skill_value
                            )
                            if act_id not in employee_usage:
                                employee_usage[act_id] = [
                                    {} for k in range(len(starts))
                                ]
                            if w not in employee_usage[act_id][j]:
                                employee_usage[act_id][j][w] = set()
                            employee_usage[act_id][j][w].add(skill)
                            worker_avail_in_time[w][s:e] = False
                    if all(
                        current_skills[skill] >= required_skills[skill]
                        for skill in required_skills
                    ):
                        skills_fulfilled = True
                        break
            activity_end_times[act_id] = ends[-1]
            schedules[act_id] = {"starts": starts, "ends": ends}
            perm_extended.remove(act_id)
            scheduled.add(act_id)
            for s in problem.successors[act_id]:
                minimum_starting_time[s] = max(
                    minimum_starting_time[s], activity_end_times[act_id]
                )
    rcpsp_schedule = schedules
    if unfeasible_non_renewable_resources or unfeasible_in_horizon or unfeasible_skills:
        rcpsp_schedule_feasible = False
        last_act_id: Task = max(problem.successors.keys())
        rcpsp_schedule[last_act_id] = {
            "starts": [TOO_BIG_TIME],
            "ends": [TOO_BIG_TIME],
        }
    else:
        rcpsp_schedule_feasible = True
    return rcpsp_schedule, [], employee_usage, modes_dict


def sgs_multi_skill_preemptive_partial_schedule(
    solution: VariantPreemptiveMultiskillRcpspSolution,
    current_t,
    completed_tasks: dict[Hashable, TaskDetailsPreemptive],
    scheduled_tasks_start_times: dict[Hashable, TaskDetailsPreemptive],
):
    problem: MultiskillRcpspProblem = solution.problem
    activity_end_times = {}
    unfeasible_non_renewable_resources = False
    unfeasible_in_horizon = False
    horizon = problem.horizon
    resource_avail_in_time = {}
    for res in problem.resources_set:
        resource_avail_in_time[res] = np.array(
            problem.resources_availability[res][: horizon + 1]
        )
    worker_avail_in_time = {}
    for i in problem.employees:
        worker_avail_in_time[i] = np.array(
            problem.employees[i].calendar_employee[: horizon + 1], dtype=bool
        )
    minimum_starting_time = {}
    for act in problem.tasks_list:
        minimum_starting_time[act] = current_t
        if problem.do_special_constraints:
            if act in problem.special_constraints.start_times_window:
                minimum_starting_time[act] = (
                    max(
                        problem.special_constraints.start_times_window[act][0],
                        current_t,
                    )
                    if problem.special_constraints.start_times_window[act][0]
                    is not None
                    else current_t
                )
    perm_extended = [
        problem.tasks_list_non_dummy[x] for x in solution.priority_list_task
    ]
    perm_extended.insert(0, problem.source_task)
    perm_extended.append(problem.sink_task)
    modes_dict = problem.build_mode_dict(solution.modes_vector)
    employee_usage = {}
    scheduled = set()
    unfeasible_skills = False
    expected_durations_task = {
        k: problem.mode_details[k][modes_dict[k]]["duration"] for k in modes_dict
    }
    schedules = {}

    for c in completed_tasks:
        start_time = completed_tasks[c].starts
        end_time = completed_tasks[c].ends
        workers = completed_tasks[c].resource_units_used
        employee_usage[c] = [{} for k in range(len(start_time))]
        for s, e, ws, j in zip(start_time, end_time, workers, range(len(start_time))):
            for res in resource_avail_in_time.keys():
                resource_avail_in_time[res][s:e] -= problem.mode_details[c][
                    modes_dict[c]
                ].get(res, 0)
                if res in problem.non_renewable_resources and e == end_time[-1]:
                    resource_avail_in_time[res][end_time[-1] + 1 :] -= (
                        problem.mode_details[c][modes_dict[c]].get(res, 0)
                    )
                    if resource_avail_in_time[res][-1] < 0:
                        unfeasible_non_renewable_resources = True
            for unit in ws:
                worker_avail_in_time[unit][s:e] = False
            if len(ws) > 0:
                for unit in ws:
                    employee_usage[c][j][unit] = set(
                        problem.employees[unit].dict_skill.keys()
                    ).intersection(
                        set(
                            [
                                s
                                for s in problem.skills_set
                                if problem.mode_details[c][modes_dict[c]].get(s, 0) > 0
                            ]
                        )
                    )
        scheduled.add(c)
        perm_extended.remove(c)
        schedules[c] = {"starts": start_time, "ends": end_time}
        for succ in problem.successors.get(c, set()):
            minimum_starting_time[succ] = max(minimum_starting_time[succ], end_time[-1])
    for c in scheduled_tasks_start_times:
        start_time = scheduled_tasks_start_times[c].starts
        end_time = scheduled_tasks_start_times[c].ends
        workers = scheduled_tasks_start_times[c].resource_units_used
        employee_usage[c] = [{} for k in range(len(start_time))]
        for s, e, ws, j in zip(start_time, end_time, workers, range(len(start_time))):
            for res in resource_avail_in_time.keys():
                resource_avail_in_time[res][s:e] -= problem.mode_details[c][
                    modes_dict[c]
                ].get(res, 0)
                if res in problem.non_renewable_resources and e == end_time[-1]:
                    resource_avail_in_time[res][end_time[-1] + 1 :] -= (
                        problem.mode_details[c][modes_dict[c]].get(res, 0)
                    )
                    if resource_avail_in_time[res][-1] < 0:
                        unfeasible_non_renewable_resources = True
            for unit in ws:
                worker_avail_in_time[unit][s:e] = False
            if len(ws) > 0:
                for unit in ws:
                    employee_usage[c][j][unit] = set(
                        problem.employees[unit].dict_skill.keys()
                    ).intersection(
                        set(
                            [
                                s
                                for s in problem.skills_set
                                if problem.mode_details[c][modes_dict[c]].get(s, 0) > 0
                            ]
                        )
                    )

        scheduled.add(c)
        perm_extended.remove(c)
        schedules[c] = {"starts": start_time, "ends": end_time}
        for succ in problem.successors.get(c, set()):
            minimum_starting_time[succ] = max(minimum_starting_time[succ], end_time[-1])

    def find_workers(required_skills, task, current_min_time):
        valid = True
        if len(required_skills) > 0:
            worker_ids = [
                worker
                for worker in worker_avail_in_time
                if worker_avail_in_time[worker][current_min_time]
            ]
            if problem.one_unit_per_task_max:
                good = False
                ws = []
                for worker in worker_ids:
                    if any(
                        s not in problem.employees[worker].dict_skill
                        for s in required_skills
                    ) or any(
                        problem.employees[worker].dict_skill[s].skill_value
                        < required_skills[s]
                        for s in required_skills
                    ):
                        continue
                    else:
                        good = True
                        ws += [worker]
                        break
                valid = good
                if good:
                    worker_ids = ws
            else:
                if not all(
                    sum(
                        [
                            problem.employees[worker].dict_skill[s].skill_value
                            for worker in worker_ids
                            if s in problem.employees[worker].dict_skill
                        ]
                    )
                    >= required_skills[s]
                    for s in required_skills
                ):
                    valid = False
            if valid:
                priority_list_this_task = solution.priority_worker_per_task[
                    problem.index_task_non_dummy[task]
                ]
                worker_used = []
                current_skills = {s: 0.0 for s in required_skills}
                skills_fulfilled = False
                for w in priority_list_this_task:
                    if w in worker_ids:
                        worker_used += [w]
                        for s in problem.employees[w].dict_skill:
                            if s in current_skills:
                                current_skills[s] += (
                                    problem.employees[w].dict_skill[s].skill_value
                                )
                        if all(
                            current_skills[s] >= required_skills[s]
                            for s in required_skills
                        ):
                            skills_fulfilled = True
                            break
                return valid, skills_fulfilled, worker_used
            else:
                return valid, False, []
        return True, True, []

    while (
        len(perm_extended) > 0
        and not unfeasible_non_renewable_resources
        and not unfeasible_in_horizon
    ):
        act_id = None
        for id_successor in perm_extended:
            respected = True
            for pred in problem.predecessors.get(id_successor, set()):
                if pred not in scheduled:
                    respected = False
                    break
            if respected:
                act_id = id_successor
                break
        current_min_time = minimum_starting_time[act_id]
        valid = False
        cur_duration = 0
        starts = []
        ends = []
        workers = []
        mode = modes_dict[act_id]
        required_skills = {
            s: problem.mode_details[act_id][mode][s]
            for s in problem.mode_details[act_id][mode]
            if s in problem.skills_set and problem.mode_details[act_id][mode][s] > 0
        }
        while not valid:
            valid = True
            reached_t = None
            if expected_durations_task[act_id] == 0:
                starts += [current_min_time]
                ends += [current_min_time]
                workers += [[]]
                cur_duration += ends[-1] - starts[-1]
            else:
                reached_end = True
                for t in range(
                    current_min_time,
                    current_min_time + expected_durations_task[act_id] - cur_duration,
                ):
                    if t == current_min_time:
                        valid, skills_fulfilled, worker_used = find_workers(
                            required_skills=required_skills,
                            task=act_id,
                            current_min_time=current_min_time,
                        )
                        if not valid or not skills_fulfilled:
                            reached_end = False
                            break
                    if t >= horizon:
                        reached_end = False
                        unfeasible_non_renewable_resources = True
                        break
                    if any(
                        resource_avail_in_time[res][t]
                        < problem.mode_details[act_id][modes_dict[act_id]].get(res, 0)
                        for res in problem.resources_list
                    ):
                        reached_end = False
                        break
                    else:
                        if any(not worker_avail_in_time[w][t] for w in worker_used):
                            reached_end = False
                            break
                        else:
                            reached_t = t
                if reached_t is not None:
                    starts += [current_min_time]
                    ends += [reached_t + 1]
                    workers += [worker_used]
                    cur_duration += ends[-1] - starts[-1]
            valid = cur_duration == expected_durations_task[act_id]
            if not valid:
                current_min_time = next(
                    t
                    for t in range(
                        reached_t + 2
                        if reached_t is not None
                        else current_min_time + 1,
                        horizon,
                    )
                    if all(
                        resource_avail_in_time[res][t]
                        >= problem.mode_details[act_id][modes_dict[act_id]].get(res, 0)
                        for res in problem.resources_list
                    )
                )
            if current_min_time > horizon:
                unfeasible_in_horizon = True
                break
        if not unfeasible_non_renewable_resources and not unfeasible_in_horizon:
            end_t = ends[-1]
            for s, e, ws, j in zip(starts, ends, workers, range(len(starts))):
                for res in resource_avail_in_time.keys():
                    resource_avail_in_time[res][s:e] -= problem.mode_details[act_id][
                        modes_dict[act_id]
                    ].get(res, 0)
                    if res in problem.non_renewable_resources and e == end_t:
                        resource_avail_in_time[res][end_t + 1 :] -= (
                            problem.mode_details[act_id][modes_dict[act_id]].get(res, 0)
                        )
                        if resource_avail_in_time[res][-1] < 0:
                            unfeasible_non_renewable_resources = True
                current_skills = {skill: 0.0 for skill in required_skills}
                for w in ws:
                    for skill in problem.employees[w].dict_skill:
                        if skill in current_skills:
                            current_skills[skill] += (
                                problem.employees[w].dict_skill[skill].skill_value
                            )
                            if act_id not in employee_usage:
                                employee_usage[act_id] = [
                                    {} for k in range(len(starts))
                                ]
                            if w not in employee_usage[act_id][j]:
                                employee_usage[act_id][j][w] = set()
                            employee_usage[act_id][j][w].add(skill)
                            worker_avail_in_time[w][s:e] = False
                    if all(
                        current_skills[skill] >= required_skills[skill]
                        for skill in required_skills
                    ):
                        skills_fulfilled = True
                        break
            activity_end_times[act_id] = ends[-1]
            schedules[act_id] = {"starts": starts, "ends": ends}
            perm_extended.remove(act_id)
            scheduled.add(act_id)
            for s in problem.successors[act_id]:
                minimum_starting_time[s] = max(
                    minimum_starting_time[s], activity_end_times[act_id]
                )
        worker_ids = None
    rcpsp_schedule = schedules
    if unfeasible_non_renewable_resources or unfeasible_in_horizon or unfeasible_skills:
        rcpsp_schedule_feasible = False
        last_act_id: Task = max(problem.successors.keys())
        rcpsp_schedule[last_act_id] = {
            "starts": [TOO_BIG_TIME],
            "ends": [TOO_BIG_TIME],
        }
    else:
        rcpsp_schedule_feasible = True
    return rcpsp_schedule, [], employee_usage, modes_dict


def sgs_multi_skill_partial_schedule(
    solution: VariantMultiskillRcpspSolution,
    current_t,
    completed_tasks: dict[Hashable, TaskDetails],
    scheduled_tasks_start_times: dict[Hashable, TaskDetails],
):
    problem: MultiskillRcpspProblem = solution.problem
    activity_end_times = {}
    unfeasible_non_renewable_resources = False
    unfeasible_in_horizon = False
    horizon = problem.horizon
    resource_avail_in_time = {}
    for res in problem.resources_set:
        resource_avail_in_time[res] = np.array(
            problem.resources_availability[res][: horizon + 1]
        )
    worker_avail_in_time = {}
    for i in problem.employees:
        worker_avail_in_time[i] = np.array(
            problem.employees[i].calendar_employee[: horizon + 1], dtype=bool
        )
    perm_extended = [
        problem.tasks_list_non_dummy[x] for x in solution.priority_list_task
    ]
    perm_extended.insert(0, problem.source_task)
    perm_extended.append(problem.sink_task)
    modes_dict = problem.build_mode_dict(solution.modes_vector)
    employee_usage = {}
    scheduled = set()
    minimum_starting_time = {}
    rcpsp_schedule = {}
    for act in problem.tasks_list:
        minimum_starting_time[act] = current_t
        if act in problem.special_constraints.start_times_window:
            minimum_starting_time[act] = (
                max(problem.special_constraints.start_times_window[act][0], current_t)
                if problem.special_constraints.start_times_window[act][0] is not None
                else current_t
            )

    for c in completed_tasks:
        start_time = completed_tasks[c].start
        end_time = completed_tasks[c].end
        for res in resource_avail_in_time.keys():
            resource_avail_in_time[res][start_time:end_time] -= problem.mode_details[c][
                modes_dict[c]
            ].get(res, 0)
            if res in problem.non_renewable_resources:
                resource_avail_in_time[res][end_time:] -= problem.mode_details[c][
                    modes_dict[c]
                ].get(res, 0)
                if resource_avail_in_time[res][-1] < 0:
                    unfeasible_non_renewable_resources = True
        for unit in completed_tasks[c].resource_units_used:
            worker_avail_in_time[unit][start_time:end_time] = False
        if len(completed_tasks[c].resource_units_used) > 0:
            employee_usage[c] = {}
            for unit in completed_tasks[c].resource_units_used:
                employee_usage[c][unit] = set(
                    problem.employees[unit].dict_skill.keys()
                ).intersection(
                    set(
                        [
                            s
                            for s in problem.skills_set
                            if problem.mode_details[c][modes_dict[c]].get(s, 0) > 0
                        ]
                    )
                )
        scheduled.add(c)
        perm_extended.remove(c)
        rcpsp_schedule[c] = {"start_time": start_time, "end_time": end_time}
        for succ in problem.successors.get(c, set()):
            minimum_starting_time[succ] = max(minimum_starting_time[succ], end_time)
    for c in scheduled_tasks_start_times:
        start_time = scheduled_tasks_start_times[c].start
        end_time = scheduled_tasks_start_times[c].end
        rcpsp_schedule[c] = {"start_time": start_time, "end_time": end_time}
        for res in resource_avail_in_time.keys():
            resource_avail_in_time[res][start_time:end_time] -= problem.mode_details[c][
                modes_dict[c]
            ].get(res, 0)
            if res in problem.non_renewable_resources:
                resource_avail_in_time[res][end_time:] -= problem.mode_details[c][
                    modes_dict[c]
                ].get(res, 0)
                if resource_avail_in_time[res][-1] < 0:
                    unfeasible_non_renewable_resources = True
        for unit in scheduled_tasks_start_times[c].resource_units_used:
            worker_avail_in_time[unit][start_time:end_time] = False
        if len(scheduled_tasks_start_times[c].resource_units_used) > 0:
            employee_usage[c] = {}
            for unit in scheduled_tasks_start_times[c].resource_units_used:
                employee_usage[c][unit] = set(
                    problem.employees[unit].dict_skill.keys()
                ).intersection(
                    set(
                        [
                            s
                            for s in problem.skills_set
                            if problem.mode_details[c][modes_dict[c]].get(s, 0) > 0
                        ]
                    )
                )
        scheduled.add(c)
        perm_extended.remove(c)
        minimum_starting_time[c] = start_time
        for succ in problem.successors.get(c, set()):
            minimum_starting_time[succ] = max(minimum_starting_time[succ], end_time)
    unfeasible_skills = False
    while (
        len(perm_extended) > 0
        and not unfeasible_non_renewable_resources
        and not unfeasible_in_horizon
    ):
        act_id = None
        for id_successor in perm_extended:
            respected = True
            for pred in problem.predecessors.get(id_successor, set()):
                if pred not in scheduled:
                    respected = False
                    break
            if respected:
                act_id = id_successor
                break
        current_min_time = minimum_starting_time[act_id]
        valid = False
        while not valid:
            valid = True
            mode = modes_dict[act_id]
            range_time = range(
                current_min_time,
                current_min_time + problem.mode_details[act_id][mode]["duration"],
            )
            if (
                current_min_time + problem.mode_details[act_id][mode]["duration"]
                >= problem.horizon
            ):
                unfeasible_in_horizon = True
                break
            for t in range_time:
                for res in resource_avail_in_time.keys():
                    if t < horizon:
                        if resource_avail_in_time[res][t] < problem.mode_details[
                            act_id
                        ][modes_dict[act_id]].get(res, 0):
                            valid = False
                            break
                    else:
                        unfeasible_non_renewable_resources = True
                        valid = False
                        break
                if not valid:
                    break
            if valid:
                required_skills = {
                    s: problem.mode_details[act_id][mode][s]
                    for s in problem.mode_details[act_id][mode]
                    if s in problem.skills_set
                    and problem.mode_details[act_id][mode][s] > 0
                }
                worker_ids = None
                if len(required_skills) > 0:
                    worker_ids = [
                        worker
                        for worker in worker_avail_in_time
                        if all(worker_avail_in_time[worker][t] for t in range_time)
                    ]
                    if problem.one_unit_per_task_max:
                        good = False
                        ws = []
                        for worker in worker_ids:
                            if any(
                                s not in problem.employees[worker].dict_skill
                                for s in required_skills
                            ) or any(
                                problem.employees[worker].dict_skill[s].skill_value
                                < required_skills[s]
                                for s in required_skills
                            ):
                                continue
                            else:
                                good = True
                                ws += [worker]
                                break
                        valid = good
                        if good:
                            worker_ids = ws
                    else:
                        if not all(
                            sum(
                                [
                                    problem.employees[worker].dict_skill[s].skill_value
                                    for worker in worker_ids
                                    if s in problem.employees[worker].dict_skill
                                ]
                            )
                            >= required_skills[s]
                            for s in required_skills
                        ):
                            valid = False
            if not valid:
                current_min_time += 1
            if current_min_time > horizon:
                unfeasible_in_horizon = True
                break
        if not unfeasible_non_renewable_resources and not unfeasible_in_horizon:
            end_t = (
                current_min_time
                + problem.mode_details[act_id][modes_dict[act_id]]["duration"]
                - 1
            )
            for res in resource_avail_in_time.keys():
                resource_avail_in_time[res][current_min_time : end_t + 1] -= (
                    problem.mode_details[act_id][modes_dict[act_id]].get(res, 0)
                )
                if res in problem.non_renewable_resources:
                    resource_avail_in_time[res][end_t + 1 :] -= problem.mode_details[
                        act_id
                    ][modes_dict[act_id]].get(res, 0)
                    if resource_avail_in_time[res][-1] < 0:
                        unfeasible_non_renewable_resources = True
            if worker_ids is not None:
                priority_list_this_task = solution.priority_worker_per_task[
                    problem.index_task_non_dummy[act_id]
                ]
                worker_used = []
                current_skills = {s: 0.0 for s in required_skills}
                skills_fulfilled = False
                for w in priority_list_this_task:
                    if w in worker_ids:
                        worker_used += [w]
                        for s in problem.employees[w].dict_skill:
                            if s in current_skills:
                                current_skills[s] += (
                                    problem.employees[w].dict_skill[s].skill_value
                                )
                                if act_id not in employee_usage:
                                    employee_usage[act_id] = {}
                                if w not in employee_usage[act_id]:
                                    employee_usage[act_id][w] = set()
                                employee_usage[act_id][w].add(s)
                        worker_avail_in_time[w][
                            current_min_time : current_min_time
                            + problem.mode_details[act_id][modes_dict[act_id]][
                                "duration"
                            ]
                        ] = False
                    if all(
                        current_skills[s] >= required_skills[s] for s in required_skills
                    ):
                        skills_fulfilled = True
                        break
                if not skills_fulfilled:
                    logger.warning(
                        "You probably didnt give the right worker named in priority_worker_per_task"
                    )
                    unfeasible_skills = True
                    break
            if unfeasible_skills:
                break
            activity_end_times[act_id] = (
                current_min_time
                + problem.mode_details[act_id][modes_dict[act_id]]["duration"]
            )
            perm_extended.remove(act_id)
            scheduled.add(act_id)
            for s in problem.successors[act_id]:
                minimum_starting_time[s] = max(
                    minimum_starting_time[s], activity_end_times[act_id]
                )
        worker_ids = None
    for act_id in activity_end_times:
        rcpsp_schedule[act_id] = {}
        rcpsp_schedule[act_id]["start_time"] = (
            activity_end_times[act_id]
            - problem.mode_details[act_id][modes_dict[act_id]]["duration"]
        )
        rcpsp_schedule[act_id]["end_time"] = activity_end_times[act_id]
    if unfeasible_non_renewable_resources or unfeasible_in_horizon or unfeasible_skills:
        rcpsp_schedule_feasible = False
        last_act_id: Task = max(problem.successors.keys())
        if last_act_id not in rcpsp_schedule.keys():
            rcpsp_schedule[last_act_id] = {
                "start_time": TOO_BIG_TIME,
                "end_time": TOO_BIG_TIME,
            }
    else:
        rcpsp_schedule_feasible = True
    return rcpsp_schedule, [], employee_usage, modes_dict


class SkillDetail:
    skill_value: int
    efficiency_ratio: float
    experience: float

    def __init__(self, skill_value: int, efficiency_ratio: float, experience: float):
        self.skill_value = skill_value
        self.efficiency_ratio = efficiency_ratio
        self.experience = experience

    def copy(self):
        return SkillDetail(
            skill_value=self.skill_value,
            efficiency_ratio=self.efficiency_ratio,
            experience=self.experience,
        )

    def __str__(self):
        return (
            "skill-value:"
            + str(self.skill_value)
            + " efficiency:"
            + str(self.efficiency_ratio)
            + " experience:"
            + str(self.experience)
        )


class Employee:
    dict_skill: dict[str, SkillDetail]
    calendar_employee: list[bool]

    def __init__(
        self,
        dict_skill: dict[str, SkillDetail],
        calendar_employee: list[bool],
        salary: float = 0.0,
    ):
        self.salary = salary
        self.dict_skill = dict_skill
        self.calendar_employee = calendar_employee

    def copy(self):
        return Employee(
            dict_skill={s: self.dict_skill[s].copy() for s in self.dict_skill},
            calendar_employee=list(self.calendar_employee),
        )

    def get_non_zero_skills(self):
        return [s for s in self.dict_skill if self.dict_skill[s].skill_value > 0]

    def to_json(self, with_calendar: bool = True):
        if with_calendar:
            return {
                "dict_skill": {
                    s: {
                        attr: getattr(self.dict_skill[s], attr)
                        for attr in ["skill_value", "efficiency_ratio", "experience"]
                    }
                    for s in self.dict_skill
                },
                "calendar_employee": list(self.calendar_employee),
            }
        else:
            return {
                "dict_skill": {
                    s: {
                        attr: getattr(self.dict_skill[s], attr)
                        for attr in ["skill_value", "efficiency_ratio", "experience"]
                    }
                    for s in self.dict_skill
                },
                "calendar_employee": [True],
            }

    def get_skill_level(self, s: str) -> int:
        return self.dict_skill.get(s, SkillDetail(0, 0, 0)).skill_value


def intersect(i1, i2):
    if i2[0] >= i1[1] or i1[0] >= i2[1]:
        return None
    else:
        s = max(i1[0], i2[0])
        e = min(i1[1], i2[1])
        return [s, e]


class MultiskillRcpspProblem(
    GenericSchedulingProblem[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        NoExclusionResource,
    ],
):
    sgs: ScheduleGenerationScheme
    skills_set: set[str]
    resources_set: set[str]
    non_renewable_resources: set[str]
    resources_availability: dict[str, list[int]]
    employees: dict[Hashable, Employee]
    n_jobs_non_dummy: int
    mode_details: dict[Hashable, dict[int, dict[str, int]]]
    successors: dict[Hashable, list[Hashable]]
    partial_preemption_data: dict[Hashable, dict[int, dict[str, bool]]]
    resource_blocking_data: list[tuple[list[Hashable], set[str]]]
    # List task 1, task 2, resource : resource should be blocked between start of task 1 and end of task 2
    # {task_id: {mode: {resource: is_releasable during preemption }
    strictly_disjunctive_subtasks: bool
    # only used in preemptive mode, specifies that tasks_subset of tasks should be strictly disjunctive or not (i.e (st1, end1), (st2, end2), in strictly disjunctive case, st2>end1+1)
    source_task: Task
    sink_task: Task

    def __init__(
        self,
        skills_set: set[str],
        resources_set: set[str],
        non_renewable_resources: set[str],
        resources_availability: dict[str, list[int]],
        employees: dict[UnaryResource, Employee],
        mode_details: dict[Task, dict[int, dict[str, int]]],
        successors: dict[Task, list[Task]],
        horizon: int,
        tasks_list: Optional[list[Task]] = None,
        employees_list: Optional[list[UnaryResource]] = None,
        sink_task: Optional[Task] = None,
        source_task: Optional[Task] = None,
        one_unit_per_task_max: bool = False,
        preemptive: bool = False,
        preemptive_indicator: dict[Task, bool] = None,
        special_constraints: Optional[SpecialConstraintsDescription] = None,
        partial_preemption_data: dict[Task, dict[int, dict[str, bool]]] = None,
        always_releasable_resources: set[str] = None,
        never_releasable_resources: set[str] = None,
        resource_blocking_data: list[tuple[list[Task], set[str]]] = None,
        strictly_disjunctive_subtasks: bool = True,
        only_one_skill_per_task: bool = False,
    ):
        self.only_one_skill_per_task = only_one_skill_per_task

        self.skills_set = skills_set
        self._skills_list = sorted(self.skills_set)

        self.resources_set = resources_set
        self.non_renewable_resources = non_renewable_resources
        self.resources_availability = resources_availability
        self.employees = employees
        self.mode_details = mode_details
        self.successors = successors

        self.n_jobs = len(self.mode_details)
        self.n_jobs_non_dummy = self.n_jobs - 2
        self.horizon = horizon
        self.nb_tasks = len(self.mode_details)
        if tasks_list is None:
            self._tasks_list = list(self.mode_details)
        else:
            assert set(tasks_list) == set(self.mode_details), (
                "tasks_list must contain same ids as mode_details"
            )
            self._tasks_list = tasks_list
        if employees_list is None:
            self.employees_list = list(self.employees)
        else:
            assert set(employees_list) == set(self.employees), (
                "employees_list must contain same ids as employees"
            )
            self.employees_list = employees_list
        self.index_task = {self.tasks_list[i]: i for i in range(self.n_jobs)}

        if source_task is None:
            self.source_task = min(
                self.tasks_list
            )  # tasks id should be comparable in this case
        else:
            self.source_task = source_task
        if sink_task is None:
            self.sink_task = max(
                self.tasks_list
            )  # tasks id should be comparable in this case
        else:
            self.sink_task = sink_task

        self.tasks_list_non_dummy = [
            t for t in self.tasks_list if t not in {self.source_task, self.sink_task}
        ]
        self.index_task_non_dummy = {
            self.tasks_list_non_dummy[i]: i for i in range(self.n_jobs_non_dummy)
        }
        self.one_unit_per_task_max = one_unit_per_task_max

        self.preemptive = preemptive
        self.preemptive_indicator = preemptive_indicator
        if self.preemptive_indicator is None:
            if self.preemptive:
                self.preemptive_indicator = {t: True for t in self.tasks_list}
            else:
                self.preemptive_indicator = {t: False for t in self.tasks_list}
        self.index_employee = {
            self.employees_list[i]: i for i in range(len(self.employees_list))
        }
        self.nb_employees = len(self.employees_list)
        if special_constraints is None:
            self.special_constraints = SpecialConstraintsDescription(
                skip_special_constraints=True
            )
        else:
            self.special_constraints = special_constraints
        self.partial_preemption_data = partial_preemption_data
        self.always_releasable_resources = always_releasable_resources
        self.never_releasable_resources = never_releasable_resources
        self.strictly_disjunctive_subtasks = strictly_disjunctive_subtasks
        if resource_blocking_data is None:
            self.resource_blocking_data = []
        else:
            self.resource_blocking_data = resource_blocking_data

        self.update_problem()

    def update_problem(self):
        """Method to call when some attributes have been modified.

        It recomputes what is needed (numba functions, calendars, ...)
        It take into account modifications of:
        - horizon
        - resource/employee calendars
        - duration/resource consumption/skill requirement for a given task, mode
        - special constraints
        - successors

        NB: special constraints may add precedence constraints. A new call to update_problem()
        with different special constraints will not roll back the updated precedence constraints.

        """
        self._max_skill_over_worker_to_recompute = True
        self.update_resource_sets()
        self.update_skills()
        self.create_employee_task_compatibility()
        self.update_calendars()
        self.update_special_constraints()
        self.update_task_bounds()
        self.update_functions()

    def update_resource_sets(self):
        assert self.resources_set == set(self.resources_availability), (
            "resources_set should match resources_availability keys."
        )
        self.resources_list = list(self.resources_set)
        self._non_renewable_resources_list = list(self.non_renewable_resources)
        if all(
            f is None
            for f in [
                self.partial_preemption_data,
                self.always_releasable_resources,
                self.never_releasable_resources,
            ]
        ):
            self.always_releasable_resources = self.resources_set
            self.never_releasable_resources = set()
            self.partial_preemption_data = {
                t: {
                    m: {r: True for r in self.resources_set}
                    for m in self.mode_details[t]
                }
                for t in self.mode_details
            }
        if (
            self.always_releasable_resources is not None
            and self.never_releasable_resources is not None
            and len(self.always_releasable_resources)
            + len(self.never_releasable_resources)
            == len(self.resources_set)
        ):
            if self.partial_preemption_data is None:
                self.partial_preemption_data = {
                    t: {
                        m: {
                            r: r in self.always_releasable_resources
                            for r in self.resources_set
                        }
                        for m in self.mode_details[t]
                    }
                    for t in self.mode_details
                }
        if (
            self.partial_preemption_data is not None
            and self.always_releasable_resources is None
            and self.never_releasable_resources is None
        ):
            self.always_releasable_resources = set()
            self.never_releasable_resources = set()
            for r in self.resources_set:
                if all(
                    self.partial_preemption_data[t][m].get(r, True)
                    for t in self.partial_preemption_data
                    for m in self.partial_preemption_data[t]
                ):
                    self.always_releasable_resources.add(r)

    def update_special_constraints(self):
        if self.special_constraints.skip_special_constraints:
            self.do_special_constraints = False
        else:
            self.do_special_constraints = True
        self.update_time_lags()
        self.update_precedence_constraints()
        self.graph = self.compute_graph()
        self.predecessors = self.graph.predecessors_dict

    def update_calendars(self):
        self.is_calendar = len(self.resources_availability) > 0
        self.max_resource_capacity = {
            r: max(self.resources_availability[r]) for r in self.resources_availability
        }
        # consolidate calendars -> list of size horizon
        self.resources_availability = {
            res: (
                # non-renewable: constant calendar with max capacity
                [calendar[0]] * self.horizon
                if res in self.non_renewable_resources
                # renewable: fill missing values with 0
                else list(calendar)[: self.horizon]
                + [0] * (self.horizon - len(calendar))
            )
            for res, calendar in self.resources_availability.items()
        }
        self.total_number_step_available = {
            employee: sum(self.employees[employee].calendar_employee[: self.horizon])
            for employee in self.employees
        }
        self.update_resource_availabilities()
        self.update_tasks_list()

    def update_resource_availabilities(self) -> None:
        super().update_resource_availabilities()
        self.get_resource_availabilities.cache_clear()

    def is_optional(self, task: Task) -> bool:
        return False

    def get_no_overlap(self) -> set[frozenset[Task]]:
        if self.do_special_constraints:
            return {
                frozenset(disjunctive_pair)
                for disjunctive_pair in self.special_constraints.disjunctive_tasks
            }
        else:
            return set()

    @property
    def tasks_list(self) -> list[Task]:
        return self._tasks_list

    def get_start_to_start_min_time_lags(self) -> list[tuple[Task, Task, int]]:
        timelags = list(self.special_constraints.start_to_start_min_time_lag)
        for task1, task2 in self.special_constraints.start_together:
            timelag = (task1, task2, 0)
            if timelag not in timelags:
                timelags.append(timelag)
        return timelags

    def get_start_to_start_max_time_lags(self) -> list[tuple[Task, Task, int]]:
        timelags = list(self.special_constraints.start_to_start_max_time_lag)
        for task1, task2 in self.special_constraints.start_together:
            timelag = (task1, task2, 0)
            if timelag not in timelags:
                timelags.append(timelag)
        return timelags

    def get_end_to_start_min_time_lags(self) -> list[tuple[Task, Task, int]]:
        timelags = list(self.special_constraints.start_after_end_plus_offset)
        for task1, task2 in self.special_constraints.start_at_end:
            timelag = (task1, task2, 0)
            if timelag not in timelags:
                timelags.append(timelag)
        return timelags

    def get_end_to_start_max_time_lags(self) -> list[tuple[Task, Task, int]]:
        return [
            (task1, task2, 0) for task1, task2 in self.special_constraints.start_at_end
        ]

    @property
    def skills_list(self) -> list[Skill]:
        return self._skills_list

    @property
    def non_skill_cumulative_resources_list(self) -> list[NonSkillCumulativeResource]:
        """List of cumulative resources that are not skills.

        NB: we consider also the lower bound on number of used employees as cumulative resource
        to get the corresponding calendar constraint.

        """
        return [
            res
            for res in self.resources_list
            if res not in self.non_renewable_resources
        ] + [NB_EMPLOYEES_LB]

    def get_unary_resource_skill_value(
        self, unary_resource: UnaryResource, skill: Skill
    ) -> int:
        try:
            return self.employees[unary_resource].dict_skill[skill].skill_value
        except KeyError:
            return 0

    @property
    def non_renewable_resources_list(self) -> list[NonRenewableResource]:
        return self._non_renewable_resources_list

    def get_non_renewable_resource_capacity(
        self, resource: NonRenewableResource
    ) -> int:
        return self.max_resource_capacity[resource]

    def get_non_renewable_resource_consumption(
        self, resource: NonRenewableResource, task: Task, mode: int
    ) -> int:
        return self.mode_details[task][mode].get(resource, 0)

    def get_cumulative_resource_consumption(
        self, resource: CumulativeResource, task: Task, mode: int
    ) -> int:
        """Get resource consumption of the task in the given mode

        NB: we consider also skills as cumulative resources.

        Args:
            resource:
            task:
            mode: not used for single mode problems

        Returns:
            the consumption for cumulative resources.

        Raises:
            ValueError: if resource consumption is depending on other variables than mode

        """
        if resource == NB_EMPLOYEES_LB:
            return self.compute_lower_bound_nb_employees_per_task_mode(
                task=task, mode=mode
            )
        elif self.is_cumulative_resource(resource):
            return self.mode_details[task][mode].get(resource, 0)
        else:
            raise ValueError(f"{resource} is not a cumulative resource of the problem.")

    @wrapt.lru_cache(maxsize=None)
    def get_resource_availabilities(
        self, resource: Resource
    ) -> list[tuple[int, int, int]]:
        if resource == NB_EMPLOYEES_LB:
            return convert_calendar_to_availability_intervals(
                calendar=merge_resources_calendars(
                    calendars=[
                        [int(present) for present in emp.calendar_employee]
                        for emp in self.employees.values()
                    ],
                    horizon=self.horizon,
                ),
                horizon=self.horizon,
            )
        elif resource in self.resources_availability:
            return convert_calendar_to_availability_intervals(
                calendar=self.resources_availability[resource], horizon=self.horizon
            )
        elif resource in self.skills_set:
            return self.compute_skill_availabilities(resource)
        elif resource in self.employees:
            return convert_calendar_to_availability_intervals(
                calendar=[
                    int(present)
                    for present in self.employees[resource].calendar_employee
                ],
                horizon=self.horizon,
            )
        else:
            raise ValueError(
                f"{resource} is neither an actual cumulative resource, nor a skill, nor an employee."
            )

    def get_task_mode_duration(self, task: Task, mode: int) -> int:
        return self.mode_details[task][mode]["duration"]

    def get_max_skill_over_worker(self) -> dict[str, int]:
        if self._max_skill_over_worker_to_recompute:
            self._max_skill_over_worker = {
                s: max(emp.get_skill_level(s) for emp in self.employees.values())
                for s in self.skills_set
            }
            self._max_skill_over_worker_to_recompute = False
        return self._max_skill_over_worker

    def compute_lower_bound_nb_employees_per_task_mode(
        self, task: Task, mode: int
    ) -> int:
        if len(self.skills_set) or len(self.employees_list) == 0:
            return 0
        max_skill_over_worker = self.get_max_skill_over_worker()
        return max(
            int(
                math.ceil(
                    self.mode_details[task][mode].get(s, 0) / max_skill_over_worker[s]
                )
            )
            for s in self.skills_set
        )

    def create_employee_task_compatibility(self) -> None:
        self.employees_per_skill: dict[str, set[UnaryResource]] = {
            s: {
                e
                for e in self.employees
                if s in self.employees[e].get_non_zero_skills()
            }
            for s in self.skills_set
        }
        self.compatibility_task_employee: dict[Task, dict[UnaryResource, bool]] = {}
        for task in self.tasks_list:
            self.compatibility_task_employee[task] = {}
            skills_of_task = self.get_skills_of_task(task)
            for employee in self.employees:
                if any(employee in self.employees_per_skill[s] for s in skills_of_task):
                    self.compatibility_task_employee[task][employee] = True
                else:
                    self.compatibility_task_employee[task][employee] = False

    def get_precedence_constraints(self) -> dict[Task, list[Task]]:
        return self.successors

    def get_last_tasks(self) -> list[Task]:
        return [self.sink_task]

    def get_task_modes(self, task: Task) -> set[int]:
        return set(self.mode_details[task])

    def get_makespan_upper_bound(self) -> int:
        return self.horizon

    @property
    def unary_resources_list(self) -> list[UnaryResource]:
        """Get available unary resources for allocation.

        Warning: This is inherited from `AllocationProblem`
        which is used here for the employees allocation.
        Thus "resource" means "employee" in that particular case.

        """
        return self.employees_list

    def is_compatible_task_unary_resource(
        self, task: Task, unary_resource: UnaryResource
    ) -> bool:
        return self.compatibility_task_employee[task][unary_resource]

    def get_task_start_or_end_lower_bound(
        self, task: Task, start_or_end: StartOrEnd
    ) -> int:
        lb: int | None = None
        if self.includes_special_constraint():
            # special constraints
            match start_or_end:
                case StartOrEnd.START:  # start
                    if (
                        self.special_constraints.start_times is not None
                        and task in self.special_constraints.start_times
                    ):
                        # lb = ub = forced start time
                        lb = self.special_constraints.start_times[task]
                    elif task in self.special_constraints.start_times_window:
                        # start window
                        lb, ub = self.special_constraints.start_times_window[task]

                case _:  # end
                    if (
                        self.special_constraints.end_times is not None
                        and task in self.special_constraints.end_times
                    ):
                        # lb = ub = forced end time
                        lb = self.special_constraints.end_times[task]
                    elif task in self.special_constraints.end_times_window:
                        # end window
                        lb, ub = self.special_constraints.end_times_window[task]
        if lb is not None:
            return lb
        else:
            return 0  # default lower bound

    def get_task_start_or_end_upper_bound(
        self, task: Task, start_or_end: StartOrEnd
    ) -> int:
        ub: int | None = None
        if self.includes_special_constraint():
            # special constraints
            match start_or_end:
                case StartOrEnd.START:  # start
                    if (
                        self.special_constraints.start_times is not None
                        and task in self.special_constraints.start_times
                    ):
                        # lb = ub = forced start time
                        ub = self.special_constraints.start_times[task]
                    elif task in self.special_constraints.start_times_window:
                        # start window
                        lb, ub = self.special_constraints.start_times_window[task]

                case _:  # end
                    if (
                        self.special_constraints.end_times is not None
                        and task in self.special_constraints.end_times
                    ):
                        # lb = ub = forced end time
                        ub = self.special_constraints.end_times[task]
                    elif task in self.special_constraints.end_times_window:
                        # end window
                        lb, ub = self.special_constraints.end_times_window[task]
        if ub is not None:
            return ub
        else:
            return self.get_makespan_upper_bound()  # default upper bound

    def get_resource_available(self, res, time):
        return self.resources_availability[res][time]

    def get_resource_names(self):
        return self.resources_list

    def is_preemptive(self):
        return self.preemptive

    def is_multiskill(self):
        return True

    def get_resource_availability_array(self, res):
        if self.is_varying_resource():
            return self.resources_availability[res]
        else:
            return self.resources_availability[res]

    def update_functions(self):
        self.func_sgs, self.func_sgs_partial = create_np_data_and_jit_functions(
            rcpsp_problem=self
        )

    def is_rcpsp_multimode(self):
        return self.is_multimode

    def is_varying_resource(self):
        return self.is_calendar

    def includes_special_constraint(self):
        return self.do_special_constraints

    def build_multimode_rcpsp_calendar_representative(self):
        # put skills as resource.
        if len(self.resources_list) == 0:
            skills_availability = {s: [0] * int(self.horizon) for s in self.skills_set}
        else:
            skills_availability = {
                s: [0] * len(self.resources_availability[self.resources_list[0]])
                for s in self.skills_set
            }
        for emp in self.employees:
            for j in range(len(self.employees[emp].calendar_employee)):
                if self.employees[emp].calendar_employee[
                    min(j, len(self.employees[emp].calendar_employee) - 1)
                ]:
                    for s in self.employees[emp].dict_skill:
                        skills_availability[s][
                            min(j, len(skills_availability[s]) - 1)
                        ] += self.employees[emp].dict_skill[s].skill_value
        res_availability = deepcopy(self.resources_availability)
        for s in skills_availability:
            res_availability[s] = [int(x) for x in skills_availability[s]]
        mode_details = deepcopy(self.mode_details)
        for task in mode_details:
            for mode in mode_details[task]:
                for r in self.resources_set:
                    if r not in mode_details[task][mode]:
                        mode_details[task][mode][r] = int(0)
                for s in self.skills_set:
                    if s not in mode_details[task][mode]:
                        mode_details[task][mode][s] = int(0)
        rcpsp_problem = RcpspProblem(
            resources=res_availability,
            non_renewable_resources=list(self.non_renewable_resources),
            mode_details=mode_details,
            tasks_list=self.tasks_list,
            source_task=self.source_task,
            sink_task=self.sink_task,
            successors=self.successors,
            horizon=self.horizon,
            name_task={i: str(i) for i in self.tasks_list},
        )
        return rcpsp_problem

    def return_index_task(self, task, offset=0):
        return self.index_task[task] + offset

    def compute_graph(self) -> Graph:
        nodes = [
            (
                n,
                {
                    str(mode): self.mode_details[n][mode]["duration"]
                    for mode in self.mode_details[n]
                },
            )
            for n in self.tasks_list
        ]
        edges = []
        for task, next_tasks in self.get_consolidated_precedence_constraints().items():
            for succ in next_tasks:
                edges += [(task, succ, {})]
        return Graph(nodes, edges, False)

    def build_mode_dict(self, rcpsp_modes_from_solution):
        modes_dict = {
            self.tasks_list_non_dummy[i]: rcpsp_modes_from_solution[i]
            for i in range(self.n_jobs_non_dummy)
        }
        modes_dict[self.source_task] = 1
        modes_dict[self.sink_task] = 1
        return modes_dict

    def get_modes_dict(self, rcpsp_solution: MultiskillRcpspSolution):
        return rcpsp_solution.modes

    def evaluate_function(self, rcpsp_sol: MultiskillRcpspSolution):
        makespan = rcpsp_sol.get_end_time(self.sink_task)
        return makespan

    def evaluate(self, rcpsp_sol: MultiskillRcpspSolution) -> dict[str, float]:
        obj_makespan = self.evaluate_function(rcpsp_sol)
        d = {Objective.MAKESPAN: obj_makespan}
        if self.includes_special_constraint():
            penalty = evaluate_constraints(
                solution=rcpsp_sol, constraints=self.special_constraints
            )
            d["constraint_penalty"] = penalty
        return d

    def evaluate_mobj(self, variable: MultiskillRcpspSolution):
        return self.evaluate_mobj_from_dict(self.evaluate(variable))

    def evaluate_mobj_from_dict(self, dict_values: dict[str, float]) -> TupleFitness:
        return TupleFitness(np.array([-dict_values["makespan"]]), 1)

    def satisfy(self, variable: Solution) -> bool:
        if isinstance(variable, PreemptiveMultiskillRcpspSolution):
            return self.satisfy_preemptive(variable)
        return self.satisfy_classic(variable)

    def satisfy_classic(self, rcpsp_sol: MultiskillRcpspSolution) -> bool:
        return (
            # check all tasks scheduled
            len(rcpsp_sol.schedule) == self.nb_tasks
            # Check for renewable resources capacity violations
            # include employees and cumulative resources
            and rcpsp_sol.check_all_calendar_resource_capacity_constraints()
            # Check for non-renewable resource violation
            and rcpsp_sol.check_all_non_renewable_resource_capacity_constraints()
            # Check precedences / successors
            and rcpsp_sol.check_precedence_constraints()
            # Check skills
            and rcpsp_sol.check_skill_constraints()
            and rcpsp_sol.check_only_one_skill_per_task_and_unary_resource()
            # Check consistency between compatibility/allocation/skill usage
            and rcpsp_sol.check_skill_usage_and_allocation_consistency()
            and rcpsp_sol.check_allocation_consistency()
            # Check time lags
            and rcpsp_sol.check_time_lags()
            # Check time window
            and rcpsp_sol.check_time_windows()
        )

    def satisfy_preemptive(self, rcpsp_sol: PreemptiveMultiskillRcpspSolution) -> bool:
        # check the skills :
        if len(rcpsp_sol.schedule) != self.nb_tasks:
            return False
        for task in self.tasks_list:
            mode = rcpsp_sol.modes[task]
            required_skills = {
                s: self.mode_details[task][mode][s]
                for s in self.mode_details[task][mode]
                if s in self.skills_set and self.mode_details[task][mode][s] > 0
            }
            # Skills for the given task are used
            if (
                len(required_skills) > 0
                and self.mode_details[task][mode]["duration"] > 0
            ):
                for skill in required_skills:
                    for i in range(rcpsp_sol.get_number_of_part(task)):
                        employees_used = [
                            self.employees[emp].dict_skill[skill].skill_value
                            for emp in rcpsp_sol.employee_usage[task][i]
                            if skill in rcpsp_sol.employee_usage[task][i][emp]
                        ]
                        if sum(employees_used) < required_skills[skill]:
                            logger.debug(f"Not enough skills to do task : {task}")
                            return False
            if task in rcpsp_sol.employee_usage:
                for i in range(rcpsp_sol.get_number_of_part(task)):
                    employee_used = [
                        emp
                        for emp in rcpsp_sol.employee_usage[task][i]
                        if len(rcpsp_sol.employee_usage[task][i][emp]) > 0
                    ]
                    if len(employee_used) > 0:
                        for e in employee_used:
                            if not all(
                                self.employees[e].calendar_employee[t]
                                for t in range(
                                    rcpsp_sol.schedule[task]["starts"][i],
                                    rcpsp_sol.schedule[task]["ends"][i],
                                )
                            ):
                                logger.debug(f"Task : {task}")
                                logger.debug(f"Employee : {e}")
                                logger.debug(
                                    (
                                        rcpsp_sol.schedule[task]["starts"][i],
                                        rcpsp_sol.schedule[task]["ends"][i],
                                        [
                                            self.employees[e].calendar_employee[t]
                                            for t in range(
                                                rcpsp_sol.schedule[task]["starts"][i],
                                                rcpsp_sol.schedule[task]["ends"][i],
                                            )
                                        ],
                                    )
                                )
                                logger.warning("Problem with employee availability")
                                return False
        for employee in self.employees:
            usage = np.zeros((rcpsp_sol.get_end_time(self.sink_task) + 1))
            task_employees = set(
                [
                    (t, j)
                    for t in rcpsp_sol.employee_usage
                    for j in range(rcpsp_sol.get_number_of_part(t))
                    if employee in rcpsp_sol.employee_usage[t]
                ]
            )
            for t, j in task_employees:
                s = rcpsp_sol.schedule[t]["starts"][j]
                e = rcpsp_sol.schedule[t]["ends"][j]
                usage[s:e] += 1
                if np.max(usage) >= 2:
                    logger.debug(f"Two task at same time for worker {employee}")
                    return False
        makespan = rcpsp_sol.get_end_time(self.sink_task)
        for t in range(makespan):
            resource_usage = {}
            for res in self.resources_set:
                resource_usage[res] = 0
            for act_id in self.tasks_list:
                starts = rcpsp_sol.schedule[act_id]["starts"]
                ends = rcpsp_sol.schedule[act_id]["ends"]
                mode = rcpsp_sol.modes[act_id]
                for start, end in zip(starts, ends):
                    if start <= t < end:
                        for res in self.resources_set:
                            resource_usage[res] += self.mode_details[act_id][mode].get(
                                res, 0
                            )
            for res in self.resources_set:
                if resource_usage[res] > self.resources_availability[res][t]:
                    logger.debug(
                        (
                            "Time step resource violation: time: ",
                            t,
                            "res",
                            res,
                            "res_usage: ",
                            resource_usage[res],
                            "res_avail: ",
                            self.resources_availability[res][t],
                        )
                    )
                    return False
        # Check for non-renewable resource violation
        for res in self.non_renewable_resources:
            usage = 0
            for act_id in self.tasks_list:
                mode = rcpsp_sol.modes[act_id]
                usage += self.mode_details[act_id][mode].get(res, 0)
            if usage > self.resources_availability[res][0]:
                logger.debug(
                    (
                        "Non-renewable res",
                        res,
                        "res_usage: ",
                        usage,
                        "res_avail: ",
                        self.resources_availability[res][0],
                    )
                )
                return False
        # Check precedences / successors
        for act_id in list(self.successors.keys()):
            for succ_id in self.successors[act_id]:
                start_succ = rcpsp_sol.get_start_time(succ_id)
                end_pred = rcpsp_sol.get_end_time(act_id)
                if start_succ < end_pred:
                    logger.debug(
                        (
                            "Precedence relationship broken: ",
                            act_id,
                            "end at ",
                            end_pred,
                            "while ",
                            succ_id,
                            "start at",
                            start_succ,
                        )
                    )
                    return False
        return True

    def __str__(self):
        val = "Multiskill RCPSP model\n"
        val += "Ressource : " + str(self.resources_list)
        val += "\nMultimode : " + str(self.is_multimode)
        val += "\nVarying ressource : " + str(self.is_varying_resource())
        val += "\nPreemptive : " + str(self.preemptive)
        val += "\nSpecial constraints : " + str(self.do_special_constraints)
        return val

    def get_solution_type(self) -> type[Solution]:
        return MultiskillRcpspSolution

    def get_attribute_register(self) -> EncodingRegister:
        raise NotImplementedError(
            "To use local search or genetic algorithms, "
            "please transform the problem into a VariantMultiskillRcpspProblem "
            "by using `to_variant_model()` method."
        )

    def get_list_objective_computer(self) -> list[ObjectiveComputer]:
        objectives = [MakespanObjectiveComputer(problem=self, weight_objective=1)]
        if self.includes_special_constraint():
            objectives.append(
                SoftTimePenaltyComputer(problem=self, weight_objective=100)
            )
        return objectives

    def get_objective_register(self) -> ObjectiveRegister:
        dict_objective = {
            Objective.MAKESPAN: ObjectiveDoc(
                type=TypeObjective.OBJECTIVE, default_weight=1.0
            )
        }
        handling = ObjectiveHandling.SINGLE
        if self.includes_special_constraint():
            dict_objective["constraint_penalty"] = ObjectiveDoc(
                type=TypeObjective.PENALTY, default_weight=100.0
            )
            handling = ObjectiveHandling.AGGREGATE
        return ObjectiveRegister(
            objective_sense=ModeOptim.MINIMIZATION,
            objective_handling=handling,
            dict_objective_to_doc=dict_objective,
        )

    def copy(self):
        return MultiskillRcpspProblem(
            skills_set=self.skills_set,
            resources_set=self.resources_set,
            non_renewable_resources=self.non_renewable_resources,
            resources_availability=self.resources_availability,
            employees=self.employees,
            mode_details=self.mode_details,
            successors=self.successors,
            horizon=self.horizon,
            sink_task=self.sink_task,
            source_task=self.source_task,
            partial_preemption_data=self.partial_preemption_data,
            always_releasable_resources=self.always_releasable_resources,
            never_releasable_resources=self.never_releasable_resources,
            resource_blocking_data=self.resource_blocking_data,
            strictly_disjunctive_subtasks=self.strictly_disjunctive_subtasks,
        )

    def to_variant_model(self):
        return VariantMultiskillRcpspProblem(
            skills_set=self.skills_set,
            resources_set=self.resources_set,
            non_renewable_resources=self.non_renewable_resources,
            resources_availability=self.resources_availability,
            employees=self.employees,
            mode_details=self.mode_details,
            successors=self.successors,
            horizon=self.horizon,
            sink_task=self.sink_task,
            source_task=self.source_task,
            one_unit_per_task_max=self.one_unit_per_task_max,
            preemptive=self.preemptive,
            preemptive_indicator=self.preemptive_indicator,
            special_constraints=None
            if not self.do_special_constraints
            else self.special_constraints,
            partial_preemption_data=self.partial_preemption_data,
            always_releasable_resources=self.always_releasable_resources,
            never_releasable_resources=self.never_releasable_resources,
            resource_blocking_data=self.resource_blocking_data,
            strictly_disjunctive_subtasks=self.strictly_disjunctive_subtasks,
        )

    def get_dummy_solution(self):
        return None

    def get_max_resource_capacity(self, res):
        return self.max_resource_capacity[res]


class VariantMultiskillRcpspProblem(MultiskillRcpspProblem):
    def __init__(
        self,
        skills_set: set[str],
        resources_set: set[str],
        non_renewable_resources: set[str],
        resources_availability: dict[str, list[int]],
        employees: dict[Hashable, Employee],
        mode_details: dict[Hashable, dict[int, dict[str, int]]],
        successors: dict[Hashable, list[Hashable]],
        horizon,
        tasks_list: list[Hashable] = None,
        employees_list: list[Hashable] = None,
        sink_task: Optional[Hashable] = None,
        source_task: Optional[Hashable] = None,
        one_unit_per_task_max: bool = False,
        preemptive: bool = False,
        preemptive_indicator: dict[Hashable, bool] = None,
        special_constraints: SpecialConstraintsDescription = None,
        partial_preemption_data: dict[Hashable, dict[int, dict[str, bool]]] = None,
        always_releasable_resources: set[str] = None,
        never_releasable_resources: set[str] = None,
        resource_blocking_data: list[tuple[list[Hashable], set[str]]] = None,
        strictly_disjunctive_subtasks: bool = True,
    ):
        MultiskillRcpspProblem.__init__(
            self,
            skills_set=skills_set,
            resources_set=resources_set,
            non_renewable_resources=non_renewable_resources,
            resources_availability=resources_availability,
            employees=employees,
            mode_details=mode_details,
            successors=successors,
            horizon=horizon,
            tasks_list=tasks_list,
            employees_list=employees_list,
            sink_task=sink_task,
            source_task=source_task,
            one_unit_per_task_max=one_unit_per_task_max,
            preemptive=preemptive,
            preemptive_indicator=preemptive_indicator,
            special_constraints=special_constraints,
            partial_preemption_data=partial_preemption_data,
            always_releasable_resources=always_releasable_resources,
            never_releasable_resources=never_releasable_resources,
            resource_blocking_data=resource_blocking_data,
            strictly_disjunctive_subtasks=strictly_disjunctive_subtasks,
        )
        self.fixed_modes = None
        self.fixed_permutation = None
        self.fixed_priority_worker_per_task = None

    def get_attribute_register(self) -> EncodingRegister:
        mode_arities = [
            len(self.mode_details[task]) for task in self.tasks_list_non_dummy
        ]
        return EncodingRegister(
            {
                "priority_list_task": PermutationRcpsp(
                    range=range(self.n_jobs_non_dummy)
                ),
                "priority_worker_per_task_perm": PermutationRcpsp(
                    range=range(self.n_jobs_non_dummy * len(self.employees.keys()))
                ),
                "modes_vector": ListIntegerRcpsp(
                    length=self.n_jobs_non_dummy,
                    lows=1,
                    ups=mode_arities,
                ),
                "modes_vector_from0": ListIntegerRcpsp(
                    length=self.n_jobs_non_dummy,
                    arities=mode_arities,
                ),
            }
        )

    def get_dummy_solution(self, preemptive: Optional[bool] = None):
        preemptive = self.preemptive if preemptive is None else preemptive
        if not preemptive:
            return VariantMultiskillRcpspSolution(
                problem=self,
                priority_list_task=[i for i in range(self.n_jobs_non_dummy)],
                modes_vector=[1 for i in range(self.n_jobs_non_dummy)],
                priority_worker_per_task=[
                    [w for w in self.employees] for i in range(self.n_jobs_non_dummy)
                ],
                fast=True,
            )
        else:
            return VariantPreemptiveMultiskillRcpspSolution(
                problem=self,
                priority_list_task=[i for i in range(self.n_jobs_non_dummy)],
                modes_vector=[1 for i in range(self.n_jobs_non_dummy)],
                priority_worker_per_task=[
                    [w for w in self.employees] for i in range(self.n_jobs_non_dummy)
                ],
                fast=True,
            )

    def evaluate_function(self, rcpsp_sol: VariantMultiskillRcpspSolution):
        try:
            if rcpsp_sol._schedule_to_recompute:
                rcpsp_sol.do_recompute(rcpsp_sol.fast)
        except:
            pass
        return super().evaluate_function(rcpsp_sol)

    def set_fixed_attributes(
        self, attribute_name: str, solution: VariantMultiskillRcpspSolution
    ) -> None:
        if attribute_name == "modes_vector" or attribute_name == "modes_vector_from0":
            self.set_fixed_modes(solution.modes_vector)
            logger.debug(f"self.fixed_modes: {self.fixed_modes}")
        elif attribute_name == "priority_worker_per_task_perm":
            self.set_fixed_priority_worker_per_task(solution.priority_worker_per_task)
            logger.debug(
                f"self.fixed_priority_worker_per_task: {self.fixed_priority_worker_per_task}"
            )
        elif attribute_name == "priority_list_task":
            self.set_fixed_task_permutation(solution.priority_list_task)
            logger.debug(f"self.fixed_permutation: {self.fixed_permutation}")
        else:
            raise NotImplementedError()

    def set_fixed_modes(self, fixed_modes):
        self.fixed_modes = fixed_modes

    def set_fixed_task_permutation(self, fixed_permutation):
        self.fixed_permutation = fixed_permutation

    def set_fixed_priority_worker_per_task(
        self, fixed_priority_worker_per_task: list[list[UnaryResource]]
    ):
        self.fixed_priority_worker_per_task = fixed_priority_worker_per_task

    def set_fixed_priority_worker_per_task_from_permutation(
        self, permutation: list[int]
    ):
        self.fixed_priority_worker_per_task = (
            self.convert_fixed_priority_worker_per_task_from_permutation(permutation)
        )

    def convert_fixed_priority_worker_per_task_from_permutation(
        self, permutation: list[int]
    ) -> list[list[UnaryResource]]:
        priority_worker_per_task_corrected = []
        for i in range(self.n_jobs_non_dummy):
            tmp = []
            for j in range(len(self.employees)):
                tmp.append(permutation[i * len(self.employees) + j])
            tmp_corrected = [self.employees_list[int(x) - 1] for x in ss.rankdata(tmp)]
            priority_worker_per_task_corrected.append(tmp_corrected)
        return priority_worker_per_task_corrected

    def convert_fixed_priority_worker_per_task_to_permutation(
        self, priority_worker_per_task: list[list[UnaryResource]]
    ) -> list[int]:
        return [
            self.employees_list.index(employee) + i_task * self.nb_employees
            for i_task, priority_task in enumerate(priority_worker_per_task)
            for employee in priority_task
        ]

    def get_solution_type(self) -> type[Solution]:
        if not self.preemptive:
            return VariantMultiskillRcpspSolution
        else:
            return VariantPreemptiveMultiskillRcpspSolution


def permutation_do_to_permutation_sgs_fast(
    rcpsp_problem: MultiskillRcpspProblem, permutation_do
):
    perm_extended = [
        rcpsp_problem.index_task[rcpsp_problem.tasks_list_non_dummy[x]]
        for x in permutation_do
    ]
    perm_extended.insert(0, rcpsp_problem.index_task[rcpsp_problem.source_task])
    perm_extended.append(rcpsp_problem.index_task[rcpsp_problem.sink_task])
    return np.array(perm_extended, dtype=np.int_)


def priority_worker_per_task_do_to_permutation_sgs_fast(
    rcpsp_problem: MultiskillRcpspProblem, priority_worker_per_task
):
    p = np.zeros((rcpsp_problem.n_jobs, rcpsp_problem.nb_employees), dtype=np.int_)
    p[0, :] = np.arange(0, rcpsp_problem.nb_employees, 1)
    p[-1, :] = p[0, :]
    for i in range(len(priority_worker_per_task)):
        p[i + 1, :] = np.array(
            [rcpsp_problem.index_employee[e] for e in priority_worker_per_task[i]]
        )
    return p


def build_partial_vectors(
    problem: MultiskillRcpspProblem,
    completed_tasks: dict[Hashable, TaskDetails],
    scheduled_tasks_start_times: dict[Hashable, TaskDetails],
):
    scheduled_task_indicator = np.zeros(problem.n_jobs)
    scheduled_tasks_start_times_vector = np.zeros(problem.n_jobs, dtype=np.int_)
    scheduled_tasks_end_times_vector = np.zeros(problem.n_jobs, dtype=np.int_)
    worker_used = np.zeros((problem.n_jobs, problem.nb_employees), dtype=np.int_)
    for dict_data in [completed_tasks, scheduled_tasks_start_times]:
        for t in dict_data:
            scheduled_task_indicator[problem.index_task[t]] = 1
            scheduled_tasks_start_times_vector[problem.index_task[t]] = dict_data[
                t
            ].start
            scheduled_tasks_end_times_vector[problem.index_task[t]] = dict_data[t].end
            for w in dict_data[t].resource_units_used:
                if w in problem.index_employee:
                    worker_used[problem.index_task[t], problem.index_employee[w]] = 1
    return (
        scheduled_task_indicator,
        scheduled_tasks_start_times_vector,
        scheduled_tasks_end_times_vector,
        worker_used,
    )


def build_partial_vectors_preemptive(
    problem: MultiskillRcpspProblem,
    completed_tasks: dict[Hashable, TaskDetailsPreemptive],
    scheduled_tasks_start_times: dict[Hashable, TaskDetailsPreemptive],
):
    scheduled_task_indicator = np.zeros(problem.n_jobs)
    scheduled_tasks_start_times_array = np.zeros((problem.n_jobs, 10), dtype=np.int_)
    scheduled_tasks_end_times_array = np.zeros((problem.n_jobs, 10), dtype=np.int_)
    nb_subparts = np.zeros(problem.n_jobs, dtype=np.int_)
    worker_used = np.zeros((problem.n_jobs, 10, problem.nb_employees), dtype=np.int_)
    for dict_data in [completed_tasks, scheduled_tasks_start_times]:
        for t in dict_data:
            scheduled_task_indicator[problem.index_task[t]] = 1
            nb_subparts[problem.index_task[t]] = len(dict_data[t].starts)
            scheduled_tasks_start_times_array[
                problem.index_task[t], : nb_subparts[problem.index_task[t]]
            ] = np.array(dict_data[t].starts)
            scheduled_tasks_end_times_array[
                problem.index_task[t], : nb_subparts[problem.index_task[t]]
            ] = np.array(dict_data[t].ends)
            for j in range(len(dict_data[t].resource_units_used)):
                for w in dict_data[t].resource_units_used[j]:
                    worker_used[problem.index_task[t], j, problem.index_employee[w]] = 1
    return (
        scheduled_task_indicator,
        scheduled_tasks_start_times_array,
        scheduled_tasks_end_times_array,
        nb_subparts,
        worker_used,
    )


def create_fake_tasks_multiskills(
    rcpsp_problem: Union[MultiskillRcpspProblem, VariantMultiskillRcpspSolution],
):
    ressources_arrays = {
        r: np.array(rcpsp_problem.get_resource_availability_array(r))
        for r in rcpsp_problem.resources_list
    }
    max_capacity = {r: np.max(ressources_arrays[r]) for r in ressources_arrays}
    fake_tasks = []
    for r in ressources_arrays:
        delta = ressources_arrays[r][:-1] - ressources_arrays[r][1:]
        index_non_zero = np.nonzero(delta)[0]
        if ressources_arrays[r][0] < max_capacity[r]:
            consume = {
                r: int(max_capacity[r] - ressources_arrays[r][0]),
                "duration": int(index_non_zero[0] + 1),
                "start": 0,
            }
            fake_tasks += [consume]
        for j in range(len(index_non_zero) - 1):
            ind = index_non_zero[j]
            value = ressources_arrays[r][ind + 1]
            if value != max_capacity[r]:
                consume = {
                    r: int(max_capacity[r] - value),
                    "duration": int(index_non_zero[j + 1] - ind),
                    "start": int(ind + 1),
                }
                fake_tasks += [consume]
    unit_arrays = {
        j: np.array(rcpsp_problem.employees[j].calendar_employee, dtype=np.int_)
        for j in rcpsp_problem.employees_list
    }
    max_capacity = {r: np.max(unit_arrays[r]) for r in unit_arrays}
    fake_tasks_unit = []
    for r in unit_arrays:
        delta = unit_arrays[r][:-1] - unit_arrays[r][1:]
        index_non_zero = np.nonzero(delta)[0]
        if unit_arrays[r][0] < max_capacity[r]:
            consume = {
                r: int(max_capacity[r] - unit_arrays[r][0]),
                "duration": int(index_non_zero[0] + 1),
                "start": 0,
            }
            fake_tasks_unit += [consume]
        for j in range(len(index_non_zero) - 1):
            ind = index_non_zero[j]
            value = unit_arrays[r][ind + 1]
            if value != max_capacity[r]:
                consume = {
                    r: int(max_capacity[r] - value),
                    "duration": int(index_non_zero[j + 1] - ind),
                    "start": int(ind + 1),
                }
                fake_tasks_unit += [consume]
    return fake_tasks, fake_tasks_unit


def compute_skills_calendar(problem: MultiskillRcpspProblem):
    skills = problem.skills_set

    # Handle case when there are no employees (e.g., RCPSP transformed to Multiskill)
    if len(problem.employees) == 0:
        return {}

    # Normal case with employees
    some_employee = next(emp for emp in problem.employees)
    len_calendar = len(problem.employees[some_employee].calendar_employee)
    dict_calendar_skills = {s: np.zeros(len_calendar) for s in skills}
    for emp in problem.employees:
        emp_object = problem.employees[emp]
        for s in emp_object.get_non_zero_skills():
            val = emp_object.get_skill_level(s)
            dict_calendar_skills[s] += np.array(emp_object.calendar_employee) * val
    return dict_calendar_skills


def discretize_calendar_(capacity_calendar: np.ndarray):
    """Compute decrease of capacity slots as a list of (interval, consumption)"""
    max_capacity = np.max(capacity_calendar)
    consumptions = []
    delta = capacity_calendar[:-1] - capacity_calendar[1:]
    index_non_zero = np.nonzero(delta)[0]
    if capacity_calendar[0] < max_capacity:
        consume = {
            "value": int(max_capacity - capacity_calendar[0]),
            "duration": int(index_non_zero[0] + 1),
            "start": 0,
        }
        consumptions.append(consume)
    for j in range(len(index_non_zero) - 1):
        ind = index_non_zero[j]
        value = capacity_calendar[ind + 1]
        if value != max_capacity:
            consume = {
                "value": int(max_capacity - value),
                "duration": int(index_non_zero[j + 1] - ind),
                "start": int(ind + 1),
            }
            consumptions.append(consume)
    return consumptions


def compute_discretize_calendar_skills(
    problem: MultiskillRcpspProblem,
) -> tuple[dict[str, list[dict]], dict[str, np.ndarray]]:
    dict_calendar_skills = compute_skills_calendar(problem)
    discr_calendar = {}
    for s in dict_calendar_skills:
        discr_calendar[s] = discretize_calendar_(dict_calendar_skills[s])
    return discr_calendar, dict_calendar_skills


def cluster_employees_to_resource_types(ms_rcpsp_problem: MultiskillRcpspProblem):
    skills_representation_str = dict()
    skills_dict = dict()
    for employee in ms_rcpsp_problem.employees:
        skills = [
            s
            for s in sorted(ms_rcpsp_problem.employees[employee].dict_skill.keys())
            if ms_rcpsp_problem.employees[employee].dict_skill[s].skill_value > 0
        ]
        str_representation = "-".join(
            [
                str(s) + "-" + str(ms_rcpsp_problem.employees[employee].dict_skill[s])
                for s in skills
            ]
        )
        if str_representation not in skills_representation_str:
            skills_representation_str[str_representation] = set()
            skills_dict[str_representation] = {
                s: ms_rcpsp_problem.employees[employee].dict_skill[s] for s in skills
            }
        skills_representation_str[str_representation].add(employee)
    return skills_representation_str, skills_dict


def create_np_data_and_jit_functions(
    rcpsp_problem: Union[MultiskillRcpspProblem, VariantMultiskillRcpspProblem],
):
    consumption_array = np.zeros(
        (
            rcpsp_problem.n_jobs,
            rcpsp_problem.max_number_of_mode,
            len(rcpsp_problem.resources_list),
        ),
        dtype=np.int_,
    )
    is_releasable_array = np.zeros(
        (
            rcpsp_problem.n_jobs,
            rcpsp_problem.max_number_of_mode,
            len(rcpsp_problem.resources_list),
        ),
        dtype=np.int_,
    )
    skills_need = np.zeros(
        (
            rcpsp_problem.n_jobs,
            rcpsp_problem.max_number_of_mode,
            len(rcpsp_problem.skills_list),
        ),
        dtype=np.int_,
    )
    duration_array = np.zeros(
        (rcpsp_problem.n_jobs, rcpsp_problem.max_number_of_mode), dtype=np.int_
    )

    predecessors = np.zeros((rcpsp_problem.n_jobs, rcpsp_problem.n_jobs), dtype=np.int_)
    successors = np.zeros((rcpsp_problem.n_jobs, rcpsp_problem.n_jobs), dtype=np.int_)
    horizon = rcpsp_problem.horizon
    ressource_available = np.zeros(
        (len(rcpsp_problem.resources_list), horizon), dtype=np.int_
    )
    worker_available = np.zeros(
        (len(rcpsp_problem.employees_list), horizon), dtype=np.int_
    )
    ressource_renewable = np.ones((len(rcpsp_problem.resources_list)), dtype=bool)
    worker_skills = np.zeros(
        (len(rcpsp_problem.employees_list), len(rcpsp_problem.skills_list)),
        dtype=np.int_,
    )
    minimum_starting_time_array = np.zeros(rcpsp_problem.n_jobs, dtype=np.int_)
    consider_partial_preemptive = False
    for i in range(len(rcpsp_problem.tasks_list)):
        task = rcpsp_problem.tasks_list[i]
        task_mode_details = rcpsp_problem.mode_details[task]
        index_mode = 0

        for mode in sorted(task_mode_details):
            for k in range(len(rcpsp_problem.resources_list)):
                resource = rcpsp_problem.resources_list[k]
                consumption_array[i, index_mode, k] = task_mode_details[mode].get(
                    resource, 0
                )
                if rcpsp_problem.partial_preemption_data[task][mode].get(
                    resource, True
                ):
                    is_releasable_array[i, index_mode, k] = 1
                else:
                    is_releasable_array[i, index_mode, k] = 0
                if not is_releasable_array[i, index_mode, k]:
                    consider_partial_preemptive = True
            for s in range(len(rcpsp_problem.skills_list)):
                skills_need[i, index_mode, s] = rcpsp_problem.mode_details[task][
                    mode
                ].get(rcpsp_problem.skills_list[s], 0)
            duration_array[i, index_mode] = rcpsp_problem.mode_details[task][mode][
                "duration"
            ]
            index_mode += 1
    if rcpsp_problem.includes_special_constraint():
        for t in rcpsp_problem.special_constraints.start_times_window:
            if rcpsp_problem.special_constraints.start_times_window[t][0] is not None:
                minimum_starting_time_array[rcpsp_problem.index_task[t]] = (
                    rcpsp_problem.special_constraints.start_times_window[t][0]
                )
    task_index = {rcpsp_problem.tasks_list[i]: i for i in range(rcpsp_problem.n_jobs)}
    for k in range(len(rcpsp_problem.resources_list)):
        ressource_available[k, :] = rcpsp_problem.resources_availability[
            rcpsp_problem.resources_list[k]
        ][:horizon]
        if rcpsp_problem.resources_list[k] in rcpsp_problem.non_renewable_resources:
            ressource_renewable[k] = False
    for emp in range(len(rcpsp_problem.employees_list)):
        worker_available[emp, :] = np.array(
            rcpsp_problem.employees[
                rcpsp_problem.employees_list[emp]
            ].calendar_employee,
            dtype=np.int_,
        )[:horizon]
        for s in range(len(rcpsp_problem.skills_list)):
            worker_skills[emp, s] = (
                rcpsp_problem.employees[rcpsp_problem.employees_list[emp]]
                .dict_skill.get(
                    rcpsp_problem.skills_list[s],
                    SkillDetail(skill_value=0, efficiency_ratio=0, experience=0),
                )
                .skill_value
            )
    for i in range(len(rcpsp_problem.tasks_list)):
        task = rcpsp_problem.tasks_list[i]
        for s in rcpsp_problem.successors[task]:
            index_s = task_index[s]
            predecessors[index_s, i] = 1
            successors[i, index_s] = 1

    if rcpsp_problem.includes_special_constraint():
        start_after_end_plus_offset = np.zeros(
            (len(rcpsp_problem.special_constraints.start_after_end_plus_offset), 3),
            dtype=np.int_,
        )
        start_after_nunit = np.zeros(
            (len(rcpsp_problem.special_constraints.start_to_start_min_time_lag), 3),
            dtype=np.int_,
        )
        j = 0
        for (
            t1,
            t2,
            off,
        ) in rcpsp_problem.special_constraints.start_after_end_plus_offset:
            start_after_end_plus_offset[j, 0] = rcpsp_problem.index_task[t1]
            start_after_end_plus_offset[j, 1] = rcpsp_problem.index_task[t2]
            start_after_end_plus_offset[j, 2] = off
            j += 1
        j = 0
        for (
            t1,
            t2,
            off,
        ) in rcpsp_problem.special_constraints.start_to_start_min_time_lag:
            start_after_nunit[j, 0] = rcpsp_problem.index_task[t1]
            start_after_nunit[j, 1] = rcpsp_problem.index_task[t2]
            start_after_nunit[j, 2] = off
            j += 1
    if rcpsp_problem.preemptive:
        preemptive_tag = np.ones(rcpsp_problem.n_jobs, dtype=np.int_)
        for t in rcpsp_problem.preemptive_indicator:
            preemptive_tag[rcpsp_problem.index_task[t]] = (
                1 if rcpsp_problem.preemptive_indicator[t] else 0
            )

    # modes_array,          # modes=array(task)->0, 1...
    # consumption_array,    # consumption_array=array3D(task, mode, res),
    # skills_needs,         # array(task, mode, skill)
    # duration_array,       # array(task, mode) -> d
    # predecessors,         # array(task, task) -> bool
    # successors,           # array(task, task)->bool
    # horizon,              # int
    # ressource_available,  # array(res, times)->int
    # ressource_renewable,  # array(res)->bool
    # worker_available,     # array(workers, int)->bool
    # worker_skills         # array(workers, skills)->int
    if rcpsp_problem.preemptive:
        if rcpsp_problem.includes_special_constraint() and (
            start_after_nunit.shape[0] > 0 or start_after_end_plus_offset.shape[0] > 0
        ):
            func_sgs = partial(
                sgs_fast_ms_preemptive_some_special_constraints,
                consumption_array=consumption_array,
                skills_needs=skills_need,
                worker_skills=worker_skills,
                worker_available=worker_available,
                duration_array=duration_array,
                minimum_starting_time_array=minimum_starting_time_array,
                start_after_end_plus_offset=start_after_end_plus_offset,
                start_after_nunit=start_after_nunit,
                predecessors=predecessors,
                preemptive_tag=preemptive_tag,
                successors=successors,
                horizon=horizon,
                ressource_available=ressource_available,
                ressource_renewable=ressource_renewable,
                one_unit_per_task=rcpsp_problem.one_unit_per_task_max,
                is_releasable=is_releasable_array,
                consider_partial_preemptive=consider_partial_preemptive,
                strictly_disjunctive_subtasks=rcpsp_problem.strictly_disjunctive_subtasks,
            )
        else:
            func_sgs = partial(
                sgs_fast_ms_preemptive,
                consumption_array=consumption_array,
                skills_needs=skills_need,
                worker_skills=worker_skills,
                worker_available=worker_available,
                duration_array=duration_array,
                minimum_starting_time_array=minimum_starting_time_array,
                predecessors=predecessors,
                preemptive_tag=preemptive_tag,
                successors=successors,
                horizon=horizon,
                ressource_available=ressource_available,
                ressource_renewable=ressource_renewable,
                one_unit_per_task=rcpsp_problem.one_unit_per_task_max,
                is_releasable=is_releasable_array,
                consider_partial_preemptive=consider_partial_preemptive,
                strictly_disjunctive_subtasks=rcpsp_problem.strictly_disjunctive_subtasks,
            )
        func_sgs_partial = partial(
            sgs_fast_ms_preemptive_partial_schedule,
            consumption_array=consumption_array,
            skills_needs=skills_need,
            worker_skills=worker_skills,
            worker_available=worker_available,
            duration_array=duration_array,
            minimum_starting_time_array=minimum_starting_time_array,
            predecessors=predecessors,
            successors=successors,
            horizon=horizon,
            preemptive_tag=preemptive_tag,
            ressource_available=ressource_available,
            ressource_renewable=ressource_renewable,
            one_unit_per_task=rcpsp_problem.one_unit_per_task_max,
            is_releasable=is_releasable_array,
            consider_partial_preemptive=consider_partial_preemptive,
        )
    else:
        func_sgs = partial(
            sgs_fast_ms,
            consumption_array=consumption_array,
            skills_needs=skills_need,
            worker_skills=worker_skills,
            worker_available=worker_available,
            duration_array=duration_array,
            minimum_starting_time_array=minimum_starting_time_array,
            predecessors=predecessors,
            successors=successors,
            horizon=horizon,
            ressource_available=ressource_available,
            ressource_renewable=ressource_renewable,
            one_unit_per_task=rcpsp_problem.one_unit_per_task_max,
        )
        func_sgs_partial = partial(
            sgs_fast_ms_partial_schedule,
            consumption_array=consumption_array,
            skills_needs=skills_need,
            worker_skills=worker_skills,
            worker_available=worker_available,
            duration_array=duration_array,
            minimum_starting_time_array=minimum_starting_time_array,
            predecessors=predecessors,
            successors=successors,
            horizon=horizon,
            ressource_available=ressource_available,
            ressource_renewable=ressource_renewable,
            one_unit_per_task=rcpsp_problem.one_unit_per_task_max,
        )
    return func_sgs, func_sgs_partial


def employee_usage(
    solution: Union[MultiskillRcpspSolution, PreemptiveMultiskillRcpspSolution],
    problem: MultiskillRcpspProblem,
):
    makespan = solution.get_max_end_time()
    employee_usage_matrix = np.zeros((problem.nb_employees, makespan + 1))
    employees_usage_dict = {emp: set() for emp in problem.employees_list}
    for task in problem.tasks_list:
        employees = solution.employee_used(task=task)
        starts = solution.get_start_times_list(task=task)
        ends = solution.get_end_times_list(task=task)
        for i in range(len(employees)):
            for e in employees[i]:
                employees_usage_dict[e].add((task, i))
                employee_usage_matrix[
                    problem.index_employee[e], starts[i] : ends[i]
                ] = 1
    sum_usage = np.sum(employee_usage_matrix, axis=1)
    return employee_usage_matrix, sum_usage, employees_usage_dict


def evaluate_constraints(
    solution: Union[MultiskillRcpspSolution, PreemptiveMultiskillRcpspSolution],
    constraints: SpecialConstraintsDescription,
):
    list_constraints_not_respected = compute_constraints_details(solution, constraints)
    return sum([x[-1] for x in list_constraints_not_respected])


def compute_constraints_details(
    solution: Union[MultiskillRcpspSolution, PreemptiveMultiskillRcpspSolution],
    constraints: SpecialConstraintsDescription,
):
    start_together = constraints.start_together
    start_at_end = constraints.start_at_end
    start_after_end_plus_offset = constraints.start_after_end_plus_offset
    start_after_nunit = constraints.start_to_start_min_time_lag
    disjunctive = constraints.disjunctive_tasks
    list_constraints_not_respected = []
    for t1, t2 in start_together:
        time1 = solution.get_start_time(t1)
        time2 = solution.get_start_time(t2)
        b = time1 == time2
        if not b:
            list_constraints_not_respected += [
                ("start_together", t1, t2, time1, time2, abs(time2 - time1))
            ]
    for t1, t2 in start_at_end:
        time1 = solution.get_end_time(t1)
        time2 = solution.get_start_time(t2)
        b = time1 == time2
        if not b:
            list_constraints_not_respected += [
                ("start_at_end", t1, t2, time1, time2, abs(time2 - time1))
            ]
    for t1, t2, off in start_after_end_plus_offset:
        time1 = solution.get_end_time(t1) + off
        time2 = solution.get_start_time(t2)
        b = time2 >= time1
        if not b:
            list_constraints_not_respected += [
                (
                    "start_after_end_plus_offset",
                    t1,
                    t2,
                    time1,
                    time2,
                    abs(time2 - time1),
                )
            ]
    for t1, t2, off in start_after_nunit:
        time1 = solution.get_start_time(t1) + off
        time2 = solution.get_start_time(t2)
        b = time2 >= time1
        if not b:
            list_constraints_not_respected += [
                ("start_after_nunit", t1, t2, time1, time2, abs(time2 - time1))
            ]
    for t1, t2 in disjunctive:
        b = intersect(
            [solution.get_start_time(t1), solution.get_end_time(t1)],
            [solution.get_start_time(t2), solution.get_end_time(t2)],
        )
        if b is not None:
            list_constraints_not_respected += [
                ("disjunctive", t1, t2, None, None, b[1] - b[0])
            ]
    for t in constraints.start_times_window:
        if constraints.start_times_window[t][0] is not None:
            if solution.get_start_time(t) < constraints.start_times_window[t][0]:
                list_constraints_not_respected += [
                    (
                        "start_window_0",
                        t,
                        t,
                        None,
                        None,
                        constraints.start_times_window[t][0]
                        - solution.get_start_time(t),
                    )
                ]

        if constraints.start_times_window[t][1] is not None:
            if solution.get_start_time(t) > constraints.start_times_window[t][1]:
                list_constraints_not_respected += [
                    (
                        "start_window_1",
                        t,
                        t,
                        None,
                        None,
                        -constraints.start_times_window[t][1]
                        + solution.get_start_time(t),
                    )
                ]

    for t in constraints.end_times_window:
        if constraints.end_times_window[t][0] is not None:
            if solution.get_end_time(t) < constraints.end_times_window[t][0]:
                list_constraints_not_respected += [
                    (
                        "end_window_0",
                        t,
                        t,
                        None,
                        None,
                        constraints.end_times_window[t][0] - solution.get_end_time(t),
                    )
                ]

        if constraints.end_times_window[t][1] is not None:
            if solution.get_end_time(t) > constraints.end_times_window[t][1]:
                list_constraints_not_respected += [
                    (
                        "end_window_1",
                        t,
                        t,
                        None,
                        None,
                        -constraints.end_times_window[t][1] + solution.get_end_time(t),
                    )
                ]

    return list_constraints_not_respected


def start_together_problem_description(
    solution: Union[MultiskillRcpspSolution, PreemptiveMultiskillRcpspSolution],
    constraints: SpecialConstraintsDescription,
):
    start_together = constraints.start_together
    list_constraints_not_respected = []
    for t1, t2 in start_together:
        time1 = solution.get_start_time(t1)
        time2 = solution.get_start_time(t2)
        b = time1 == time2
        if not b:
            employees_used_t1_first_part = set(solution.employee_used(t1)[0])
            employees_used_t2_first_part = set(solution.employee_used(t2)[0])
            intersection_employees = employees_used_t1_first_part.intersection(
                employees_used_t2_first_part
            )
            if len(intersection_employees) > 0:
                logger.debug(f"starting together constraint between task {t1} and {t2}")
                logger.debug(f"{intersection_employees} employees working on both.. !")
            list_constraints_not_respected += [
                (
                    "start_together",
                    t1,
                    t2,
                    time1,
                    time2,
                    abs(time2 - time1),
                    intersection_employees,
                )
            ]
    return list_constraints_not_respected


def check_solution(
    problem: Union[MultiskillRcpspProblem],
    solution: Union[MultiskillRcpspSolution, PreemptiveMultiskillRcpspSolution],
):
    start_together = problem.special_constraints.start_together
    start_at_end = problem.special_constraints.start_at_end
    start_after_end_plus_offset = (
        problem.special_constraints.start_after_end_plus_offset
    )
    start_after_nunit = problem.special_constraints.start_to_start_min_time_lag
    disjunctive = problem.special_constraints.disjunctive_tasks
    for t1, t2 in start_together:
        b = solution.get_start_time(t1) == solution.get_start_time(t2)
        if not b:
            return False
    for t1, t2 in start_at_end:
        b = solution.get_start_time(t2) == solution.get_end_time(t1)
        if not b:
            return False
    for t1, t2, off in start_after_end_plus_offset:
        b = solution.get_start_time(t2) >= solution.get_end_time(t1) + off
        if not b:
            return False
    for t1, t2, off in start_after_nunit:
        b = solution.get_start_time(t2) >= solution.get_start_time(t1) + off
        if not b:
            return False
    for t1, t2 in disjunctive:
        b = intersect(
            [solution.get_start_time(t1), solution.get_end_time(t1)],
            [solution.get_start_time(t2), solution.get_end_time(t2)],
        )
        if b is not None:
            return False
    for t in problem.special_constraints.start_times_window:
        if problem.special_constraints.start_times_window[t][0] is not None:
            if (
                solution.get_start_time(t)
                < problem.special_constraints.start_times_window[t][0]
            ):
                return False
        if problem.special_constraints.start_times_window[t][1] is not None:
            if (
                solution.get_start_time(t)
                > problem.special_constraints.start_times_window[t][1]
            ):
                return False
    for t in problem.special_constraints.end_times_window:
        if problem.special_constraints.end_times_window[t][0] is not None:
            if (
                solution.get_end_time(t)
                < problem.special_constraints.end_times_window[t][0]
            ):
                return False
        if problem.special_constraints.end_times_window[t][1] is not None:
            if (
                solution.get_end_time(t)
                > problem.special_constraints.end_times_window[t][1]
            ):
                return False
    return True


def compute_skills_missing_problem(
    problem: MultiskillRcpspProblem,
    solution: Union[MultiskillRcpspSolution, PreemptiveMultiskillRcpspSolution],
):
    problems = []
    for task in problem.tasks_list:
        mode = solution.modes[task]
        required_skills = {
            s: problem.mode_details[task][mode][s]
            for s in problem.mode_details[task][mode]
            if s in problem.skills_set and problem.mode_details[task][mode][s] > 0
        }
        # Skills for the given task are used
        if len(required_skills) > 0:
            for skill in required_skills:
                employees_used = [
                    problem.employees[emp].dict_skill[skill].skill_value
                    for emp in solution.employee_usage[task]
                    if skill in solution.employee_usage[task][emp]
                ]

                if sum(employees_used) < required_skills[skill]:
                    problems += [
                        (
                            "task",
                            task,
                            skill,
                            sum(employees_used),
                            required_skills[skill],
                        )
                    ]
            if task in solution.employee_usage:
                for emp in solution.employee_usage[task]:
                    set_sk = set(
                        [
                            s
                            for s in problem.employees[emp].dict_skill
                            if problem.employees[emp].dict_skill[s].skill_value > 0
                        ]
                    )
                    if len(set_sk.intersection(set(required_skills))) == 0:
                        problems += [
                            ("employee", emp, task, set(required_skills), set_sk)
                        ]
    return problems


def compute_ressource_array_preemptive(
    problem: MultiskillRcpspProblem,
    solution: Union[MultiskillRcpspSolution, PreemptiveMultiskillRcpspSolution],
):
    resource_avail_in_time = {}
    makespan = solution.get_end_time(problem.sink_task)
    for res in problem.resources_list:
        resource_avail_in_time[res] = np.copy(
            problem.get_resource_availability_array(res)
        )
    modes = solution.modes
    for act_id in problem.tasks_list:
        starts = solution.get_start_times_list(act_id)
        ends = solution.get_end_times_list(act_id)
        mode = modes[act_id]
        for res in resource_avail_in_time:
            need = problem.mode_details[act_id][mode].get(res, 0)
            if need > 0:
                if problem.partial_preemption_data[act_id][mode][res]:
                    for i in range(len(starts)):
                        resource_avail_in_time[res][starts[i] : ends[i]] -= need
                else:
                    resource_avail_in_time[res][starts[0] : ends[-1]] -= need
    return resource_avail_in_time


def compute_overskill(
    problem: MultiskillRcpspProblem, solution: PreemptiveMultiskillRcpspSolution
):
    overskill = {}
    for task in problem.tasks_list:
        overskill[task] = {}
        mode = solution.modes[task]
        required_skills = {
            s: problem.mode_details[task][mode][s]
            for s in problem.mode_details[task][mode]
            if s in problem.skills_set and problem.mode_details[task][mode][s] > 0
        }
        # Skills for the given task are used
        if (
            len(required_skills) > 0
            and problem.mode_details[task][mode]["duration"] > 0
        ):
            for skill in required_skills:
                for i in range(solution.get_number_of_part(task)):
                    skills_provided = [
                        problem.employees[emp].dict_skill[skill].skill_value
                        for emp in solution.employee_usage[task][i]
                        if skill in solution.employee_usage[task][i][emp]
                    ]
                    if sum(skills_provided) < required_skills[skill]:
                        logger.debug(f"Not enough skills to do task : {task}")
                        return False
                    if sum(skills_provided) > required_skills[skill]:
                        if skill not in overskill[task]:
                            overskill[task][skill] = {}
                        overskill[task][skill][i] = (
                            sum(skills_provided),
                            required_skills[skill],
                        )
    return overskill
