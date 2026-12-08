#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from typing import Generic

from discrete_optimization.generic_tasks_tools.allocation import UnaryResource
from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.resource_usage_by_unary import (
    CumulativeResourceUsageByUnaryResourceProblem,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.allocation_preemptive import (
    MultimodeAllocationPreemptiveCpSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.cumulative_resource import (
    CumulativeResource,
    CumulativeResourceSchedulingCpSolver,
    OtherCalendarResource,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.typing import (
    LinearExpr,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.utils import (
    ModeToValueModeling,
    create_variable_function_of_mode_on_solver,
)


class ResourceUsageByUnaryResourceCpSolver(
    MultimodeAllocationPreemptiveCpSolver[Task, UnaryResource],
    CumulativeResourceSchedulingCpSolver[
        Task, CumulativeResource, OtherCalendarResource
    ],
    Generic[Task, CumulativeResource, OtherCalendarResource, UnaryResource],
):
    problem: CumulativeResourceUsageByUnaryResourceProblem[
        Task, CumulativeResource, OtherCalendarResource, UnaryResource
    ]
    unary_dependent_demand_resource_task_initialized: bool = False
    unary_dependent_demands_cumulative_resource_vars: dict[
        Task, dict[CumulativeResource, dict[UnaryResource, tuple[LinearExpr, ...]]]
    ]
    unary_dependent_demand_cumulative_modeling: ModeToValueModeling = (
        ModeToValueModeling.ENFORCE_IF
    )

    def create_vars_for_unary_dependent_demand(self):
        self.unary_dependent_demands_cumulative_resource_vars = {}
        for task in self.problem.tasks_list:
            nz_ = self.problem.get_non_zero_mode_res_unary(
                task
            )  # mode, resource, unary
            res = set([r[1] for r in nz_])
            if len(res) >= 1:
                self.unary_dependent_demands_cumulative_resource_vars[task] = {}
                for r in res:
                    self.unary_dependent_demands_cumulative_resource_vars[task][r] = {}
                    unary = set([r[2] for r in nz_ if r[1]])
                    for ur in unary:
                        possible_values = {
                            m: self.problem.get_resource_consumption_when_unary_resource_allocated(
                                task=task, mode=m, unary_resource=ur, resource=r
                            )
                            for m in self.problem.get_task_modes(task)
                        }
                        self.unary_dependent_demands_cumulative_resource_vars[task][r][
                            ur
                        ] = tuple(
                            create_variable_function_of_mode_on_solver(
                                solver=self,
                                name=f"unary_dependent_{task}_{i_subtask}_{r}_{ur}",
                                mode2value=possible_values,
                                task=task,
                                modeling=self.unary_dependent_demand_cumulative_modeling,
                                conditional_var=self.get_subtask_unary_resource_is_present_variable(
                                    task=task, unary_resource=ur, i_subtask=i_subtask
                                ),
                            )
                            for i_subtask in range(
                                self.problem.get_nb_max_subtasks(task)
                            )
                        )
        self.unary_dependent_demand_resource_task_initialized = True

    def get_resource_demand_from_unary(
        self, task: Task, resource: CumulativeResource, i_subtask: int
    ) -> LinearExpr:
        if not self.unary_dependent_demand_resource_task_initialized:
            self.create_vars_for_unary_dependent_demand()
        if task in self.unary_dependent_demands_cumulative_resource_vars:
            if resource in self.unary_dependent_demands_cumulative_resource_vars[task]:
                d = self.unary_dependent_demands_cumulative_resource_vars[task][
                    resource
                ]
                keys = list(d.keys())
                if len(keys) == 1:
                    return d[keys[0]][i_subtask]
                else:
                    return self.sum([d[k][i_subtask] for k in keys])
        return 0
