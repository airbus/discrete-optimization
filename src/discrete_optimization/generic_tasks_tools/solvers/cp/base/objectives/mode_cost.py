#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from discrete_optimization.generic_tasks_tools.allocation import UnaryResource
from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.exclusions import ExclusionResource
from discrete_optimization.generic_tasks_tools.non_renewable_resource import (
    NonRenewableResource,
)
from discrete_optimization.generic_tasks_tools.objectives.mode_cost import (
    ModeCostComputer,
)
from discrete_optimization.generic_tasks_tools.skill import (
    NonSkillCumulativeResource,
    Skill,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.objectives.objective_modeler import (
    ObjectiveModelerCp,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.typing import LinearExpr


class ModeCostModelerCp(
    ObjectiveModelerCp[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ]
):
    objective_computer: ModeCostComputer[Task]

    def get_objective_expr(self) -> LinearExpr:
        if not self.objective_computer.has_any_mode_cost():
            return 0
        return self.solver.sum(
            self.solver.get_task_mode_is_present_variable(task, mode) * mode_cost
            for task in self.solver.problem.tasks_list
            for mode in self.solver.problem.get_task_modes(task)
            if (mode_cost := self.objective_computer.mode_cost(task, mode)) != 0
        )
