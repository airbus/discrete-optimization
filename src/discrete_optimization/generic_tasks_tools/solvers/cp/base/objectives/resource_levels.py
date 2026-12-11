#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.

from discrete_optimization.generic_tasks_tools.allocation import UnaryResource
from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.exclusions import ExclusionResource
from discrete_optimization.generic_tasks_tools.non_renewable_resource import (
    NonRenewableResource,
)
from discrete_optimization.generic_tasks_tools.objectives.resource_levels import (
    CalendarRenewableResourceLevelObjectiveComputer,
    NonRenewableResourceLevelObjectiveComputer,
)
from discrete_optimization.generic_tasks_tools.skill import (
    NonSkillCumulativeResource,
    Skill,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.objectives.objective_modeler import (
    ObjectiveModelerCp,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.typing import LinearExpr

Resource = Skill | NonSkillCumulativeResource


class CalendarRenewableResourceLevelModelerCp(
    ObjectiveModelerCp[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ]
):
    objective_computer: CalendarRenewableResourceLevelObjectiveComputer[Task, Resource]

    def get_objective_expr(self) -> LinearExpr:
        if not self.objective_computer.has_any_weight():
            return 0
        else:
            self.solver._create_resource_level_variables()
            return self.solver.sum(
                self.solver.resource_level_variables[res]
                * self.objective_computer.get_weight_resource(res)
                for res in self.objective_computer.weight_resource
                if self.objective_computer.get_weight_resource(res) > 0
            )


class NonRenewableResourceLevelModelerCp(
    ObjectiveModelerCp[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ]
):
    objective_computer: NonRenewableResourceLevelObjectiveComputer[
        Task, NonRenewableResource, UnaryResource
    ]

    def get_objective_expr(self) -> LinearExpr:
        if not self.objective_computer.has_any_weight():
            return 0
        else:
            self.solver._create_resource_level_variables()
            return self.solver.sum(
                self.solver.resource_level_variables[res]
                * self.objective_computer.get_weight_resource(res)
                for res in self.objective_computer.weight_resource
                if self.objective_computer.get_weight_resource(res) > 0
            )
