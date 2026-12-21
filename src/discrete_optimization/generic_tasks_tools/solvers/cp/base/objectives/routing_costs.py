#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.

from discrete_optimization.generic_tasks_tools.allocation import UnaryResource
from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.exclusions import ExclusionResource
from discrete_optimization.generic_tasks_tools.non_renewable_resource import (
    NonRenewableResource,
)
from discrete_optimization.generic_tasks_tools.objectives.routing_costs import (
    RoutingCostComputer,
)
from discrete_optimization.generic_tasks_tools.scheduling import Task
from discrete_optimization.generic_tasks_tools.skill import (
    NonSkillCumulativeResource,
    Skill,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.objectives.objective_modeler import (
    ObjectiveModelerCp,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.typing import LinearExpr


class RoutingCostsModelerCp(
    ObjectiveModelerCp[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ]
):
    objective_computer: RoutingCostComputer[Task]

    def get_objective_expr(self) -> LinearExpr:
        terms = []
        for r in self.objective_computer.weight_per_routing_entities:
            int_ = (
                self.solver.problem.get_routing_entities()
                + self.solver.problem.get_ordered_routing_entities()
            ).index(r)
            vars = self.solver.cumul_addition_variable_routing[int_]
            for c in self.objective_computer.weight_per_routing_entities[r]:
                weight = self.objective_computer.weight_per_routing_entities[r][c]
                for entity in vars[c]:
                    terms.append(weight * vars[c][entity])
        return self.solver.sum(terms)
