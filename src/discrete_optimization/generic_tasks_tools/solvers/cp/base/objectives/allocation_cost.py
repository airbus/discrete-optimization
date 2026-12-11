#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from discrete_optimization.generic_tasks_tools.allocation import UnaryResource
from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.exclusions import ExclusionResource
from discrete_optimization.generic_tasks_tools.non_renewable_resource import (
    NonRenewableResource,
)
from discrete_optimization.generic_tasks_tools.objectives.allocation_cost import (
    AllocationCostComputer,
    AllocationCostComputerMultimode,
)
from discrete_optimization.generic_tasks_tools.skill import (
    NonSkillCumulativeResource,
    Skill,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.objectives.objective_modeler import (
    ObjectiveModelerCp,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.typing import LinearExpr
from discrete_optimization.generic_tasks_tools.solvers.cp.base.utils import (
    ModeToValueModeling,
    create_variable_function_of_mode_on_solver,
)


class AllocationCostModelerCp(
    ObjectiveModelerCp[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ]
):
    objective_computer: AllocationCostComputer[Task, UnaryResource]

    def get_objective_expr(self) -> LinearExpr:
        return self.solver.sum(
            [
                self.solver.get_task_unary_resource_is_present_variable(
                    task=task, unary_resource=unary
                )
                * cost
                for task in self.solver.problem.tasks_list
                for unary in self.solver.problem.unary_resources_list
                if (
                    (
                        cost
                        := self.objective_computer.cost_allocation_resource_to_task(
                            task=task, unary_resource=unary
                        )
                    )
                    != 0
                )
            ]
        )


class AllocationCostMultimodeModelerCp(ObjectiveModelerCp):
    objective_computer: AllocationCostComputerMultimode

    def get_objective_expr(self) -> LinearExpr:
        for task in self.objective_computer.get_tasks_having_cost():
            self.solver.unary_resource_cost_variables[task] = {}
            for unary_resource in self.solver.problem.unary_resources_list:
                self.solver.unary_resource_cost_variables[task][unary_resource] = (
                    create_variable_function_of_mode_on_solver(
                        solver=self.solver,
                        name=f"unary_resource_cost_{task}_{unary_resource}",
                        mode2value={
                            mode: self.objective_computer.cost_allocation_resource_to_task_mode(
                                task=task, mode=mode, unary_resource=unary_resource
                            )
                            for mode in self.solver.problem.get_task_modes(task=task)
                        },
                        task=task,
                        modeling=ModeToValueModeling.ENFORCE_IF,
                        conditional_var=self.solver.get_task_unary_resource_is_present_variable(
                            task, unary_resource
                        ),
                        no_constraint=False,
                    )
                )
        return self.solver.sum(
            self.solver.unary_resource_cost_variables[task][unary_resource]
            for task in self.solver.unary_resource_cost_variables
            for unary_resource in self.solver.unary_resource_cost_variables[task]
        )
