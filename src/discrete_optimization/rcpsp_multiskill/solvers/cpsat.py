#  Copyright (c) 2024 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
import logging
from collections.abc import Callable
from typing import Any

from discrete_optimization.generic_tasks_tools.exclusions import NoExclusionResource
from discrete_optimization.generic_tasks_tools.generic_scheduling_utils import (
    RawSolution,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.typing import CpVar
from discrete_optimization.generic_tasks_tools.solvers.cp.cpsat.auto import (
    GenericSchedulingAutoCpSatSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.utils import is_a_trivial_zero
from discrete_optimization.generic_tools.hyperparameters.hyperparameter import (
    CategoricalHyperparameter,
)
from discrete_optimization.rcpsp_multiskill.problem import (
    NB_EMPLOYEES_LB,
    CumulativeResource,
    MultiskillRcpspProblem,
    MultiskillRcpspSolution,
    NonRenewableResource,
    NonSkillCumulativeResource,
    Skill,
    Task,
    UnaryResource,
)
from discrete_optimization.rcpsp_multiskill.transformations.generic_scheduling_impl import (
    transform_solution_from_raw_generic_to_rcpsp_ms,
)

logger = logging.getLogger(__name__)


class CpSatMultiskillRcpspSolver(
    GenericSchedulingAutoCpSatSolver[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        NoExclusionResource,
    ],
):
    hyperparameters = [
        CategoricalHyperparameter(
            name="redundant_skill_cumulative", choices=[True, False], default=True
        ),
        CategoricalHyperparameter(
            name="redundant_worker_cumulative", choices=[True, False], default=True
        ),
    ]
    use_only_skill_to_allocate = True  # do not allocate worker without relevant skills

    problem: MultiskillRcpspProblem

    def convert_task_variables_to_solution(
        self, raw_sol: RawSolution[Task, UnaryResource, Skill]
    ) -> MultiskillRcpspSolution:
        """Convert solution from autosolver format into do format.

        To be used in `self.retrieve_solution()`.

        Args:
            raw_sol:

        Returns:

        """
        sol = transform_solution_from_raw_generic_to_rcpsp_ms(
            raw_sol=raw_sol, problem=self.problem
        )
        sol._internal_obj = raw_sol.metadata
        return sol

    def retrieve_tasks_variables(
        self, solution_value_fn: Callable[[CpVar], int | bool]
    ) -> RawSolution[Task, UnaryResource, Skill]:
        """Construct each task variable from the cpsat solver internal solution.

        It will be called each time the cpsat solver find a new solution.
        We override the method from generic auto solver to add internal objective value.

        Args:
            solution_value_fn: callable returning the solution value for each cp variable given as argument

        Returns:
            the task variables for the intermediate solution

        """
        raw_sol: RawSolution[Task, UnaryResource, Skill] = (
            super().retrieve_tasks_variables(solution_value_fn)
        )

        # internal objective
        raw_sol.metadata["makespan"] = solution_value_fn(
            self.get_global_makespan_variable()
        )

        return raw_sol

    def include_constraint_on_cumulative_resource(
        self, resource: CumulativeResource
    ) -> bool:
        """Whether the cp model should take into account the constraint on the given cumulative resource.

        The constraints on skills as cumulative resources and on number of employees are to be added
        according to `redundant_skill_cumulative` and `redundant_worker_cumulative` hyperparameters.

        Args:
            resource:

        Returns:

        """
        if resource == NB_EMPLOYEES_LB:
            return self._redundant_worker_cumulative
        else:
            return super().include_constraint_on_cumulative_resource(resource)

    def init_model(self, **kwargs: Any) -> None:
        if self.problem.is_preemptive():
            raise NotImplementedError()

        kwargs = self.complete_with_default_hyperparameters(kwargs)

        # redundant cumulative resources to consider
        self.add_redundant_skill_cumulative_constraints = kwargs[
            "redundant_skill_cumulative"
        ]
        self._redundant_worker_cumulative = kwargs["redundant_worker_cumulative"]

        # additional constraints (we solve a subproblem)
        # allocation
        self.at_most_one_unary_resource_per_task = kwargs.get(
            "one_worker_per_task", False
        )
        # skill
        self.use_exact_skill = kwargs.get("exact_skill", False)
        self.use_slack_for_skill = kwargs.get("slack_skill", False)
        super().init_model(**kwargs)

    def create_workload_variables(self):
        workload = {}
        for emp in self.problem.employees:
            workload[emp] = sum(
                [
                    # NB: we use duration of mode 1 instead of actual duration variable to avoid quadratic constraint
                    # (impossible in cpsat)
                    # the constraint is correct in single mode
                    self.problem.get_task_mode_duration(task=task, mode=1)
                    * is_allocated
                    for task in self.problem.tasks_list
                    for worker in self.problem.unary_resources_list
                    if not is_a_trivial_zero(
                        (
                            is_allocated
                            := self.get_task_unary_resource_is_present_variable(
                                task=task, unary_resource=worker
                            )
                        )
                    )
                ]
            )
        max_workload = self.cp_model.new_int_var(
            lb=0, ub=self.problem.horizon, name=f"max_workload"
        )
        min_workload = self.cp_model.new_int_var(
            lb=0, ub=self.problem.horizon, name=f"min_workload"
        )
        self.cp_model.add_max_equality(
            max_workload, [workload[emp] for emp in workload]
        )
        self.cp_model.add_min_equality(
            min_workload, [workload[emp] for emp in workload]
        )
        self.max_workload_var = max_workload
        self.min_workload_var = min_workload

    def create_total_cost_variable(self):
        self.total_cost_var = sum(
            int(10 * self.problem.employees[worker].salary)
            * is_allocated
            * self.duration_variables[task]
            for task in self.problem.tasks_list
            for worker in self.problem.unary_resources_list
            if not is_a_trivial_zero(
                (
                    is_allocated := self.get_task_unary_resource_is_present_variable(
                        task=task, unary_resource=worker
                    )
                )
            )
        )
