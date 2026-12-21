#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.


import pytest

from discrete_optimization.generic_tasks_tools.generic_scheduling_impl import (
    GenericSchedulingImplSolution,
)
from discrete_optimization.generic_tools.callbacks.early_stoppers import (
    NbIterationStopper,
)
from discrete_optimization.generic_tools.cp_tools import ParametersCp
from discrete_optimization.rcpsp_resource_dependent.generator import (
    DependencyStrategy,
    generate_resource_dependent_problem,
)
from discrete_optimization.rcpsp_resource_dependent.transformations.generic_scheduling_impl import (
    RcpspResourceDependentToGenericSchedulingTransformation,
)


@pytest.mark.parametrize(
    "dependency_strategy",
    [
        DependencyStrategy.PREDECESSOR_BASED,
        DependencyStrategy.RESOURCE_CONTENTION,
        DependencyStrategy.RANDOM,
        DependencyStrategy.MIXED,
    ],
)
def test_solve_via_generic(
    base_rcpsp_problem,
    dependency_strategy,
    generic_solver_cls,
    generic_solver_kwargs,
    generic_solver_check_solution,
):
    # Generate resource-dependent problem
    problem = generate_resource_dependent_problem(
        base_problem=base_rcpsp_problem,
        dependency_strategy=dependency_strategy,
        dependency_probability=0.4,
        variation_factor=0.3,
        seed=42,
    )
    transfo = RcpspResourceDependentToGenericSchedulingTransformation()
    generic_problem = transfo.transform_problem(source_problem=problem)
    parameters_cp = ParametersCp.default()
    solver = generic_solver_cls(generic_problem)
    solver.init_model()
    generic_solution: GenericSchedulingImplSolution = solver.solve(
        parameters_cp=parameters_cp,
        time_limit=10,
        callbacks=[NbIterationStopper(1)],
        **generic_solver_kwargs,
    ).get_best_solution()
    if generic_solver_check_solution:
        solution = transfo.back_transform_solution(
            generic_solution, source_problem=problem
        )
        assert problem.satisfy(solution)


@pytest.mark.parametrize(
    "dependency_strategy",
    [
        DependencyStrategy.PREDECESSOR_BASED,
        DependencyStrategy.RESOURCE_CONTENTION,
        DependencyStrategy.RANDOM,
        DependencyStrategy.MIXED,
    ],
)
def test_solve_via_generic_with_preemption(
    base_rcpsp_problem,
    dependency_strategy,
    generic_solver_cls,
    generic_solver_kwargs,
    generic_solver_check_solution,
    update_as_preemptible_fn,
):
    # Generate resource-dependent problem
    problem = generate_resource_dependent_problem(
        base_problem=base_rcpsp_problem,
        dependency_strategy=dependency_strategy,
        dependency_probability=0.4,
        variation_factor=0.3,
        seed=42,
    )
    transfo = RcpspResourceDependentToGenericSchedulingTransformation()
    generic_problem = transfo.transform_problem(source_problem=problem)
    update_as_preemptible_fn(generic_problem)
    assert generic_problem.has_preemptible_tasks()
    parameters_cp = ParametersCp.default()
    solver = generic_solver_cls(generic_problem)
    solver.init_model()
    generic_solution: GenericSchedulingImplSolution = solver.solve(
        parameters_cp=parameters_cp,
        time_limit=20,
        callbacks=[NbIterationStopper(1)],
        **generic_solver_kwargs,
    ).get_best_solution()
    if generic_solver_check_solution:
        assert generic_problem.satisfy(generic_solution)
        assert generic_solution.get_total_nb_preemptions() > 0
