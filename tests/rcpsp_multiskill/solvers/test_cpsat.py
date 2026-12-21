#  Copyright (c) 2024-2025 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
import logging
import random

import numpy as np
import pytest

from discrete_optimization.generic_tasks_tools.enums import StartOrEnd
from discrete_optimization.generic_tools.callbacks.early_stoppers import (
    NbIterationStopper,
)
from discrete_optimization.generic_tools.cp_tools import ParametersCp
from discrete_optimization.generic_tools.enums import SignEnum
from discrete_optimization.rcpsp_multiskill.parser_imopse import (
    get_data_available,
    parse_file,
)
from discrete_optimization.rcpsp_multiskill.problem import MultiskillRcpspSolution
from discrete_optimization.rcpsp_multiskill.solvers.cpsat import (
    CpSatMultiskillRcpspSolver,
)


def test_imopse_cpsat():
    file = [f for f in get_data_available() if "100_5_64_9.def" in f][0]
    model, _ = parse_file(file, max_horizon=1000)
    cp_model = CpSatMultiskillRcpspSolver(
        problem=model,
    )
    cp_model.init_model(
        one_worker_per_task=True,
    )
    p = ParametersCp.default_cpsat()
    res = cp_model.solve(
        parameters_cp=p, time_limit=20, callbacks=[NbIterationStopper(1)]
    )
    solution: MultiskillRcpspSolution = res.get_best_solution_fit()[0]
    assert model.satisfy(solution)


@pytest.mark.parametrize(
    "one_worker_per_task, one_skill_per_task, exact_skill, slack_skill, use_energy_constraints, redundant_skill_cumulative",
    [
        (False, False, False, False, False, False),
        (False, False, False, False, False, True),
        (True, False, False, False, False, False),
        (True, False, False, False, True, False),
        (False, True, False, False, False, False),
        (False, True, True, False, False, False),
        (False, True, True, True, False, False),
        (False, False, True, True, False, False),
        (True, False, True, True, False, False),
    ],
)
def test_imopse_cpsat_w_non_renewable_n_cumulative_resource(
    one_worker_per_task,
    one_skill_per_task,
    exact_skill,
    slack_skill,
    use_energy_constraints,
    redundant_skill_cumulative,
):
    file = [f for f in get_data_available() if "100_5_64_9.def" in f][0]
    model, _ = parse_file(file, max_horizon=1000)
    model.only_one_skill_per_task = one_skill_per_task

    solver = CpSatMultiskillRcpspSolver(
        problem=model,
    )
    solver.init_model(
        one_worker_per_task=one_worker_per_task,
        exact_skill=exact_skill,
        slack_skill=slack_skill,
        use_energy_constraints=use_energy_constraints,
        redundant_skill_cumulative=redundant_skill_cumulative,
    )
    print(len(solver.cp_model.proto.constraints))
    p = ParametersCp.default_cpsat()
    res = solver.solve(
        parameters_cp=p, time_limit=20, callbacks=[NbIterationStopper(1)]
    )
    solution: MultiskillRcpspSolution = res.get_best_solution_fit()[0]
    assert model.satisfy(solution)
    # more assert according to modeling options
    if one_worker_per_task:
        assert all(
            len(allocated) <= 1 for allocated in solution.employee_usage.values()
        )
    if one_skill_per_task:
        assert all(
            all(len(skills_used) == 1 for skills_used in allocated.values())
            for allocated in solution.employee_usage.values()
        )
    assert solution.check_skill_constraints(
        exact=exact_skill, slack=5 if slack_skill else 0
    )

    # add resources that should change schedule and mode choice
    task = model.tasks_list[0]
    t = solution.get_start_time(task)
    print(t)
    assert solution.get_mode(task) == 1
    calendar = [2] * model.horizon
    calendar[t] = 1
    model.non_renewable_resources = {"R0"}
    model.resources_availability = {"R0": [1], "R1": calendar}
    model.resources_set = set(model.resources_availability)
    model.partial_preemption_data = None
    model.always_releasable_resources = None
    model.never_releasable_resources = None
    # resource R1 not available at previous starting time
    model.mode_details[task][1]["R1"] = 2
    # new mode ok
    model.mode_details[task][2] = dict(model.mode_details[task][1])
    model.mode_details[task][2]["R0"] = 1
    # previous mode ko
    model.mode_details[task][1]["R0"] = 2
    model.update_problem()
    solver = CpSatMultiskillRcpspSolver(
        problem=model,
    )
    solver.init_model(
        one_worker_per_task=one_worker_per_task,
        exact_skill=exact_skill,
        slack_skill=slack_skill,
        use_energy_constraints=use_energy_constraints,
        redundant_skill_cumulative=redundant_skill_cumulative,
    )
    p = ParametersCp.default_cpsat()
    res = solver.solve(
        parameters_cp=p, time_limit=20, callbacks=[NbIterationStopper(1)]
    )
    solution: MultiskillRcpspSolution = res.get_best_solution_fit()[0]
    assert model.satisfy(solution)
    assert solution.get_start_time(task) != t
    assert solution.get_mode(task) == 2


def test_imopse_cpsat_with_calendar(caplog):
    """
    To test some part of the cp model relative to calendar handling
    """
    file = [f for f in get_data_available() if "100_5_64_9.def" in f][0]
    model, _ = parse_file(file, max_horizon=1000)
    for emp in model.employees:
        model.employees[emp].calendar_employee = np.array(
            model.employees[emp].calendar_employee
        )
        model.employees[emp].calendar_employee[5:10] = 0
    model.update_problem()
    cp_model = CpSatMultiskillRcpspSolver(
        problem=model,
    )
    cp_model.init_model(
        one_worker_per_task=True,
    )
    p = ParametersCp.default_cpsat()
    res = cp_model.solve(
        parameters_cp=p, time_limit=20, callbacks=[NbIterationStopper(1)]
    )
    solution = res.get_best_solution_fit()[0]
    assert model.satisfy(solution)

    # tweak calendar to make fail the satisfy
    # find employee used in a task
    employee_task_found = False
    for employee in model.employees_list:
        for task, task_employees in solution.employee_usage.items():
            if employee in task_employees:
                employee_task_found = True
                break
        if employee_task_found:
            break
    # make employee unavailable at task start
    start = solution.get_start_time(task)
    model.employees[employee].calendar_employee[start] = 0
    model.update_problem()

    with caplog.at_level(logging.DEBUG):
        assert not model.satisfy(solution)

    assert "Violations on calendar resource capacities" in caplog.text
    assert f"resource '{employee}'" in caplog.text
    assert f"at time {start}" in caplog.text


@pytest.fixture()
def problem():
    file = [f for f in get_data_available() if "100_5_64_9.def" in f][0]
    problem, _ = parse_file(file, max_horizon=1000)
    for emp in problem.employees:
        problem.employees[emp].calendar_employee = np.array(
            problem.employees[emp].calendar_employee
        )
        problem.employees[emp].calendar_employee[5:10] = 0
    problem.update_problem()
    return problem


@pytest.fixture()
def solver(problem):
    return CpSatMultiskillRcpspSolver(
        problem=problem,
    )


@pytest.fixture()
def problem_multimode(problem):
    task = 2
    old_mode = 1
    new_mode = 2
    new_details = dict(problem.mode_details[task][old_mode])
    new_details["duration"] *= 10
    new_details["Q8"] = 2
    problem.mode_details[task][new_mode] = new_details
    problem.update_problem()
    return problem


@pytest.fixture
def random_seed():
    random.seed(0)
    np.random.seed(0)


@pytest.mark.parametrize(
    "task, start_or_end, sign , time",
    [
        (2, StartOrEnd.START, SignEnum.UEQ, 600),
    ],
)
def test_task_constraint(problem, solver, task, start_or_end, sign, time):
    sol: MultiskillRcpspSolution = solver.solve(
        callbacks=[NbIterationStopper(nb_iteration_max=1)]
    ).get_best_solution()

    # before adding the constraint, not already satisfied
    assert not sol.constraint_on_task_satisfied(
        task=task, start_or_end=start_or_end, sign=sign, time=time
    )
    # add constraint: should be now satisfied
    cstrs = solver.add_constraint_on_task(
        task=task, start_or_end=start_or_end, sign=sign, time=time
    )
    sol = solver.solve(
        callbacks=[NbIterationStopper(nb_iteration_max=1)]
    ).get_best_solution()
    assert sol.constraint_on_task_satisfied(
        task=task, start_or_end=start_or_end, sign=sign, time=time
    )
    # check constraints can be effectively removed
    solver.remove_constraints(cstrs)
    sol = solver.solve(
        callbacks=[NbIterationStopper(nb_iteration_max=1)]
    ).get_best_solution()
    assert not sol.constraint_on_task_satisfied(
        task=task, start_or_end=start_or_end, sign=sign, time=time
    )


def test_constraint_nb_allocation_changes(problem):
    solver = CpSatMultiskillRcpspSolver(
        problem=problem,
    )
    res = solver.solve(callbacks=[NbIterationStopper(nb_iteration_max=5)])
    print(len(res))
    ref: MultiskillRcpspSolution = res.get_best_solution()
    sol: MultiskillRcpspSolution
    for sol, _ in res:
        print(sol.compute_nb_allocation_changes(ref))
    sol, _ = res[0]
    nb_changes_max = 1
    assert sol.compute_nb_allocation_changes(ref) > nb_changes_max
    sol = solver.solve(
        callbacks=[NbIterationStopper(nb_iteration_max=1)]
    ).get_best_solution()
    assert sol.compute_nb_allocation_changes(ref) > nb_changes_max
    solver.add_constraint_on_nb_allocation_changes(ref=ref, nb_changes=nb_changes_max)
    sol, _ = solver.solve(callbacks=[NbIterationStopper(nb_iteration_max=1)])[0]
    assert sol.compute_nb_allocation_changes(ref) <= nb_changes_max


def test_constraint_same_allocation_as_ref(problem):
    solver = CpSatMultiskillRcpspSolver(
        problem=problem,
    )
    res = solver.solve(callbacks=[NbIterationStopper(nb_iteration_max=5)])
    print(len(res))
    ref: MultiskillRcpspSolution = res.get_best_solution()
    sol: MultiskillRcpspSolution
    for sol, _ in res:
        print(sol.compute_nb_allocation_changes(ref))
    nb_changes_max = 1
    sol = solver.solve(
        callbacks=[NbIterationStopper(nb_iteration_max=1)]
    ).get_best_solution()
    assert sol.compute_nb_allocation_changes(ref) > nb_changes_max
    constraints = solver.add_constraint_same_allocation_as_ref(ref=ref)
    sol = solver.solve(
        callbacks=[NbIterationStopper(nb_iteration_max=1)]
    ).get_best_solution()
    assert sol.check_same_allocation_as_ref(ref)

    task = 101
    employee = 3
    tasks_subset = [t for t in problem.tasks_list if t != task]
    subresources = [e for e in problem.unary_resources_list if e != employee]

    solver.remove_constraints(constraints)
    solver.add_constraint_same_allocation_as_ref(
        ref, tasks=tasks_subset, unary_resources=subresources
    )
    solver.add_constraint_on_task_unary_resource_allocation(
        task=task,
        unary_resource=employee,
        used=not (ref.is_allocated(task=task, unary_resource=employee)),
    )
    sol = solver.solve(
        callbacks=[NbIterationStopper(nb_iteration_max=1)]
    ).get_best_solution()
    assert sol.check_same_allocation_as_ref(
        ref, tasks=tasks_subset, unary_resources=subresources
    )
    assert not sol.check_same_allocation_as_ref(ref)


def test_constraint_nb_usages(problem):
    solver = CpSatMultiskillRcpspSolver(
        problem=problem,
    )
    sol: MultiskillRcpspSolution = solver.solve(
        callbacks=[NbIterationStopper(nb_iteration_max=1)]
    ).get_best_solution()
    nb_usages_total = sol.compute_nb_unary_resource_usages()
    solver.add_constraint_on_total_nb_usages(sign=SignEnum.UP, target=nb_usages_total)
    sol = solver.solve(
        callbacks=[NbIterationStopper(nb_iteration_max=1)]
    ).get_best_solution()
    assert sol.compute_nb_unary_resource_usages() > nb_usages_total

    unary_resource = 3
    nb_usages = sol.compute_nb_unary_resource_usages(unary_resources=(unary_resource,))
    solver.add_constraint_on_unary_resource_nb_usages(
        sign=SignEnum.UP, target=nb_usages, unary_resource=unary_resource
    )
    sol = solver.solve(
        callbacks=[NbIterationStopper(nb_iteration_max=1)]
    ).get_best_solution()
    assert (
        sol.compute_nb_unary_resource_usages(unary_resources=(unary_resource,))
        > nb_usages
    )


def test_objective_global_makespan(problem):
    solver = CpSatMultiskillRcpspSolver(
        problem=problem,
    )
    solver.init_model()

    objective = solver.get_global_makespan_variable()
    solver.minimize_variable(objective)
    sol: MultiskillRcpspSolution
    sol, _ = solver.solve(callbacks=[NbIterationStopper(nb_iteration_max=1)])[-1]
    assert solver.solver.ObjectiveValue() == sol.get_max_end_time()


def test_objective_tasks_subset_makespan(problem):
    solver = CpSatMultiskillRcpspSolver(
        problem=problem,
    )
    solver.init_model()
    tasks_subset = [2, 3]

    objective = solver.get_tasks_subset_makespan_variable(tasks_subset)
    solver.minimize_variable(objective)
    sol: MultiskillRcpspSolution
    sol, _ = solver.solve(callbacks=[NbIterationStopper(nb_iteration_max=1)])[-1]
    assert solver.solver.ObjectiveValue() == max(
        sol.get_end_time(task) for task in tasks_subset
    )


def test_objective_tasks_subset_sum_starts(problem):
    solver = CpSatMultiskillRcpspSolver(
        problem=problem,
    )
    solver.init_model()
    tasks_subset = [2, 3]
    objective = solver.get_tasks_subset_sum_start_time_variable(tasks_subset)
    solver.minimize_variable(objective)
    sol: MultiskillRcpspSolution
    sol, _ = solver.solve(callbacks=[NbIterationStopper(nb_iteration_max=1)])[-1]
    assert solver.solver.ObjectiveValue() == sum(
        sol.get_start_time(task) for task in tasks_subset
    )


def test_objective_tasks_subset_sum_ends(problem):
    solver = CpSatMultiskillRcpspSolver(
        problem=problem,
    )
    solver.init_model()
    tasks_subset = [2, 3]
    objective = solver.get_tasks_subset_sum_end_time_variable(tasks_subset)
    solver.minimize_variable(objective)
    sol: MultiskillRcpspSolution
    sol, _ = solver.solve(callbacks=[NbIterationStopper(nb_iteration_max=1)])[-1]
    assert solver.solver.ObjectiveValue() == sum(
        sol.get_end_time(task) for task in tasks_subset
    )


def test_objective_nb_tasks_allocated(problem):
    solver = CpSatMultiskillRcpspSolver(
        problem=problem,
    )
    solver.init_model()
    objective = -solver.get_nb_tasks_allocated_variable()
    solver.minimize_variable(objective)
    sol: MultiskillRcpspSolution
    sol, _ = solver.solve(callbacks=[NbIterationStopper(nb_iteration_max=1)])[-1]
    assert solver.solver.ObjectiveValue() == -sum(
        max(
            sol.is_allocated(task, unary_resource)
            for unary_resource in problem.unary_resources_list
        )
        for task in problem.tasks_list
    )


def test_objective_nb_unary_resources_used(problem):
    solver = CpSatMultiskillRcpspSolver(
        problem=problem,
    )
    solver.init_model()
    objective = solver.get_nb_unary_resources_used_variable()
    solver.minimize_variable(objective)
    sol: MultiskillRcpspSolution
    sol, _ = solver.solve(callbacks=[NbIterationStopper(nb_iteration_max=1)])[-1]
    assert solver.solver.ObjectiveValue() == sum(
        max(sol.is_allocated(task, unary_resource) for task in problem.tasks_list)
        for unary_resource in problem.unary_resources_list
    )


def test_constraint_multimode(problem_multimode, random_seed):
    problem = problem_multimode
    assert problem.is_multimode
    solver = CpSatMultiskillRcpspSolver(
        problem=problem,
    )
    sol = solver.solve(
        callbacks=[NbIterationStopper(nb_iteration_max=1)],
        parameters_cp=ParametersCp.default(),
    ).get_best_solution()
    task = 2
    mode = 2
    assert not sol.get_mode(task) == mode

    solver.add_constraint_on_task_mode(task, mode)
    sol = solver.solve(
        callbacks=[NbIterationStopper(nb_iteration_max=1)]
    ).get_best_solution()
    assert sol.get_mode(task) == mode

    task_nok = 3
    mode_nok = 2
    with pytest.raises(ValueError):
        solver.add_constraint_on_task_mode(task_nok, mode_nok)
