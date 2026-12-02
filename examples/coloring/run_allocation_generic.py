#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
import logging

from discrete_optimization.coloring.parser import get_data_available, parse_file
from discrete_optimization.coloring.solvers.generic_cp import (
    ColoringAutoCpmpyImplSolver,
    ColoringAutoCpSatImplSolver,
    ColoringAutoOptalImplSolver,
)
from discrete_optimization.generic_tools.callbacks.early_stoppers import (
    ObjectiveGapStopper,
)
from discrete_optimization.generic_tools.callbacks.loggers import (
    ProblemEvaluateLogger,
)
from discrete_optimization.generic_tools.callbacks.stats_retrievers import (
    BasicStatsCallback,
)
from discrete_optimization.generic_tools.cp_tools import ParametersCp
from discrete_optimization.generic_tools.hub_solver.optal.optalcp_tools import (
    optalcp_available,
)

logging.basicConfig(level=logging.INFO)


def generic_scheduling_solver_cls_kwargs_check(
    cp_framework, optal_preview_only: bool = False
):
    p = ParametersCp.default_cpsat()
    kwargs = {
        "time_limit": 100,
        "parameters_cp": p,
    }
    check_solution = True
    match cp_framework:
        case "cpsat":
            cls = ColoringAutoCpSatImplSolver
            kwargs["ortools_cpsat_solver_kwargs"] = {"log_search_progress": True}
        case "cpmpy":
            cls = ColoringAutoCpmpyImplSolver
            kwargs["verbose"] = True
        case "optal":
            if not optalcp_available:
                raise Exception("Install optal cp")
            cls = ColoringAutoOptalImplSolver
            if optal_preview_only:
                kwargs["do_not_retrieve_solutions"] = True
                check_solution = False
        case _:
            raise NotImplementedError()

    return cls, kwargs, check_solution


def run_via_generic(cp_framework: str = "cpsat"):
    file = [f for f in get_data_available() if "gc_250_5" in f][0]
    problem = parse_file(file)
    cls, kwargs, _ = generic_scheduling_solver_cls_kwargs_check(cp_framework)
    solver = cls(problem=problem)
    solver.init_model()
    res = solver.solve(
        callbacks=[
            ObjectiveGapStopper(0, 0),
            ProblemEvaluateLogger(
                step_verbosity_level=logging.INFO, end_verbosity_level=logging.INFO
            ),
            BasicStatsCallback(),
        ],
        **kwargs,
    )
    sol = res[-1][0]
    print(problem.satisfy(sol), problem.evaluate(sol))


if __name__ == "__main__":
    run_via_generic("cpsat")
