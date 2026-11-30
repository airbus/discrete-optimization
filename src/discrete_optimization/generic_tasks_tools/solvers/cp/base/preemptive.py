#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.preemptive import (
    SchedulingPreemptiveProblem,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.scheduling import (
    SchedulingCpSolver,
)


class SchedulingPreemptiveCpSolver(SchedulingCpSolver[Task]):
    """Mixin for cp solvers handling preemptive scheduling problems."""

    problem: SchedulingPreemptiveProblem[Task]

    ...
