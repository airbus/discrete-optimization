#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from typing import Generic

from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.precedence_scheduling import (
    PrecedenceSchedulingProblem,
    PrecedenceSchedulingSolution,
)
from discrete_optimization.generic_tasks_tools.timewindow import (
    TimewindowProblem,
    TimewindowSolution,
)


class PrecedenceSchedulingTimeWindowProblem(
    PrecedenceSchedulingProblem[Task], TimewindowProblem[Task], Generic[Task]
):
    """Base class for scheduling problems with precedence and time windows constraints.

    Sufficient to apply CPM on it.


    """

    ...


class PrecedenceSchedulingTimeWindowSolution(
    PrecedenceSchedulingSolution[Task], TimewindowSolution[Task], Generic[Task]
): ...
