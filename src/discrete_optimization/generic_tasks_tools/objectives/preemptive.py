#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from discrete_optimization.generic_tasks_tools.generic_scheduling_utils import Objective
from discrete_optimization.generic_tasks_tools.objectives.objective_computer import (
    ObjectiveComputer,
)
from discrete_optimization.generic_tasks_tools.preemptive import (
    SchedulingPreemptiveProblem,
    SchedulingPreemptiveSolution,
)
from discrete_optimization.generic_tasks_tools.scheduling import (
    Task,
)


class NbPreemptionsObjectiveComputer(ObjectiveComputer[Task]):
    problem: SchedulingPreemptiveProblem[Task]

    @staticmethod
    def get_objective_name() -> str:
        return Objective.NB_PREEMPTIONS

    def compute_objective(self, solution: SchedulingPreemptiveSolution[Task]) -> int:
        return solution.get_total_nb_preemptions()
