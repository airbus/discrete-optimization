#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Generic

from discrete_optimization.generic_tasks_tools.allocation import UnaryResource
from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.exclusions import ExclusionResource
from discrete_optimization.generic_tasks_tools.non_renewable_resource import (
    NonRenewableResource,
)
from discrete_optimization.generic_tasks_tools.objectives.objective_computer import (
    ObjectiveComputer,
)
from discrete_optimization.generic_tasks_tools.skill import (
    NonSkillCumulativeResource,
    Skill,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.typing import LinearExpr

if TYPE_CHECKING:
    from discrete_optimization.generic_tasks_tools.solvers.cp.base.auto import (
        GenericSchedulingAutoCpSolver,
    )


class ObjectiveModelerCp(
    Generic[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ],
    ABC,
):
    objective_computer: ObjectiveComputer
    solver: GenericSchedulingAutoCpSolver[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ]

    def __init__(
        self,
        solver: GenericSchedulingAutoCpSolver[
            Task,
            UnaryResource,
            Skill,
            NonSkillCumulativeResource,
            NonRenewableResource,
            ExclusionResource,
        ],
        objective_computer: ObjectiveComputer,
    ) -> None:
        self.objective_computer = objective_computer
        self.solver = solver

    @abstractmethod
    def get_objective_expr(self) -> LinearExpr: ...
