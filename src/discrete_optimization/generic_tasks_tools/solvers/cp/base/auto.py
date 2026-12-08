#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from __future__ import annotations

import logging
from abc import abstractmethod
from collections.abc import Callable
from typing import Any, Generic, Iterable, Optional, Union

import networkx as nx

from discrete_optimization.generic_tasks_tools.allocation import UnaryResource
from discrete_optimization.generic_tasks_tools.enums import (
    AbsentValue,
    MinOrMax,
    StartOrEnd,
)
from discrete_optimization.generic_tasks_tools.exclusions import ExclusionResource
from discrete_optimization.generic_tasks_tools.generic_scheduling import (
    CumulativeResource,
    GenericSchedulingSolution,
    Resource,
)
from discrete_optimization.generic_tasks_tools.generic_scheduling_utils import (
    RawSolution,
    SubTaskVariable,
    TaskVariable,
)
from discrete_optimization.generic_tasks_tools.multimode import SinglemodeProblem
from discrete_optimization.generic_tasks_tools.non_renewable_resource import (
    NonRenewableResource,
)
from discrete_optimization.generic_tasks_tools.scheduling import (
    Task,
)
from discrete_optimization.generic_tasks_tools.skill import (
    NonSkillCumulativeResource,
    Skill,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.calendar_preemptive import (
    ModelingCalendarPreemptive,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.generic_scheduling import (
    GenericSchedulingCpSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.multimode_preemptive import (
    SinglemodePreemptiveCpSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.objectives.objective_modeler import (
    ObjectiveModelerCp,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.objectives.utils import (
    mapping_computer_to_modeler,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.typing import (
    CpVar,
    IntervalVar,
    LinearExpr,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.utils import (
    ModeToValueModeling,
    create_variable_function_of_mode_on_solver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.utils import is_a_trivial_zero
from discrete_optimization.generic_tasks_tools.utils import optional_override
from discrete_optimization.generic_tools.do_problem import (
    ModeOptim,
    Solution,
)
from discrete_optimization.generic_tools.do_solver import WarmstartMixin
from discrete_optimization.generic_tools.hyperparameters.hyperparameter import (
    CategoricalHyperparameter,
    EnumHyperparameter,
)
from discrete_optimization.generic_tools.result_storage.result_storage import (
    ResultStorage,
)

logger = logging.getLogger(__name__)

AnyResource = NonRenewableResource | UnaryResource | Skill | NonSkillCumulativeResource


class GenericSchedulingAutoCpSolver(
    GenericSchedulingCpSolver[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ],
    WarmstartMixin,
    Generic[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ],
):
    """Generic cp solver for scheduling problems (with or without allocation).

    The needed variables are automatically created, with common constraints (precedence, resource capacity).
    The objective is set to match the problem objective according to its list of objective computers.

    This solver class needs still to be derived to create a solution from the proper class.
    You will need at least to implement the conversion from the task variables to the actual solution object.

    If custom constraints are needed, override `init_model()`.
    If a custom objective is needed,
    - if the original problem was using the CustomObjectiveComputer` class, implement `get_custom_objective_expr()`
    which will be used to translate the custom objective
    - or simply override `init_model()` by setting the objective "a la mano".

    """

    hyperparameters = [
        CategoricalHyperparameter(
            name="avoid_interval_optional_for_unary_resources",
            choices=[True, False],
            default=False,
        ),
        CategoricalHyperparameter(
            name="avoid_interval_optional_for_cumulative_resources",
            choices=[True, False],
            default=True,
        ),
        CategoricalHyperparameter(
            name="add_redundant_skill_cumulative_constraints",
            choices=[True, False],
            default=False,
        ),
        CategoricalHyperparameter(
            name="use_cpm_for_task_bounds", choices=[True, False], default=False
        ),
        CategoricalHyperparameter(
            name="duplicate_start_var_per_mode",
            choices=[True, False],
            default=False,
            depends_on=("avoid_interval_optional_for_cumulative_resources", [False]),
        ),
        CategoricalHyperparameter(
            name="use_energy_constraints", choices=[True, False], default=False
        ),
        CategoricalHyperparameter(
            name="keep_only_most_nested_energy_constraints",
            choices=[True, False],
            default=True,
            depends_on=("use_energy_constraints", [True]),
        ),
        EnumHyperparameter(
            name="demand_non_renewable_modeling",
            enum=ModeToValueModeling,
            default=ModeToValueModeling.ENFORCE_IF,
        ),
        EnumHyperparameter(
            name="demand_cumulative_modeling",
            enum=ModeToValueModeling,
            default=ModeToValueModeling.ENFORCE_IF,
        ),
    ]
    # Flag for allocation solver without scheduling (default to False)
    no_scheduling = False
    # Task start/end bounds settings
    use_cpm_for_task_bounds = False
    """Flag telling whether cpm should be used to refine task bounds."""
    use_cpm_for_subtask_bounds = True
    """Flag telling whether cpm should be used to refine subtask bounds."""
    # Multimode settings
    duplicate_start_var_per_mode = False
    """Whether adding a start variable for each task mode."""
    # Energy constraints settings
    use_energy_constraints = False
    """Whether using energy constraints."""
    keep_only_most_nested_energy_constraints = True
    """Whether to keep only most nested subgraphs for energy constraints."""
    # Calendar constraints settings
    avoid_interval_optional_for_cumulative_resources: bool = True
    """Whether using task intervals + demand vars or optional intervals depending on is_present[unary_resource] in cumulative/no_overlap constraints."""
    avoid_interval_optional_for_unary_resources: bool = False
    """Whether using task intervals + is_present(unary_resource) as demand variables or optional intervals depending on is_present(unary_resource) in cumulative/no_overlap constraints."""
    add_redundant_skill_cumulative_constraints = False
    """Whether adding redundant calendar cumulative constraints on skills.

    These constraints are redundant with the calendar constraints on unary_resources
    as the calendar for a skill is deduce from unary_resource calendars.

    """
    add_cumulative_approximation_nb_unary_resource_used = False
    create_present_task_variables_for_all_tasks = False
    """
    Either creating present var for all task (not only for optional tasks)
    """
    logging_objectives: bool = False

    # cp variables
    start_or_end_variables: dict[tuple[Task, int, StartOrEnd], LinearExpr]
    i_last_subtask: dict[Task, int]
    nb_subtasks: dict[Task, int]
    subtask_is_present: dict[tuple[Task, int], LinearExpr]
    duration_variables: dict[Task, LinearExpr]
    subtask_duration_variables: dict[tuple[Task, int], LinearExpr]
    active_duration_variables: dict[Task, LinearExpr]
    subtask_interval_variables = dict[tuple[Task, int], IntervalVar]
    modes_is_present: dict[Task, dict[int, LinearExpr]]
    modes_intervals: dict[tuple[Task, int, int], IntervalVar]
    modes_start_variables: dict[tuple[Task, int, int], LinearExpr]
    allocation_is_present: dict[tuple[Task, int, UnaryResource], LinearExpr]
    allocation_intervals: dict[tuple[Task, int, UnaryResource], IntervalVar]
    skill_variables: dict[tuple[Task, int, UnaryResource], dict[Skill, LinearExpr]]
    energy_variables: dict[tuple[Task, AnyResource], LinearExpr]
    task_is_scheduled: dict[Task, LinearExpr]
    all_used_variables: dict[AnyResource, LinearExpr]
    """Variables tracking whether a (unary, cumulative, or non-renewable) resource has been used at least once."""
    all_used_variables_created = False
    """Flag telling whether 'all_used_variables' have been created"""
    resource_level_variables: dict[AnyResource, LinearExpr]
    """Variables tracking level (capacity needed) of each (unary, cumulative, or non-renewable) resource."""
    resource_level_variables_created = False
    """Flag telling whether 'resource_level_variables' have been created"""
    demand_cumulative_modeling: ModeToValueModeling = ModeToValueModeling.ENFORCE_IF
    demand_non_renewable_modeling: ModeToValueModeling = ModeToValueModeling.ENFORCE_IF
    """Specify how the demand vars are defined with the modes"""
    calendar_preemptive_modeling: ModelingCalendarPreemptive = (
        ModelingCalendarPreemptive.INDICATOR
    )

    list_obj_modeler_weight: list[tuple[ObjectiveModelerCp, float]]
    dict_objective_expr: dict[str, LinearExpr]

    @property
    def needs_duration_variables(self) -> bool:
        """Whether the task duration variables are needed by the model.

        Default implementation, returns True if
        - the problem is an allocation one (at least one unary resource) and use optional intervals for correspondant cumulative/nooverlap constraints,
        - or need task intervals (according to `self.needs_task_interval`)

        If additional custom constraints require them, override it.

        """
        return not self.no_scheduling and (
            self.needs_task_intervals
            or (
                len(self.problem.unary_resources_list) > 0
                and not self.avoid_interval_optional_for_unary_resources
            )
            or (self.problem.has_any_calendar_preempted())
        )

    @property
    def needs_task_intervals(self) -> bool:
        """Whether the task interval variables are needed by the model.

        By default, these variables are needed only if we are not using the optional intervals for cumulative constraints.
        NB: Even if no cumulative resources are present, optional intervals per mode or task intervals are still needed
        to create the duration constraints between start and end.
        If additional custom constraints require them, override this property.

        """
        return not self.no_scheduling and (
            self.problem.has_preemptible_tasks()
            or (
                # no optional interval per mode created => task intervals needed for end-start=duration constraint
                self.avoid_interval_optional_for_cumulative_resources
            )
            or (
                # no optional interval per unary resource created => need task intervals if unary resources exist
                self.avoid_interval_optional_for_unary_resources
                and len(self.problem.unary_resources_list) > 0
            )
            or (
                # dependent cumulative consumption => task intervals needed for cumulative constraints
                self.problem.has_any_cumulative_consumption_dependent()
            )
        )

    def include_constraint_on_cumulative_resource(
        self, resource: CumulativeResource
    ) -> bool:
        """Whether the cp model should take into account the constraint on the given cumulative resource.

        Some problems define "redundant" cumulative resources that are computed from others.
        If you want to avoid adding redundant constraints in your model, please override this method.

        Args:
            resource:

        Returns:

        """
        if self.no_scheduling:
            # cumulative constraints have meaning only in a scheduling setting
            return False
        if resource in self.problem.skills_list:
            return self.add_redundant_skill_cumulative_constraints
        else:
            return True

    def compute_task_bounds(self) -> None:
        """Compute tighter bounds for tasks.

        - if `use_cpm_for_task_bounds`, propagate bounds forward and backward in the precedence by
        using the min possible duration for the task.
        - else only use min/max possible duration with 0, new_horizon (set by the solver in `self.get_makespan_upper_bound()`)

        """
        self.tasks_bounds = self.problem.compute_tighter_task_bounds(
            use_cpm=self.use_cpm_for_task_bounds,
            horizon=self.get_makespan_upper_bound(),
        )

    def compute_subtask_bounds(self) -> None:
        """Compute bounds for subtasks.

        - if `use_cpm_for_subtask_bounds`, propagate bounds forward and backward in the precedence by
        using the min possible duration for the subtask.
        - else only use task bounds + min possible task duration and subtask duration

        Note: here we model subtasks other than the first as 0-duration intervals when absent.


        """
        self.subtasks_bounds = self.problem.compute_subtasks_bounds(
            horizon=self.get_makespan_upper_bound(),
            tasks_bounds=self.tasks_bounds,
            absent_subtask_as_zero_duration=True,
            use_cpm_for_subtask_bounds=self.use_cpm_for_subtask_bounds,
        )

    def get_makespan_lower_bound(self) -> int:
        return self.problem.get_makespan_tighter_lower_bound(
            use_cpm=self.use_cpm_for_task_bounds,
            horizon=self.get_makespan_upper_bound(),
        )

    def get_subtask_start_or_end_lower_bound(
        self, task: Task, i_subtask: int, start_or_end: StartOrEnd
    ) -> int:
        """Get a lower bound on start or end of a given subtask.

        Use either the bounds given in `__init__()` or computed via `compute_subtasks_bounds()`.

        Args:
            task:
            i_subtask:
            start_or_end:

        Returns:

        """
        start_lower_bound, end_lower_bound, start_upper_bound, end_upper_bound = (
            self.subtasks_bounds[task][i_subtask]
        )
        match start_or_end:
            case StartOrEnd.START:
                return start_lower_bound
            case _:
                return end_lower_bound

    def get_subtask_start_or_end_upper_bound(
        self, task: Task, i_subtask: int, start_or_end: StartOrEnd
    ) -> int:
        """Get an upper bound on start or end of a given subtask.

        Use either the bounds given in `__init__()` or computed via `compute_subtasks_bounds()`.

        Args:
            task:
            i_subtask:
            start_or_end:

        Returns:

        """
        start_lower_bound, end_lower_bound, start_upper_bound, end_upper_bound = (
            self.subtasks_bounds[task][i_subtask]
        )
        match start_or_end:
            case StartOrEnd.START:
                return start_upper_bound
            case _:
                return end_upper_bound

    def init_model(
        self,
        tasks_bounds: Optional[dict[Task, tuple[int, int, int, int]]] = None,
        subtasks_bounds: Optional[dict[Task, list[tuple[int, int, int, int]]]] = None,
        use_cpm_for_task_bounds: Optional[bool] = None,
        use_cpm_for_subtask_bounds: Optional[bool] = None,
        avoid_interval_optional_for_unary_resources: Optional[bool] = None,
        avoid_interval_optional_for_cumulative_resources: Optional[bool] = None,
        duplicate_start_var_per_mode: Optional[bool] = None,
        use_energy_constraints: Optional[bool] = None,
        keep_only_most_nested_energy_constraints: Optional[bool] = None,
        add_redundant_skill_cumulative_constraints: Optional[bool] = None,
        demand_cumulative_modeling: Optional[ModeToValueModeling] = None,
        demand_non_renewable_modeling: Optional[ModeToValueModeling] = None,
        create_present_task_variables_for_all_tasks: Optional[bool] = None,
        calendar_preemptive_modeling: Optional[ModelingCalendarPreemptive] = None,
        logging_objectives: bool = None,
        **kwargs: Any,
    ) -> None:
        """Init cp model and reset stored variables if any."""
        super().init_model(**kwargs)
        if logging_objectives is not None:
            self.logging_objectives = logging_objectives
        # update default settings
        if create_present_task_variables_for_all_tasks is not None:
            self.create_present_task_variables_for_all_tasks = (
                create_present_task_variables_for_all_tasks
            )
        if add_redundant_skill_cumulative_constraints is not None:
            self.add_redundant_skill_cumulative_constraints = (
                add_redundant_skill_cumulative_constraints
            )
        if use_cpm_for_task_bounds is not None:
            self.use_cpm_for_task_bounds = use_cpm_for_task_bounds
        if use_cpm_for_subtask_bounds is not None:
            self.use_cpm_for_subtask_bounds = use_cpm_for_subtask_bounds
        if use_energy_constraints is not None:
            self.use_energy_constraints = use_energy_constraints
        if keep_only_most_nested_energy_constraints is not None:
            self.keep_only_most_nested_energy_constraints = (
                keep_only_most_nested_energy_constraints
            )
        if avoid_interval_optional_for_unary_resources is not None:
            self.avoid_interval_optional_for_unary_resources = (
                avoid_interval_optional_for_unary_resources
            )
        if avoid_interval_optional_for_cumulative_resources is not None:
            self.avoid_interval_optional_for_cumulative_resources = (
                avoid_interval_optional_for_cumulative_resources
            )
        if duplicate_start_var_per_mode is not None:
            self.duplicate_start_var_per_mode = duplicate_start_var_per_mode
        if demand_cumulative_modeling is not None:
            self.demand_cumulative_modeling = demand_cumulative_modeling
        if demand_non_renewable_modeling is not None:
            self.demand_non_renewable_modeling = demand_non_renewable_modeling
        if calendar_preemptive_modeling is not None:
            self.calendar_preemptive_modeling = calendar_preemptive_modeling
        # pre-compute (sub)tasks start/end bounds ?
        if subtasks_bounds is None:
            if tasks_bounds is None:
                self.compute_task_bounds()
            else:
                self.tasks_bounds = tasks_bounds
            self.compute_subtask_bounds()
        else:
            self.subtasks_bounds = subtasks_bounds
        self._reset_variables()
        self._create_variables()
        self._add_constraints()
        self._set_objective()

    def _reset_variables(self):
        """Forget about previous variables."""
        self.start_or_end_variables = {}
        self.i_last_subtask = {}
        self.nb_subtasks = {}
        self.duration_variables = {}
        self.subtask_duration_variables = {}
        self.active_duration_variables = {}
        self.subtask_interval_variables = {}
        self.subtask_is_present = {}
        self.task_is_scheduled = {}
        self.modes_is_present = {}
        self.modes_intervals = {}
        self.modes_start_variables = {}
        self.energy_variables = {}
        self.allocation_is_present = {}
        self.allocation_intervals = {}
        self.skill_variables = {}
        self.all_used_variables_created = False
        self.all_used_variables = {}
        self.resource_level_variables_created = False
        self.resource_level_variables = {}
        self.list_obj_modeler_weight = []

    def _create_variables(self):
        self._create_present_variables()
        self._create_subtasks_variables()
        self._create_mode_variables()
        if self.needs_duration_variables or self.needs_task_intervals:
            self._create_task_duration_and_interval_variables()
        self._create_allocation_variables()
        self._create_skill_variables()
        if self.use_energy_constraints:
            self._create_energy_variables()

    def _create_subtasks_variables(self):
        for task in self.problem.tasks_list:
            nb_max_subtasks = self.problem.get_nb_max_subtasks(task)
            self.i_last_subtask[task] = nb_max_subtasks - 1
            self.nb_subtasks[task] = nb_max_subtasks
            for i_subtask in range(nb_max_subtasks):
                # create is_present_subtask
                if i_subtask == 0:
                    # first subtask presence = task presence
                    if task in self.task_is_scheduled:
                        subtask_is_present = self.task_is_scheduled[task]
                    else:
                        subtask_is_present = True
                else:
                    # next subtask presence = non-zero duration subtask
                    subtask_is_present = self.create_bool_var(
                        f"is_present_subtask_{task}_{i_subtask}"
                    )
                self.subtask_is_present[(task, i_subtask)] = subtask_is_present

                if not self.no_scheduling:
                    # create start/end of subtask variables
                    for start_or_end in StartOrEnd:
                        # lower/upper bound
                        flat_intervals = [
                            self.get_subtask_start_or_end_lower_bound(
                                task=task,
                                i_subtask=i_subtask,
                                start_or_end=start_or_end,
                            ),
                            self.get_subtask_start_or_end_upper_bound(
                                task=task,
                                i_subtask=i_subtask,
                                start_or_end=start_or_end,
                            ),
                        ]
                        if task in self.task_is_scheduled:
                            # if optional task, add value 0 (when task is absent)
                            if flat_intervals[0] > 0:
                                flat_intervals = [0, 0] + flat_intervals
                        start_or_end_var = self.create_int_var_from_flat_intervals(
                            flat_intervals=flat_intervals,
                            name=f"{start_or_end.value}_{task}_{i_subtask}",
                        )
                        if task in self.task_is_scheduled:
                            self.add_implication(
                                ~self.task_is_scheduled[task], start_or_end_var == 0
                            )
                        self.start_or_end_variables[task, i_subtask, start_or_end] = (
                            start_or_end_var
                        )

                # In case of preemption, add min-duration constraints and constraints with previous tasks
                if i_subtask > 0:
                    # NB: could have only use last previous subtask instead of all previous subtasks
                    for i_previous_subtask in range(i_subtask):
                        previous_subtask_is_present = self.subtask_is_present[
                            (task, i_previous_subtask)
                        ]
                        if not (
                            isinstance(previous_subtask_is_present, bool)
                            and previous_subtask_is_present
                        ):
                            # we are not in the case previous task = first subtask of a mandatory task
                            self.add_implication(
                                ~previous_subtask_is_present, ~subtask_is_present
                            )

                    if not self.no_scheduling:
                        # absence => 0-duration subtask chained to previous one
                        self.add_implication(
                            ~subtask_is_present,
                            self.start_or_end_variables[
                                task, i_subtask, StartOrEnd.START
                            ]
                            == self.start_or_end_variables[
                                task, i_subtask - 1, StartOrEnd.END
                            ],
                        )
                        self.add_implication(
                            ~subtask_is_present,
                            self.start_or_end_variables[task, i_subtask, StartOrEnd.END]
                            == self.start_or_end_variables[
                                task, i_subtask - 1, StartOrEnd.END
                            ],
                        )
                        # min-duration
                        self.add_implication(
                            subtask_is_present,
                            self.start_or_end_variables[task, i_subtask, StartOrEnd.END]
                            - self.start_or_end_variables[
                                task, i_subtask, StartOrEnd.START
                            ]
                            >= self.problem.get_min_duration_per_subtask(task),
                        )
                        # min-timelag
                        self.add_implication(
                            subtask_is_present,
                            self.start_or_end_variables[
                                task, i_subtask, StartOrEnd.START
                            ]
                            - self.start_or_end_variables[
                                task, i_subtask - 1, StartOrEnd.END
                            ]
                            >= self.problem.get_min_timelag_between_subtasks(task),
                        )

            # add min-duration constraint for first subtask, only if preempted ie next subtask is present
            if nb_max_subtasks > 1 and not self.no_scheduling:
                self.add_implication(
                    self.subtask_is_present[(task, 1)],
                    self.start_or_end_variables[task, 0, StartOrEnd.END]
                    - self.start_or_end_variables[task, 0, StartOrEnd.START]
                    >= self.problem.get_min_duration_per_subtask(task),
                )

    def _create_task_duration_and_interval_variables(self):
        """Create task duration variables.

        Also add the interval constraint that tells duration = end - start

        """
        for task in self.problem.tasks_list:
            self._create_duration_variable_on_the_fly(task=task)
            if self.needs_task_intervals:
                # interval constraint
                self._create_on_the_fly_task_interval(task=task)

    def _create_mode_variables(self):
        for task in self.problem.tasks_list:
            self.modes_is_present[task] = {}
            modes = self.problem.get_task_modes(task=task)
            if len(modes) == 1 and not self.problem.is_optional(task):
                # single mode (at least for this very task)
                mode = next(iter(modes))
                self.modes_is_present[task][mode] = 1
            else:
                for mode in modes:
                    # multi mode
                    self.modes_is_present[task][mode] = self.create_bool_var(
                        name=f"is_present_mode_{task}_{mode}"
                    )
                if not self.problem.is_optional(task):
                    self.add_exactly_one(
                        self.modes_is_present[task][mode] for mode in modes
                    )
                else:
                    self.add_at_most_one(
                        self.modes_is_present[task][mode] for mode in modes
                    )
            if (
                not self.avoid_interval_optional_for_cumulative_resources
                and not self.no_scheduling
            ):
                for mode in modes:
                    self._create_mode_interval_on_the_fly(
                        task=task, mode=mode, modes=modes
                    )

    def _create_present_variables(self):
        for task in self.problem.tasks_list:
            if (
                self.create_present_task_variables_for_all_tasks
                or self.problem.is_optional(task)
            ):
                self.task_is_scheduled[task] = self.create_bool_var(
                    f"is_present_task_{task}"
                )

    def _create_mode_interval_on_the_fly(
        self, task: Task, mode: int, modes: Optional[set[int]] = None
    ) -> None:
        if modes is None:
            modes = self.problem.get_task_modes(task=task)
        if self.problem.is_preemptible(task):
            # handle separately case of preemption
            return self._create_mode_subtask_intervals_on_the_fly(
                task=task, mode=mode, modes=modes
            )

        # no preemption: i_subtask always = 0
        i_subtask = 0
        if self.problem.is_task_calendar_preempted(task):
            dur = self.get_duration_variable(task=task, task_interval_will_exist=True)
        else:
            dur = self.problem.get_task_mode_duration(task=task, mode=mode)

        if len(modes) == 1:  # single mode
            # create the interval var with start and end => constraint on end - start
            if task in self.task_is_scheduled:
                self.modes_intervals[task, i_subtask, mode] = self.create_interval_var(
                    start=self.start_or_end_variables[
                        task, i_subtask, StartOrEnd.START
                    ],
                    duration=dur,
                    end=self.start_or_end_variables[task, i_subtask, StartOrEnd.END],
                    presence=self.task_is_scheduled[task],
                    name=f"interval_mode_{task}_{i_subtask}_{mode}",
                )
            else:
                self.modes_intervals[task, i_subtask, mode] = self.create_interval_var(
                    start=self.start_or_end_variables[
                        task, i_subtask, StartOrEnd.START
                    ],
                    duration=dur,
                    end=self.start_or_end_variables[task, i_subtask, StartOrEnd.END],
                    name=f"interval_mode_{task}_{i_subtask}_{mode}",
                )
            if self.duplicate_start_var_per_mode:
                self.modes_start_variables[task, i_subtask, mode] = (
                    self.start_or_end_variables[task, i_subtask, StartOrEnd.START]
                )
        else:  # multi mode
            is_present_mode = self.modes_is_present[task][mode]
            start = self.start_or_end_variables[task, i_subtask, StartOrEnd.START]
            end = self.start_or_end_variables[task, i_subtask, StartOrEnd.END]
            if self.duplicate_start_var_per_mode:
                # create new start variable per mode to model the interval
                start_mode = self.create_int_var(
                    lb=self.get_subtask_start_or_end_lower_bound(
                        task=task, i_subtask=i_subtask, start_or_end=StartOrEnd.START
                    ),
                    ub=self.get_subtask_start_or_end_upper_bound(
                        task=task, i_subtask=i_subtask, start_or_end=StartOrEnd.START
                    ),
                    name=f"start_{task}_{i_subtask}_{mode}",
                )
                self.modes_start_variables[task, i_subtask, mode] = start_mode
                self.modes_intervals[task, i_subtask, mode] = self.create_interval_var(
                    start=start_mode,
                    duration=dur,
                    presence=is_present_mode,
                    name=f"interval_mode_{task}_{i_subtask}_{mode}",
                )
                self.add_implication(is_present_mode, start_mode == start)
                self.add_implication(is_present_mode, start_mode + dur == end)
            else:
                self.modes_intervals[task, i_subtask, mode] = self.create_interval_var(
                    start=start,
                    duration=dur,
                    end=end,
                    presence=is_present_mode,
                    name=f"interval_mode_{task}_{i_subtask}_{mode}",
                )

    def _create_mode_subtask_intervals_on_the_fly(
        self, task: Task, mode: int, modes: set[int]
    ) -> None:
        if self.problem.is_task_calendar_preempted(task):
            raise NotImplementedError(
                "Cannot model task both as calendar preempted and fully preemptible."
            )
        if self.duplicate_start_var_per_mode:
            logger.warning(
                "`duplicate_start_var_per_mode` is ignored for preemptible tasks."
            )

        dur = self.problem.get_task_mode_duration(task=task, mode=mode)
        nb_subtasks = self.nb_subtasks[task]
        # duration of subtask in given mode variables
        subtask_durations_mode = tuple(
            self.create_int_var(
                lb=0
                if task
                in self.task_is_scheduled  # optional task =>  all durations = 0 if task absent
                else self.problem.get_min_duration_subtask_mode(
                    task=task,
                    i_subtask=i_subtask,
                    mode=mode,
                    absent_subtask_as_zero_duration=True,
                ),
                ub=self.problem.get_max_duration_subtask_mode(
                    task=task,
                    i_subtask=i_subtask,
                    mode=mode,
                ),
                name=f"duration_{task}_{i_subtask}_{mode}",
            )
            for i_subtask in range(nb_subtasks)
        )
        condition_on_subtask_durations = sum(subtask_durations_mode) == dur
        if task in self.task_is_scheduled:
            self.add_implication(
                self.task_is_scheduled[task], condition_on_subtask_durations
            )
            for subtask_duration in subtask_durations_mode:
                self.add_implication(
                    ~self.task_is_scheduled[task], subtask_duration == 0
                )
        else:
            self.add_bool_constraint(condition_on_subtask_durations)

        if len(modes) == 1:  # single mode
            for i_subtask in range(nb_subtasks):
                self.modes_intervals[task, i_subtask, mode] = self.create_interval_var(
                    start=self.start_or_end_variables[
                        task, i_subtask, StartOrEnd.START
                    ],
                    duration=subtask_durations_mode[i_subtask],
                    end=self.start_or_end_variables[task, i_subtask, StartOrEnd.END],
                    presence=self.subtask_is_present[task, i_subtask],
                    name=f"interval_mode_{task}_{i_subtask}_{mode}",
                )

        else:  # multi mode
            for i_subtask in range(nb_subtasks):
                # create bool var corresponding to presence of subtask in given mode
                is_present_subtask_mode = self.create_bool_var(
                    f"is_present_{task}_{i_subtask}_mode_{mode}"
                )
                if task in self.task_is_scheduled:
                    self.add_implication(
                        ~self.task_is_scheduled[task], ~is_present_subtask_mode
                    )
                is_present_mode = self.modes_is_present[task][mode]
                is_present_subtask = self.subtask_is_present[task, i_subtask]
                try:
                    is_present_task = self.task_is_scheduled[task]
                except KeyError:
                    is_present_task = True
                non_trivial_is_present_vars = tuple(
                    is_present
                    for is_present in (
                        is_present_subtask,
                        is_present_mode,
                        is_present_task,
                    )
                    if not (isinstance(is_present, bool) and is_present)
                )
                for is_present in non_trivial_is_present_vars:
                    self.add_implication(~is_present, ~is_present_subtask_mode)
                self.add_implication(
                    non_trivial_is_present_vars, is_present_subtask_mode
                )

                start = self.start_or_end_variables[task, i_subtask, StartOrEnd.START]
                end = self.start_or_end_variables[task, i_subtask, StartOrEnd.END]

                self.modes_intervals[task, i_subtask, mode] = self.create_interval_var(
                    start=start,
                    duration=subtask_durations_mode[i_subtask],
                    end=end,
                    presence=is_present_subtask_mode,
                    name=f"interval_mode_{task}_{i_subtask}_{mode}",
                )

    def _create_skill_variables(self):
        for task in self.problem.tasks_list:
            skills_of_task = self.problem.get_skills_of_task(task)
            if len(skills_of_task) == 0:
                # no skill usage to track
                continue
            for unary_resource in self.problem.unary_resources_list:
                if self.is_compatible_task_unary_resource(
                    task=task, unary_resource=unary_resource
                ):
                    for i_subtask in range(self.nb_subtasks[task]):
                        self.skill_variables[task, i_subtask, unary_resource] = {}
                        is_allocated = (
                            self.get_subtask_unary_resource_is_present_variable(
                                task=task,
                                i_subtask=i_subtask,
                                unary_resource=unary_resource,
                            )
                        )
                        skills_of_unary_resource = (
                            self.problem.get_skills_of_unary_resource(unary_resource)
                        )

                        common_skills = skills_of_task.intersection(
                            skills_of_unary_resource
                        )
                        for skill in common_skills:
                            if len(common_skills) == 1:
                                self.skill_variables[task, i_subtask, unary_resource][
                                    skill
                                ] = is_allocated
                            else:
                                skill_var = self.create_bool_var(
                                    name=f"skill_{task}_{i_subtask}_{skill}_{unary_resource}"
                                )
                                self.skill_variables[task, i_subtask, unary_resource][
                                    skill
                                ] = skill_var
                                # no skill used if not allocated
                                self.add_implication(~is_allocated, skill_var == 0)

                        # constraints on skill variables due to options
                        if (
                            len(common_skills) > 1
                        ):  # next constraints are useless if skill_var == is_allocated
                            if self.use_only_skill_to_allocate:
                                if self.problem.only_one_skill_per_task:
                                    # allocation => exactly one skill used
                                    self.add_implication_exactly_one(
                                        is_allocated,
                                        self.skill_variables[
                                            task, i_subtask, unary_resource
                                        ].values(),
                                    )
                                else:
                                    # allocation => at least one skill used
                                    self.add_implication_at_least_one(
                                        is_allocated,
                                        self.skill_variables[
                                            task, i_subtask, unary_resource
                                        ].values(),
                                    )
                            elif self.problem.only_one_skill_per_task:
                                # at most one skill from each resource used for a given task
                                self.add_at_most_one(
                                    self.skill_variables[
                                        task, i_subtask, unary_resource
                                    ].values()
                                )

    def _create_energy_variables(self):
        if self.no_scheduling:
            # skip energy constraints
            return

        skip_energy_contraints_for_unary_resource = (
            self.problem.has_preemptible_tasks()
            and not self.problem.same_allocation_after_preemption
        )

        for task in self.problem.tasks_list:
            for unary_resource in self.problem.unary_resources_list:
                if skip_energy_contraints_for_unary_resource:
                    continue
                # cannot use quadratic sum => create var with constraint on is_present_mode and is_allocated
                self.energy_variables[task, unary_resource] = (
                    create_variable_function_of_mode_on_solver(
                        solver=self,
                        name=f"energy_{task}_{unary_resource}",
                        mode2value={
                            mode: self.problem.get_task_mode_duration(
                                task=task, mode=mode
                            )  # conso = 1
                            for mode in self.problem.get_task_modes(task=task)
                        },
                        task=task,
                        modeling=ModeToValueModeling.ENFORCE_IF,
                        conditional_var=self.get_task_unary_resource_is_present_variable(
                            task=task, unary_resource=unary_resource
                        ),
                    )
                )
            for resource in self.problem.cumulative_resources_list:
                # linear sum
                self.energy_variables[task, resource] = (
                    create_variable_function_of_mode_on_solver(
                        solver=self,
                        name=f"energy_{task}_{resource}",
                        mode2value={
                            mode: self.problem.get_task_mode_duration(
                                task=task, mode=mode
                            )
                            * self.problem.get_cumulative_resource_consumption(
                                task=task, mode=mode, resource=resource
                            )
                            for mode in self.problem.get_task_modes(task=task)
                        },
                        task=task,
                        modeling=ModeToValueModeling.LINEAR_SUM,
                    )
                )

    def _create_allocation_variables(self):
        for task in self.problem.tasks_list:
            optional_task = self.problem.is_optional(task)
            for unary_resource in self.problem.unary_resources_list:
                if self.is_compatible_task_unary_resource(
                    task=task, unary_resource=unary_resource
                ):
                    for i_subtask in range(self.nb_subtasks[task]):
                        is_allocated = self.create_bool_var(
                            name=f"is_allocated_{task}_{i_subtask}_{unary_resource}"
                        )
                        if optional_task:
                            self.add_implication(
                                ~self.get_task_is_present_variable(task),
                                is_allocated == 0,
                            )
                        is_present_subtask = self.get_subtask_is_present_variable(
                            task=task, i_subtask=i_subtask
                        )
                        if not (
                            isinstance(is_present_subtask, bool) and is_present_subtask
                        ):
                            self.add_implication(~is_present_subtask, is_allocated == 0)
                        if (
                            self.problem.same_allocation_after_preemption
                            and i_subtask > 0
                        ):
                            # special case: each subtask have same allocation
                            allocation_is_present_first_subtask = (
                                self.allocation_is_present[task, 0, unary_resource]
                            )
                            self.add_implication(
                                ~allocation_is_present_first_subtask, ~is_allocated
                            )
                            self.add_implication(
                                (
                                    allocation_is_present_first_subtask,
                                    is_present_subtask,
                                ),
                                is_allocated,
                            )

                        self.allocation_is_present[task, i_subtask, unary_resource] = (
                            is_allocated
                        )
                        if (
                            not self.avoid_interval_optional_for_unary_resources
                            and not self.no_scheduling
                        ):
                            self._create_allocation_interval_on_the_fly(
                                task=task,
                                i_subtask=i_subtask,
                                unary_resource=unary_resource,
                            )

    def _create_allocation_interval_on_the_fly(
        self, task: Task, i_subtask: int, unary_resource: UnaryResource
    ) -> None:
        try:
            duration = self.subtask_duration_variables[task, i_subtask]
        except KeyError as e:
            if i_subtask == 0 and self.nb_subtasks[task] == 1:
                # no preemption
                duration = self.duration_variables[task]
            else:
                raise e
        self.allocation_intervals[task, i_subtask, unary_resource] = (
            self.create_interval_var(
                start=self.start_or_end_variables[task, i_subtask, StartOrEnd.START],
                duration=duration,
                end=self.start_or_end_variables[task, i_subtask, StartOrEnd.END],
                presence=self.get_subtask_unary_resource_is_present_variable(
                    task=task, unary_resource=unary_resource, i_subtask=i_subtask
                ),
                name=f"interval_allocated_{task}_{i_subtask}_{unary_resource}",
            )
        )

    def _get_subtask_duration_variable(self, task: Task, i_subtask: int) -> LinearExpr:
        try:
            return self.subtask_duration_variables[task, i_subtask]
        except KeyError:
            if i_subtask == 0 and self.nb_subtasks[i_subtask] == 1:
                return self.get_duration_variable(task=task)

    def _create_all_used_variables(self):
        if not self.all_used_variables_created:
            self.check_resources_lists()
            self.create_used_variables()
            self.all_used_variables = {}
            for resource in self.problem.unary_resources_list:
                self.all_used_variables[resource] = self.used_variables[resource]
            for resource in self.problem.cumulative_resources_list:

                def conso_fn(task: Task, mode: int) -> int:
                    return self.problem.get_cumulative_resource_consumption(
                        resource=resource, task=task, mode=mode
                    )

                self.all_used_variables[resource] = (
                    self._create_mode_resource_used_variable(
                        resource=resource, conso_fn=conso_fn
                    )
                )
            for resource in self.problem.non_renewable_resources_list:

                def conso_fn(task: Task, mode: int) -> int:
                    return self.problem.get_non_renewable_resource_consumption(
                        resource=resource, task=task, mode=mode
                    )

                self.all_used_variables[resource] = (
                    self._create_mode_resource_used_variable(
                        resource=resource, conso_fn=conso_fn
                    )
                )
            self.all_used_variables_created = True

    def _create_mode_resource_used_variable(
        self,
        resource: Resource | NonRenewableResource,
        conso_fn: Callable[[Task, int], int],
    ) -> LinearExpr:
        used = self.create_bool_var(f"used_{resource}")
        list_is_mode_present_variables = [
            self.get_task_mode_is_present_variable(task=task, mode=mode)
            for task in self.problem.tasks_list
            for mode in self.problem.get_task_modes(task=task)
            if conso_fn(task, mode) > 0
        ]
        if len(list_is_mode_present_variables) > 0:
            self.add_max_equality(used, list_is_mode_present_variables)
        else:
            self.add_bool_constraint(used == 0)
        return used

    def _create_resource_level_variables(self):
        if not self.resource_level_variables_created:
            self.check_resources_lists()
            self.create_used_variables()
            # allocated unary resources
            for resource in self.problem.unary_resources_list:
                self.resource_level_variables[resource] = self.used_variables[resource]
            # cumulative resources
            # TODO : put it in calendar_generic
            for resource in self.problem.cumulative_resources_list:
                if self.no_scheduling:
                    # no scheduling => resource level = sum of conso as for non-renewable resources
                    self.resource_level_variables[resource] = self.sum(
                        conso
                        for task, conso in self.get_resource_task_consumptions(
                            resource=resource
                        )
                    )
                else:
                    # scheduling: max used resource over time -> new var + cumulative constraint
                    max_capacity = self.problem.get_resource_max_capacity(resource)
                    level_var = self.create_int_var(
                        lb=0, ub=max_capacity, name=f"level_{resource}"
                    )
                    if max_capacity > 1:
                        # cumulative constraint on the new "conso" variable
                        if self.avoid_interval_optional_for_cumulative_resources:
                            intervals_n_consumptions = (
                                self.get_resource_consumption_intervals(
                                    resource=resource
                                )
                            )
                            intervals = [
                                interval
                                for interval, value in intervals_n_consumptions
                                if not isinstance(value, int) or value > 0
                            ]
                            demands = [
                                value
                                for interval, value in intervals_n_consumptions
                                if not isinstance(value, int) or value > 0
                            ]
                            if len(intervals) > 0:
                                self.add_cumulative_with_scheduling(
                                    intervals=intervals,
                                    demands=demands,
                                    capacity=level_var,
                                )
                                for (
                                    _,
                                    conso_var,
                                ) in intervals_n_consumptions:
                                    self.add_bool_constraint(level_var >= conso_var)
                            else:
                                level_var = 0
                        else:
                            mode_intervals_consumptions_is_present = [
                                (
                                    self.get_task_mode_interval(task=task, mode=mode),
                                    conso,
                                    self.get_task_mode_is_present_variable(
                                        task=task, mode=mode
                                    ),
                                )
                                for task in self.problem.tasks_list
                                for mode in self.problem.get_task_modes(task=task)
                                if (
                                    conso
                                    := self.problem.get_cumulative_resource_consumption(
                                        resource=resource, task=task, mode=mode
                                    )
                                )
                                > 0
                            ]
                            intervals = [
                                interval
                                for interval, conso, is_present in mode_intervals_consumptions_is_present
                            ]
                            demands = [
                                conso
                                for interval, conso, is_present in mode_intervals_consumptions_is_present
                            ]
                            if len(intervals) > 0:
                                self.add_cumulative_with_scheduling(
                                    intervals=intervals,
                                    demands=demands,
                                    capacity=level_var,
                                )
                                for (
                                    _,
                                    conso,
                                    is_present,
                                ) in mode_intervals_consumptions_is_present:
                                    self.add_bool_constraint(
                                        level_var >= conso * is_present
                                    )
                            else:
                                level_var = 0
                    else:
                        # disjunctive resource, no need to use the interval variables
                        # (no overlap constraint already handled by `create_calendar_resources_constraint()`
                        list_is_mode_present_variables = [
                            self.get_task_mode_is_present_variable(task=task, mode=mode)
                            for task in self.problem.tasks_list
                            for mode in self.problem.get_task_modes(task=task)
                            if self.problem.get_cumulative_resource_consumption(
                                resource=resource, task=task, mode=mode
                            )
                            > 0
                        ]
                        if len(list_is_mode_present_variables) > 0:
                            self.add_max_equality(
                                level_var, list_is_mode_present_variables
                            )
                        else:
                            level_var = 0

                    self.resource_level_variables[resource] = level_var
            # non-renewable resources
            for resource in self.problem.non_renewable_resources_list:
                self.resource_level_variables[resource] = self.sum(
                    self.get_non_renewable_resource_demand_variable(
                        task=task, resource=resource
                    )
                    for task in self.problem.tasks_list
                )

            self.resource_level_variables_created = True

    def check_resources_lists(self):
        resources_list = (
            self.problem.calendar_resources_list
            + self.problem.non_renewable_resources_list
        )
        assert len(resources_list) == len(set(resources_list)), (
            "There are duplicates in resources list, "
            "potentially because calendar and non-renewable resources intersect."
        )

    def create_link_mode_to_presence(self):
        for t in self.task_is_scheduled:
            self.add_max_equality(
                self.task_is_scheduled[t],
                [self.modes_is_present[t][mode] for mode in self.modes_is_present[t]],
            )

    def create_linear_constraint_optional_tasks(self):
        for linear_constr in self.problem.linear_constraints_presence_tasks():
            lb = linear_constr[1]
            ub = linear_constr[2]
            coefs = [x[1] for x in linear_constr[0]]
            is_only_0_1 = all(c in {1, 0} for c in coefs)
            if lb == ub == 1 and is_only_0_1:
                tasks = [x[0] for x in linear_constr[0] if x[1] == 1]
                presence = [self.get_task_is_present_variable(t) for t in tasks]
                self.add_exactly_one(presence)
            elif ub == 1 and is_only_0_1:
                tasks = [x[0] for x in linear_constr[0] if x[1] == 1]
                presence = [self.get_task_is_present_variable(t) for t in tasks]
                self.add_at_most_one(presence)
            elif lb == 1 and not is_only_0_1:
                tasks = [x[0] for x in linear_constr[0] if x[1] == 1]
                presence = [self.get_task_is_present_variable(t) for t in tasks]
                self.add_at_least_one(presence)
            else:
                expr = self.sum(
                    [
                        x[1] * self.get_task_is_present_variable(x[0])
                        for x in linear_constr[0]
                    ]
                )
                if lb:
                    self.add_bool_constraint(expr >= lb)
                if ub:
                    self.add_bool_constraint(expr <= ub)

    def _add_constraints(self) -> None:
        ## Constraints same with or without scheduling
        # Presence of optional task specified in linear_constraints_presence_tasks()
        self.create_linear_constraint_optional_tasks()

        # mode selection -> presence
        self.create_link_mode_to_presence()
        # non-renewable resources capacity
        for resource in self.problem.non_renewable_resources_list:
            self.create_non_renewable_resources_constraint(resource=resource)
        # mode constraint
        self.add_mode_constraints()
        # alternative path
        self.create_alternative_subproblems_constraints()
        # Allocation constraints:
        # 1) at most or exactly one resource allocated per task?
        # 2) Same allocation constraints
        self.add_allocation_constraints()
        # Multimode allocation constraints (compatibility)
        self.create_compatibility_task_mode_unary_resource_constraint()
        # skill value per task constraints
        self.create_fine_skill_constraints()
        self.create_coarse_skill_constraints()  # redundant

        ## Constraints meaningful only in scheduling setting:
        if not self.no_scheduling:
            # Entity constraints (batching + entity precedence/time lags/time windows)
            # Check if problem has batching or entity constraints
            if (
                len(self.problem.get_batch_entities()) > 0
                or len(self.problem.get_entity_precedence_constraints()) > 0
                or any(
                    len(self.problem.get_entity_time_lags(se1, se2, mm)) > 0
                    for se1 in [StartOrEnd.START, StartOrEnd.END]
                    for se2 in [StartOrEnd.START, StartOrEnd.END]
                    for mm in [MinOrMax.MIN, MinOrMax.MAX]
                )
                or len(self.problem.get_no_overlap_set_entities()) > 0
                or len(self.problem.get_routing_entities()) > 0
                or len(self.problem.get_ordered_routing_entities()) > 0
            ):
                self.init_entity_constraints()
                self.create_routing_vars_and_constraints()
            # Define the entity variables for resource blocking constraint
            self.create_resource_blocking_constraints()
            # Calendar preemptive duration constraint
            self.create_preemptive_duration_constraints(
                modeling=self.calendar_preemptive_modeling
            )
            # time lag
            self.create_timelag_constraints()
            # precedence: already included in time lag constraints
            # energy constraints
            if self.use_energy_constraints:
                branches = self.prepare_energy_constraints()
                self.create_energy_constraints(branches=branches)
            # no overlap
            self.create_no_overlap_constraints()
            # forbidden intervals
            self.create_forbidden_intervals_constraints()
            # cumulative + unary resources calendar
            for resource in self.problem.calendar_resources_list:
                if not self.problem.is_cumulative_resource(
                    resource
                ) or self.include_constraint_on_cumulative_resource(resource=resource):
                    # to be called *after* create_resource_blocking_constraints()
                    self.create_calendar_resources_constraint(resource=resource)

        ## Constraints handled differently with scheduling (via intervals)  or without
        # Exclusion resource constraint (include
        self.create_exclusion_constraints(no_scheduling=self.no_scheduling)

    def init_list_obj_modelers(self):
        mapping_obj_computer_to_modeler = mapping_computer_to_modeler
        self.list_obj_modeler_weight = []
        for obj, weight in zip(
            self.params_objective_function.objectives,
            self.params_objective_function.weights,
        ):
            obj_computers = self.problem.get_objective_computer(obj)
            for obj_computer in obj_computers:
                obj_modeler_class: type["ObjectiveModelerCp"] = (
                    mapping_obj_computer_to_modeler[obj_computer.__class__]
                )
                obj_modeler = obj_modeler_class(
                    solver=self, objective_computer=obj_computer
                )
                self.list_obj_modeler_weight.append((obj_modeler, weight))

    def is_list_obj_modeler_init(self):
        if self.list_obj_modeler_weight is None:
            return False
        if len(self.list_obj_modeler_weight) == 0:
            return False
        return True

    def _set_objective(self) -> None:
        if not self.is_list_obj_modeler_init():
            self.init_list_obj_modelers()
        self.dict_objective_expr = {}
        for obj_modeler, weight in self.list_obj_modeler_weight:
            obj_modeler: ObjectiveModelerCp
            if (
                key := obj_modeler.objective_computer.get_objective_name()
            ) not in self.dict_objective_expr:
                self.dict_objective_expr[key] = obj_modeler.get_objective_expr()
            else:
                self.dict_objective_expr[key] += obj_modeler.get_objective_expr()
        obj = self.sum(
            [
                weight * self.dict_objective_expr[obj]
                for obj, weight in zip(
                    self.params_objective_function.objectives,
                    self.params_objective_function.weights,
                )
                if obj in self.dict_objective_expr
            ]
        )
        match self.params_objective_function.sense_function:
            case ModeOptim.MINIMIZATION:
                self.minimize_variable(obj)
            case ModeOptim.MAXIMIZATION:
                self.maximize_variable(obj)
            case _:
                raise NotImplementedError()

    @optional_override
    def get_custom_objective_expr(self) -> LinearExpr:
        """Create the linear expression corresponding to a custom objective.

        To be overriden in child classes to be able to manage custom objectives.
        Will be used by `CustomModelerCp` to translate a custom objective defined
        by a `CustomObjectiveComputer` in the problem.

        """
        raise NotImplementedError()

    def _create_duration_variable_on_the_fly(
        self, task: Task, task_interval_will_exist: Optional[bool] = None
    ) -> None:
        if self.problem.is_task_calendar_preempted(task):
            # calendar preempted task
            # TODO : should be done elsewhere (calendar preempt?)
            possible_durs = set(self.problem.get_possible_durations_for_task(task))
            if self.problem.is_optional(task):
                possible_durs.add(0)
            self.duration_variables[task] = self.create_int_var_from_possible_values(
                possible_values=list(possible_durs), name=f"duration_{task}"
            )
            # The constraint on duration will be done via another constraint
        elif self.problem.is_preemptible(task):
            # preemptible task
            dur = self.create_int_var(
                lb=0
                if self.problem.is_optional(task)
                else self.problem.get_min_duration(task),
                ub=self.problem.get_max_duration(task),
                name=f"duration_{task}",
            )
            dur_relation = dur == self.get_task_start_or_end_variable(
                task, start_or_end=StartOrEnd.END
            ) - self.get_task_start_or_end_variable(task, start_or_end=StartOrEnd.START)
            if task in self.task_is_scheduled:
                self.add_implication(~self.task_is_scheduled[task], dur == 0)
                self.add_implication(self.task_is_scheduled[task], dur_relation)
            else:
                self.add_bool_constraint(dur_relation)
            self.duration_variables[task] = dur
        else:
            # standard task
            self.duration_variables[task] = self.get_active_duration_variable(
                task, task_interval_will_exist=task_interval_will_exist
            )

    def _create_active_duration_variable_on_the_fly(
        self, task: Task, task_interval_will_exist: Optional[bool] = None
    ) -> None:
        mode2duration = {
            mode: self.problem.get_task_mode_duration(task=task, mode=mode)
            for mode in self.problem.get_task_modes(task)
        }
        # if
        # - end-start = proper duration(mode) (ie not self.avoid_interval_optional_for_cumulative_resources)
        # - and duration_var=end-start (ie task interval to created)
        # we do not need to link duration_var values to mode
        if task_interval_will_exist is None:
            task_interval_will_exist = self.needs_task_intervals
        no_constraint = (
            task_interval_will_exist
            and not self.avoid_interval_optional_for_cumulative_resources
            and not self.problem.is_task_calendar_preempted(task)
        )
        self.active_duration_variables[task] = (
            create_variable_function_of_mode_on_solver(
                solver=self,
                name=f"active_duration_{task}",
                mode2value=mode2duration,
                task=task,
                modeling=ModeToValueModeling.ENFORCE_IF,
                no_constraint=no_constraint,
            )
        )

    def get_duration_variable(
        self, task: Task, task_interval_will_exist: Optional[bool] = None
    ) -> LinearExpr:
        """Get duration variable for given task

        Args:
            task:
            task_interval_will_exist: if you know that the task interval will also be created,
              set this to True to avoid redundant constraints.
              Ignored if the duration variable has already been created.

        Returns:

        """
        if self.no_scheduling:
            raise RuntimeError(
                "You choose to skip scheduling via `no_scheduling` variable. "
                "No duration variable exists."
            )
        if task not in self.duration_variables:
            self._create_duration_variable_on_the_fly(
                task=task, task_interval_will_exist=task_interval_will_exist
            )
        return self.duration_variables[task]

    def get_active_duration_variable(
        self, task: Task, task_interval_will_exist: Optional[bool] = None
    ) -> LinearExpr:
        """Get task active duration variable.

        It takes into account only times when the task is active.
        For preemptible tasks, it amounts to the sum of all subtask durations.
        Else, it is the same as the total duration variable returned by `get_duration_variable()`.

        Args:
            task:
            task_interval_will_exist: if you know that the task interval will also be created,
              set this to True to avoid redundant constraints.
              Ignored if the duration variable has already been created.

        Returns:

        """
        if self.no_scheduling:
            raise RuntimeError(
                "You choose to skip scheduling via `no_scheduling` variable. "
                "No duration variable exists."
            )
        if task not in self.active_duration_variables:
            self._create_active_duration_variable_on_the_fly(
                task=task, task_interval_will_exist=task_interval_will_exist
            )
        return self.active_duration_variables[task]

    def get_subtask_interval(self, task: Task, i_subtask: int) -> IntervalVar:
        """Get interval variable for given task."""
        if self.no_scheduling:
            raise RuntimeError(
                "You choose to skip scheduling via `no_scheduling` variable. "
                "No task interval variable exists."
            )
        if (task, i_subtask) not in self.subtask_interval_variables:
            self._create_on_the_fly_task_interval(task=task)
        return self.subtask_interval_variables[task, i_subtask]

    def _create_on_the_fly_task_interval(self, task: Task) -> None:
        if self.problem.is_preemptible(task):
            # handle separately preemptible tasks
            return self._create_on_the_fly_subtask_intervals(task)
        # no preemption: i_subtask = 0
        i_subtask = 0
        name = f"interval_{task}_{i_subtask}"
        start = self.start_or_end_variables[task, i_subtask, StartOrEnd.START]
        duration = self.get_duration_variable(task=task, task_interval_will_exist=True)
        end = self.start_or_end_variables[task, i_subtask, StartOrEnd.END]
        self.subtask_duration_variables[task, i_subtask] = duration
        if task in self.task_is_scheduled:
            self.subtask_interval_variables[task, i_subtask] = self.create_interval_var(
                start=start,
                duration=duration,
                presence=self.task_is_scheduled[task],
                end=end,
                name=name,
            )
        else:
            self.subtask_interval_variables[task, i_subtask] = self.create_interval_var(
                start=start,
                duration=duration,
                end=end,
                name=name,
            )

    def _create_on_the_fly_subtask_intervals(self, task: Task) -> None:
        if self.problem.is_task_calendar_preempted(task):
            raise NotImplementedError(
                "Cannot model task both as calendar preempted and fully preemptible."
            )
        dur = self.get_active_duration_variable(
            task=task, task_interval_will_exist=True
        )
        nb_subtasks = self.nb_subtasks[task]
        # duration of subtask variables
        subtask_durations = tuple(
            self.create_int_var(
                lb=0
                if task
                in self.task_is_scheduled  # optional task =>  all durations = 0 if task absent
                else self.problem.get_min_duration_subtask(
                    task=task, i_subtask=i_subtask, absent_subtask_as_zero_duration=True
                ),
                ub=self.problem.get_max_duration_subtask(
                    task=task,
                    i_subtask=i_subtask,
                ),
                name=f"duration_{task}_{i_subtask}",
            )
            for i_subtask in range(nb_subtasks)
        )
        condition_on_subtask_durations = sum(subtask_durations) == dur
        if task in self.task_is_scheduled:
            self.add_implication(
                self.task_is_scheduled[task], condition_on_subtask_durations
            )
            for subtask_duration in subtask_durations:
                self.add_implication(
                    ~self.task_is_scheduled[task], subtask_duration == 0
                )
        else:
            self.add_bool_constraint(condition_on_subtask_durations)
        # subtask intervals definition
        for i_subtask in range(nb_subtasks):
            duration = subtask_durations[i_subtask]
            is_present_subtask = self.subtask_is_present[task, i_subtask]
            if not (isinstance(is_present_subtask, bool) and is_present_subtask):
                self.add_implication(~is_present_subtask, duration == 0)
            self.subtask_duration_variables[task, i_subtask] = duration
            self.subtask_interval_variables[task, i_subtask] = self.create_interval_var(
                start=self.start_or_end_variables[task, i_subtask, StartOrEnd.START],
                duration=duration,
                end=self.start_or_end_variables[task, i_subtask, StartOrEnd.END],
                presence=is_present_subtask,
                name=f"interval_{task}_{i_subtask}",
            )

    def get_task_is_present_variable(self, task: Task) -> LinearExpr:
        """Return a boolean variable telling whether a given task is scheduled."""
        return self.task_is_scheduled.get(task, 1)

    def get_subtask_is_present_variable(self, task: Task, i_subtask: int) -> LinearExpr:
        return self.subtask_is_present[task, i_subtask]

    def get_subtask_unary_resource_interval(
        self, task: Task, unary_resource: UnaryResource, i_subtask: int
    ) -> IntervalVar:
        if self.no_scheduling:
            raise RuntimeError(
                "You choose to skip scheduling via `no_scheduling` variable. "
                "No unary resource interval exists."
            )
        try:
            return self.allocation_intervals[task, i_subtask, unary_resource]
        except KeyError as e:
            if self.avoid_interval_optional_for_unary_resources:
                logger.warning(
                    f"Creating optional allocation interval for task {task}, subtask {i_subtask}, "
                    f"and unary_resource {unary_resource},"
                    " even though `self.avoid_interval_optional_for_unary_resources` is True."
                )
                self._create_allocation_interval_on_the_fly(
                    task=task, unary_resource=unary_resource, i_subtask=i_subtask
                )
                return self.allocation_intervals[task, i_subtask, unary_resource]
            else:
                raise e

    def get_subtask_unary_resource_is_present_variable(
        self, task: Task, unary_resource: UnaryResource, i_subtask: int
    ) -> LinearExpr:
        """Return a 0-1 variable/expression telling if the unary_resource is used for the subtask.

        The value will be 0 if the subtask is absent.

        NB: sometimes the given resource is never to be used by a task and the variable has not been created.
        The convention is to return 0 in that case.

        """
        try:
            return self.allocation_is_present[task, i_subtask, unary_resource]
        except KeyError:
            return 0

    def get_subtask_start_or_end_variable(
        self, task: Task, start_or_end: StartOrEnd, i_subtask: int
    ) -> LinearExpr:
        if self.no_scheduling:
            raise RuntimeError(
                "You choose to skip scheduling via `no_scheduling` variable. "
                "No start or end variable exists."
            )
        return self.start_or_end_variables[task, i_subtask, start_or_end]

    def get_task_start_or_end_variable(
        self, task: Task, start_or_end: StartOrEnd
    ) -> LinearExpr:
        if self.no_scheduling:
            raise RuntimeError(
                "You choose to skip scheduling via `no_scheduling` variable. "
                "No start or end variable exists."
            )
        if start_or_end == StartOrEnd.START:
            i_subtask = 0
        else:
            i_subtask = self.i_last_subtask[task]
        return self.start_or_end_variables[task, i_subtask, start_or_end]

    def get_task_mode_is_present_variable(self, task: Task, mode: int) -> LinearExpr:
        return self.modes_is_present[task][mode]

    def get_subtask_mode_interval(
        self, task: Task, mode: int, i_subtask: int
    ) -> IntervalVar:
        """Get the interval variable corresponding to given subtask and mode."""
        if self.no_scheduling:
            raise RuntimeError(
                "You choose to skip scheduling via `no_scheduling` variable. "
                "No mode interval exists."
            )
        try:
            return self.modes_intervals[task, i_subtask, mode]
        except KeyError as e:
            if self.avoid_interval_optional_for_cumulative_resources:
                logger.warning(
                    f"Creating optional interval for task {task} and mode {mode},"
                    " even though `self.avoid_interval_optional_for_cumulative_resources` is True."
                )
                self._create_mode_interval_on_the_fly(task=task, mode=mode)
                return self.modes_intervals[task, i_subtask, mode]
            else:
                raise e

    def get_skill_variable(
        self, task: Task, unary_resource: UnaryResource, skill: Skill, i_subtask: int
    ) -> LinearExpr:
        try:
            return self.skill_variables[task, i_subtask, unary_resource][skill]
        except KeyError:
            return 0

    def get_nb_preemptions_expr(self, task: Task) -> int:
        """Get expression corresponding to number of preemptions for given task."""
        return self.sum(
            self.get_subtask_is_present_variable(task=task, i_subtask=i_subtask)
            for i_subtask in range(1, self.nb_subtasks[task])  # omit first subtask
        )

    def get_nb_total_preemptions_expr(self) -> LinearExpr:
        """Get expression corresponding to the number total of preemptions."""
        # could take `sum(self.get_nb_preemptions_expr(task)` but avoid double sum here.
        return self.sum(
            self.get_subtask_is_present_variable(task=task, i_subtask=i_subtask)
            for task in self.problem.tasks_list
            for i_subtask in range(1, self.nb_subtasks[task])  # omit first subtask
        )

    def retrieve_tasks_variables(
        self, solution_value_fn: Callable[[CpVar], int | bool]
    ) -> RawSolution[Task, UnaryResource, Skill]:
        """Construct each task variable from the cp solver internal solution.

        It will be called each time the cp solver find a new solution.
        At that point, value of internal variables are accessible via `solution_value_fn(VARIABLE_NAME)`.

        This method will be typically called in `self.retrieve_solution()` or equivalent
        before `self.convert_task_variables_to_solution()`.
        Override it if you need additional information to be stored
        (either in res.metadata or res.task_variables[task].info).

        Args:
            solution_value_fn: callable returning the solution value for each cp variable given as argument

        Returns:
            the task variables for the intermediate solution

        """
        if self.logging_objectives:
            for obj in self.dict_objective_expr:
                logger.info(
                    f"Objective {obj}: {solution_value_fn(self.dict_objective_expr[obj])}"
                )

        def get_skill_used(
            task: Task, i_subtask: int, unary_resource: UnaryResource
        ) -> set[Skill]:
            try:
                skill_variables = self.skill_variables[task, i_subtask, unary_resource]
            except KeyError:
                return set()
            else:
                return {
                    skill
                    for skill, skill_var in skill_variables.items()
                    if solution_value_fn(skill_var)
                }

        task_variables = {}
        for task in self.problem.tasks_list:
            is_present = self.get_task_is_present_variable(task)
            if not isinstance(is_present, int) and not solution_value_fn(is_present):
                task_variables[task] = TaskVariable(
                    subtasks=[],
                    mode=AbsentValue.ABSENT,
                )
            else:
                modes = self.problem.get_task_modes(task)
                mode = AbsentValue.ABSENT
                if len(modes) == 1:
                    mode = next(iter(modes))
                else:
                    for mode in modes:
                        if solution_value_fn(
                            self.get_task_mode_is_present_variable(task=task, mode=mode)
                        ):
                            break
                subtasks = []
                for i_subtask in range(self.nb_subtasks[task]):
                    if self.no_scheduling:
                        # no scheduling: as if all tasks happen simultaneously at [0, 1)
                        start = 0
                        end = 1
                    else:
                        is_present_subtask_var = self.get_subtask_is_present_variable(
                            task=task, i_subtask=i_subtask
                        )
                        if not isinstance(
                            is_present_subtask_var, bool
                        ) and not solution_value_fn(is_present_subtask_var):
                            # subtask absent
                            continue
                        start = solution_value_fn(
                            self.get_subtask_start_or_end_variable(
                                task=task,
                                i_subtask=i_subtask,
                                start_or_end=StartOrEnd.START,
                            )
                        )
                        end = solution_value_fn(
                            self.get_subtask_start_or_end_variable(
                                task=task,
                                i_subtask=i_subtask,
                                start_or_end=StartOrEnd.END,
                            )
                        )
                    allocated = {
                        unary_resource: get_skill_used(
                            task=task,
                            i_subtask=i_subtask,
                            unary_resource=unary_resource,
                        )
                        for unary_resource in self.problem.unary_resources_list
                        if (
                            not (
                                is_a_trivial_zero(
                                    (
                                        is_allocated_var
                                        := self.get_subtask_unary_resource_is_present_variable(
                                            task=task,
                                            unary_resource=unary_resource,
                                            i_subtask=i_subtask,
                                        )
                                    )
                                )
                            )
                            and solution_value_fn(is_allocated_var)
                        )
                    }
                    subtasks.append(
                        SubTaskVariable(
                            start=start,
                            end=end,
                            allocated=allocated,
                        )
                    )
                task_variables[task] = TaskVariable(
                    subtasks=subtasks,
                    mode=mode,
                )
        metadata = {}
        # Stores other decision
        for c in (
            self.problem.get_flexible_gap_blocking_constraints()
            + self.problem.get_span_blocking_constraints()
        ):
            if c.has_a_choice():
                tag = c.metadata.name_choice
                choice = None
                for val in self._choices_blocking_constraint_vars[tag]:
                    if solution_value_fn(
                        self._choices_blocking_constraint_vars[tag][val]
                    ):
                        choice = val
                        break
                metadata[tag] = choice

        return RawSolution(task_variables=task_variables, metadata=metadata)

    def set_warm_start(self, solution: Solution) -> None:
        solution: GenericSchedulingSolution[
            Task,
            UnaryResource,
            Skill,
            NonSkillCumulativeResource,
            NonRenewableResource,
            ExclusionResource,
        ]
        hints = {}
        for task in self.problem.tasks_list:
            if self.problem.is_optional(task):
                hints[self.get_task_is_present_variable(task)] = solution.is_present(
                    task
                )
            modes = self.problem.get_task_modes(task)
            if len(modes) > 1:
                hinted_mode = solution.get_mode(task)
                for mode in modes:
                    hints[
                        self.get_task_mode_is_present_variable(task=task, mode=mode)
                    ] = mode == hinted_mode

            for i_subtask, (start, end) in enumerate(
                solution.get_subtasks_intervals(task)
            ):
                is_present_subtask_var = self.get_subtask_is_present_variable(
                    task=task, i_subtask=i_subtask
                )
                if not isinstance(is_present_subtask_var, bool):
                    hints[is_present_subtask_var] = True
                if not self.no_scheduling:
                    hints[
                        self.get_subtask_start_or_end_variable(
                            task=task,
                            i_subtask=i_subtask,
                            start_or_end=StartOrEnd.START,
                        )
                    ] = start
                    hints[
                        self.get_subtask_start_or_end_variable(
                            task=task, i_subtask=i_subtask, start_or_end=StartOrEnd.END
                        )
                    ] = end
                for unary_resource in self.problem.unary_resources_list:
                    is_allocated_var = (
                        self.get_subtask_unary_resource_is_present_variable(
                            task=task,
                            unary_resource=unary_resource,
                            i_subtask=i_subtask,
                        )
                    )
                    if not isinstance(is_allocated_var, int):
                        hints[is_allocated_var] = solution.is_allocated_to_subtask(
                            task=task,
                            unary_resource=unary_resource,
                            i_subtask=i_subtask,
                        )
                    for skill in self.problem.skills_list:
                        skill_var = self.get_skill_variable(
                            task=task,
                            unary_resource=unary_resource,
                            i_subtask=i_subtask,
                            skill=skill,
                        )
                        if not isinstance(skill_var, int):
                            hints[skill_var] = solution.is_skill_used(
                                task=task,
                                unary_resource=unary_resource,
                                i_subtask=i_subtask,
                                skill=skill,
                            )
            # absent subtasks
            for i_subtask in range(
                solution.get_nb_subtasks(task), self.nb_subtasks[task]
            ):
                if i_subtask == 0:
                    # first subtask absent => start = end == 0
                    start = end = 0
                else:
                    # other subtask absent => start=end = last subtask present's end
                    start = end = solution.get_end_time(task)
                is_present_subtask_var = self.get_subtask_is_present_variable(
                    task=task, i_subtask=i_subtask
                )
                if not isinstance(is_present_subtask_var, bool):
                    hints[is_present_subtask_var] = False
                if not self.no_scheduling:
                    hints[
                        self.get_subtask_start_or_end_variable(
                            task=task,
                            i_subtask=i_subtask,
                            start_or_end=StartOrEnd.START,
                        )
                    ] = start
                    hints[
                        self.get_subtask_start_or_end_variable(
                            task=task, i_subtask=i_subtask, start_or_end=StartOrEnd.END
                        )
                    ] = end
                for unary_resource in self.problem.unary_resources_list:
                    is_allocated_var = (
                        self.get_subtask_unary_resource_is_present_variable(
                            task=task,
                            unary_resource=unary_resource,
                            i_subtask=i_subtask,
                        )
                    )
                    if not isinstance(is_allocated_var, int):
                        hints[is_allocated_var] = False
                    for skill in self.problem.skills_list:
                        skill_var = self.get_skill_variable(
                            task=task,
                            unary_resource=unary_resource,
                            i_subtask=i_subtask,
                            skill=skill,
                        )
                        if not isinstance(skill_var, int):
                            hints[skill_var] = False
        self.hint_solution(hints)

    @abstractmethod
    def convert_task_variables_to_solution(
        self, raw_sol: RawSolution[Task, UnaryResource, Skill]
    ) -> GenericSchedulingSolution[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ]:
        """Convert solution from autosolver format into do format.

        To be used in `self.retrieve_solution()`.

        Args:
            raw_sol:

        Returns:

        """
        ...

    def prepare_energy_constraints(self) -> list[tuple[Task, Task, set[Task]]]:
        """Analyses the dependency graph to improve the model.
        Returns:
          a list of (task1, task2, in_between_tasks) with task2 and indirect successor
          of task1, and in_between_tasks being the list of all tasks after task1 and
          before task2.
        """

        # Search for pair of tasks, containing at least two parallel branch between
        # them in the precedence graph.
        result = []
        graph_nx = self.problem.get_precedence_graph().to_networkx()
        outs = {node: set(nx.neighbors(graph_nx, node)) for node in graph_nx.nodes()}
        ins = {node: set(graph_nx.predecessors(node)) for node in graph_nx.nodes()}
        before = {
            node: nx.algorithms.ancestors(graph_nx, node) for node in graph_nx.nodes()
        }
        after = {
            node: nx.algorithms.descendants(graph_nx, node) for node in graph_nx.nodes()
        }
        for source, start_outs in outs.items():
            if len(start_outs) <= 1:
                # Starting with the unique successor of source will be as good.
                continue
            for sink, end_ins in ins.items():
                if len(end_ins) <= 1:
                    # Ending with the unique predecessor of sink will be as good.
                    continue
                if sink == source:
                    continue
                if sink not in after[source]:
                    continue

                num_active_outgoing_branches = 0
                num_active_incoming_branches = 0
                for succ in outs[source]:
                    if sink in after[succ]:
                        num_active_outgoing_branches += 1
                for pred in ins[sink]:
                    if source in before[pred]:
                        num_active_incoming_branches += 1

                if (
                    num_active_outgoing_branches <= 1
                    or num_active_incoming_branches <= 1
                ):
                    continue

                common = after[source].intersection(before[sink])
                if len(common) <= 1:
                    continue
                result.append((source, sink, common))

        # Sort entries lexicographically by (len(common), source, sink)
        def representation_multidiscrete(
            entry: tuple[Task, Task, set[Task]],
        ) -> tuple[int, int, int]:
            source, sink, common = entry
            return (
                len(common),
                self.problem.get_index_from_task(source),
                self.problem.get_index_from_task(sink),
            )

        result.sort(key=representation_multidiscrete)
        logger.debug(
            f"Energy constraints preparation:  created {len(result)} pairs of nodes to examine"
        )

        # filter and keep only most nested subgraphs
        if self.keep_only_most_nested_energy_constraints:
            subgraphs = []
            for source, sink, common in result:
                if not any(
                    (
                        (subsource == source or subsource in common)
                        and (subsink == sink or subsink in common)
                    )
                    for subsource, subsink, _ in subgraphs
                ):
                    # no smaller subgraph already added in this subgraph => ok
                    subgraphs.append((source, sink, common))
            result = subgraphs
            logger.debug(
                f"Energy constraints preparation:  keep {len(result)} most nested subgraphs"
            )
        return result

    def create_energy_constraints(
        self, branches: list[tuple[Task, Task, set[Task]]]
    ) -> None:
        for local_start_task, local_end_task, common in branches:
            for resource in self.problem.cumulative_resources_list:
                self.add_bool_constraint(
                    self.sum(self.energy_variables[task, resource] for task in common)
                    <= self.problem.get_resource_max_capacity(resource=resource)
                    * (
                        self.get_task_start_or_end_variable(
                            task=local_end_task, start_or_end=StartOrEnd.START
                        )
                        - self.get_task_start_or_end_variable(
                            task=local_start_task, start_or_end=StartOrEnd.END
                        )
                    )
                )
            if (
                self.problem.has_preemptible_tasks()
                and not self.problem.same_allocation_after_preemption
            ):
                # skip unary resources from energy constraints for now if tasks are preemptible and
                # subtask can be allocated different unary resources
                logger.warning(
                    "Energy constraints are ignored for unary resources"
                    "as we have preemptible tasks that allow different allocations for each subtask"
                )
                return
            for resource in self.problem.unary_resources_list:
                self.add_bool_constraint(
                    self.sum(self.energy_variables[task, resource] for task in common)
                    <= (
                        self.get_task_start_or_end_variable(
                            task=local_end_task, start_or_end=StartOrEnd.START
                        )
                        - self.get_task_start_or_end_variable(
                            task=local_start_task, start_or_end=StartOrEnd.END
                        )
                    )
                )

    def implements_lexico_api(self) -> bool:
        return True

    def get_objective_expr(self, obj: Union[str, list[tuple[Union[str], float]]]):
        if isinstance(obj, list):
            obj_expr = self.sum(
                [weight * self.dict_objective_expr[obj] for obj, weight in obj]
            )
        else:
            obj_expr = self.dict_objective_expr[obj]
        return obj_expr

    def set_lexico_objective(
        self, obj: Union[str, list[tuple[Union[str], float]]]
    ) -> None:
        self.minimize_variable(self.get_objective_expr(obj))

    def add_lexico_constraint(
        self,
        obj: Union[str, list[tuple[Union[str], float]]],
        value: float,
    ) -> Iterable[Any]:
        self.add_bool_constraint(self.get_objective_expr(obj) <= value)

    @optional_override
    def get_lexico_objective_value(
        self,
        obj: Union[str, list[tuple[Union[str], float]]],
        res: ResultStorage,
    ) -> float:
        # TODO, decide if better use the res.get_best_solution()
        sol = res[-1][0]
        kpis = self.problem.evaluate(sol)
        if isinstance(obj, list):
            val = self.sum([weight * kpis[o] for o, weight in obj])
        else:
            val = kpis[obj]
        return int(val)

    def get_lexico_objectives_available(self) -> list[str]:
        return list(self.dict_objective_expr.keys())


class SinglemodeGenericSchedulingAutoCpSolver(
    GenericSchedulingAutoCpSolver[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ],
    SinglemodePreemptiveCpSolver[Task],
    Generic[
        Task,
        UnaryResource,
        Skill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        ExclusionResource,
    ],
):
    """Subclass of GenericSchedulingAutoCpSolver for single mode problems.

    Give access to task intervals without dealing with modes.

    """

    problem: SinglemodeProblem[Task]

    def get_subtask_interval(self, task: Task, i_subtask: int) -> IntervalVar:
        """Task interval with fixed duration, single mode."""
        if self.no_scheduling:
            raise RuntimeError(
                "You choose to skip scheduling via `no_scheduling` variable. "
                "No task interval variable exists."
            )
        if self.needs_task_intervals:
            return super().get_subtask_interval(task=task, i_subtask=i_subtask)
        else:
            return self.get_subtask_mode_interval(
                task=task, i_subtask=i_subtask, mode=self.problem.default_mode
            )
