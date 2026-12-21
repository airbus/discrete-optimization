#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from __future__ import annotations

import logging
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from discrete_optimization.generic_tasks_tools.allocation import (
    AllocationSolution,
    NoUnaryResource,
)
from discrete_optimization.generic_tasks_tools.allocation_preemptive import (
    WithoutAllocationPreemptiveProblem,
)
from discrete_optimization.generic_tasks_tools.batching import (
    BatchingProblem,
)
from discrete_optimization.generic_tasks_tools.calendar_resource import (
    Resource,
)
from discrete_optimization.generic_tasks_tools.cumulative_resource import (
    CumulativeResource,
)
from discrete_optimization.generic_tasks_tools.entities import (
    DummyEntity,
    VariableBatchEntity,
)
from discrete_optimization.generic_tasks_tools.enums import AbsentValue, StartOrEnd
from discrete_optimization.generic_tasks_tools.exclusions import NoExclusionResource
from discrete_optimization.generic_tasks_tools.generic_scheduling import (
    GenericSchedulingProblem,
)
from discrete_optimization.generic_tasks_tools.generic_scheduling_utils import Objective
from discrete_optimization.generic_tasks_tools.multimode import (
    SinglemodeProblem,
)
from discrete_optimization.generic_tasks_tools.non_renewable_resource import (
    WithoutNonRenewableResourceProblem,
)
from discrete_optimization.generic_tasks_tools.objectives.objective_computer import (
    ObjectiveComputer,
)
from discrete_optimization.generic_tasks_tools.objectives.routing_costs import (
    RoutingCostComputer,
)
from discrete_optimization.generic_tasks_tools.objectives.weighted_number_late_tasks import (
    WeightedNumberLateTasksInBatchComputer,
)
from discrete_optimization.generic_tasks_tools.objectives.weighted_sum_start_or_end import (
    WeightedSumStartEndObjectiveComputer,
)
from discrete_optimization.generic_tasks_tools.precedence import (
    WithoutPrecedenceProblem,
)
from discrete_optimization.generic_tasks_tools.resource_blocking import (
    BlockingConstraintMetadata,
    BlockingMode,
    SpanBlockingConstraint,
)
from discrete_optimization.generic_tasks_tools.routing import (
    OrderedRoutingEntity,
    RoutingEntity,
)
from discrete_optimization.generic_tasks_tools.scheduling import (
    SchedulingSolution,
)
from discrete_optimization.generic_tasks_tools.skill import (
    NoSkill,
    Skill,
    WithoutSkillProblem,
)
from discrete_optimization.generic_tasks_tools.utils import (
    optional_override_implem,
)
from discrete_optimization.generic_tools.do_problem import (
    EncodingRegister,
    ModeOptim,
    ObjectiveDoc,
    ObjectiveHandling,
    ObjectiveRegister,
    Solution,
    TypeObjective,
)
from discrete_optimization.generic_tools.encoding_register import Permutation

logger = logging.getLogger(__name__)
Task = int
TaskAttribute = int
Machine = int
Batch = int
UnaryResource = tuple[Machine, Batch]
NonRenewableResource = str
NonSkillCumulativeResource = str


@dataclass
class ScheduleInfo:
    """
    Describe the batch
    """

    tasks: set[Task]
    task_attribute: TaskAttribute
    start_time: int
    end_time: int
    machine_batch_index: UnaryResource  # tuple of (machine index, batch index)


class OvenSchedulingSolution(
    SchedulingSolution[Task],
    AllocationSolution[Task, UnaryResource],
):
    """
    Represents a solution to the Oven Scheduling Problem.
    """

    problem: OvenSchedulingProblem

    def __init__(
        self,
        problem: "OvenSchedulingProblem",
        schedule_per_machine: dict[Machine, list[ScheduleInfo]],
    ):
        """
        Initializes a solution.
        """
        super().__init__(problem)
        self.problem = problem
        self.schedule_per_machine = schedule_per_machine
        self.schedule_per_task: dict[Task, tuple[int, int]] = {}
        for machine in self.schedule_per_machine:
            for batch in self.schedule_per_machine[machine]:
                for t in batch.tasks:
                    self.schedule_per_task[t] = (batch.start_time, batch.end_time)

    def copy(self) -> "OvenSchedulingSolution":
        """Creates a deep copy of the solution."""
        return OvenSchedulingSolution(self.problem, deepcopy(self.schedule_per_machine))

    def get_end_time(self, task: Task) -> int | AbsentValue:
        if self.is_present(task):
            return self.schedule_per_task[task][1]
        else:
            return AbsentValue.ABSENT

    def get_start_time(self, task: Task) -> int | AbsentValue:
        if self.is_present(task):
            return self.schedule_per_task[task][0]
        else:
            return AbsentValue.ABSENT

    def get_summary_string(self) -> str:
        """Generate a human-readable summary of the solution.

        Returns:
            A formatted string describing the solution
        """
        lines = []
        lines.append("=" * 80)
        lines.append("OVEN SCHEDULING SOLUTION SUMMARY")
        lines.append("=" * 80)

        # Evaluate the solution
        evaluation = self.problem.evaluate(self)
        lines.append("\nObjective Values:")
        lines.append(
            f"  Processing time: {evaluation[Objective.WEIGHTED_SUM_START_OR_END]}"
        )
        lines.append(
            f"  Late jobs: {evaluation[Objective.WEIGHTED_NB_LATE_TASKS_BATCH]}"
        )
        lines.append(f"  Setup cost: {evaluation[Objective.ROUTING_COSTS]}")

        # Feasibility check
        is_feasible = self.problem.satisfy(self)
        lines.append(f"\nSolution is feasible: {is_feasible}")

        # Schedule details
        lines.append(f"\nSchedule Details:")
        total_batches = sum(
            len(batches) for batches in self.schedule_per_machine.values()
        )
        lines.append(f"  Total batches: {total_batches}")
        lines.append(f"  Total tasks: {self.problem.n_jobs}")

        lines.append("\nPer-Machine Schedule:")
        for machine in range(self.problem.n_machines):
            batches = self.schedule_per_machine[machine]
            lines.append(f"\n  Machine {machine}: {len(batches)} batches")

            for i, batch in enumerate(batches):
                lines.append(f"    Batch {i}:")
                lines.append(
                    f"      Tasks: {sorted(batch.tasks)} ({len(batch.tasks)} tasks)"
                )
                lines.append(f"      Attribute: {batch.task_attribute}")
                lines.append(
                    f"      Time window: [{batch.start_time}, {batch.end_time}]"
                )
                lines.append(f"      Duration: {batch.end_time - batch.start_time}")

                # Calculate setup for this batch
                if i == 0:
                    prev_attr = self.problem.machines_data[machine].initial_attribute
                else:
                    prev_attr = batches[i - 1].task_attribute
                setup_time = self.problem.setup_times[prev_attr][batch.task_attribute]
                setup_cost = self.problem.setup_costs[prev_attr][batch.task_attribute]
                lines.append(
                    f"      Setup time: {setup_time}, Setup cost: {setup_cost}"
                )

        lines.append("\n" + "=" * 80)
        return "\n".join(lines)

    def print_summary(self):
        """Print a human-readable summary of the solution."""
        print(self.get_summary_string())

    def is_allocated(self, task: Task, unary_resource: UnaryResource) -> bool:
        machine, index = unary_resource
        if index < len(self.schedule_per_machine[machine]):
            return task in self.schedule_per_machine[machine][index].tasks
        return False

    def get_max_nb_batch_per_machine(self) -> int:
        """
        Get the maximum number of batches used on any machine in this solution.

        This is useful for configuring CP-SAT models with warm-start: instead of
        using a large default, we can set max_nb_batch close to what the warm-start
        solution uses, reducing the model size.

        Returns:
            Maximum number of batches across all machines
        """
        if not self.schedule_per_machine:
            return 0
        return max(
            len(self.schedule_per_machine.get(m, []))
            for m in range(self.problem.n_machines)
        )

    def is_present(self, task: Task) -> bool:
        return task in self.schedule_per_task


@dataclass
class TaskData:
    attribute: TaskAttribute
    min_duration: int
    max_duration: int
    earliest_start: int
    latest_end: int
    eligible_machines: set[Machine]
    size: int


@dataclass
class MachineData:
    capacity: int
    initial_attribute: TaskAttribute
    availability: list[tuple[int, int]]


class OvenSchedulingProblem(
    GenericSchedulingProblem[
        Task,
        NoUnaryResource,
        NoSkill,
        NonSkillCumulativeResource,
        NonRenewableResource,
        NoExclusionResource,
    ],
    WithoutSkillProblem[
        Task, NoUnaryResource, NonSkillCumulativeResource, NoUnaryResource
    ],
    SinglemodeProblem[Task],
    WithoutNonRenewableResourceProblem[Task, NoUnaryResource],
    WithoutAllocationPreemptiveProblem[Task],
    WithoutPrecedenceProblem[Task],
    BatchingProblem[Task],
):
    """Defines an instance of the Oven Scheduling Problem (OSP) and its evaluation logic.

    Now inherits from GenericSchedulingProblem with full batching support including:
    - Task attributes (product types)
    - Setup times/costs between batches
    - Batch capacity constraints
    - Variable batch durations based on task min/max durations
    - Multiple machines with different capacities
    - Machine availability intervals

    Batch IDs are encoded as (machine_id, batch_index) tuples.
    """

    def get_routing_entities(self) -> list[RoutingEntity]:
        return []

    def get_ordered_routing_entities(self) -> list[OrderedRoutingEntity]:
        return self.ordered_routing_entities

    @optional_override_implem
    def get_task_start_or_end_lower_bound(
        self, task: Task, start_or_end: StartOrEnd
    ) -> int:
        match start_or_end:
            case StartOrEnd.START:
                return self.tasks_data[task].earliest_start
            case StartOrEnd.END:
                return (
                    self.tasks_data[task].earliest_start
                    + self.tasks_data[task].min_duration
                )

    def get_cumulative_resource_consumption(
        self, resource: CumulativeResource, task: Task, mode: int
    ) -> int:
        return 0

    def get_resource_availabilities(
        self, resource: Resource
    ) -> list[tuple[int, int, int]]:
        from_res_to_index = {f"m_{i}": i for i in range(self.n_machines)}
        machine_data = self.machines_data[from_res_to_index[resource]]
        return [(st, end, 1) for st, end in machine_data.availability]

    def get_span_blocking_constraints(
        self,
    ) -> list[SpanBlockingConstraint[CumulativeResource]]:
        list_span_blocking_constraints = []
        for i in range(self.n_machines):
            for entity in self._entities_per_machine[i]:
                list_span_blocking_constraints.append(
                    SpanBlockingConstraint(
                        metadata=BlockingConstraintMetadata(
                            mode=BlockingMode.ACTIVE,
                            description=f"consume_machine_{i}_{entity.entity_id}",
                            name_choice="",
                        ),
                        default_resource_blocked={f"m_{i}": 1},
                        choice_resource_blocked={},
                        entity=entity,
                    )
                )
        return list_span_blocking_constraints

    def __init__(
        self,
        n_jobs: int,
        n_machines: int,
        tasks_data: list[TaskData],
        machines_data: list[MachineData],
        setup_costs: list[list[int]],
        setup_times: list[list[int]],
        max_batches_per_machine: int = 10,
    ):
        """Initializes the problem with all its parameters.

        Args:
            n_jobs: Number of tasks/jobs
            n_machines: Number of machines/ovens
            tasks_data: List of TaskData for each task
            machines_data: List of MachineData for each machine
            setup_costs: Matrix of setup costs between attributes
            setup_times: Matrix of setup times between attributes
            max_batches_per_machine: Maximum number of batches per machine (default: 10)
        """
        self.n_jobs = n_jobs
        self.n_machines = n_machines
        self.tasks_data = tasks_data
        self.machines_data = machines_data
        self.fix_availability_intervals()
        self.setup_costs = setup_costs
        self.setup_times = setup_times
        self.max_batches_per_machine = max_batches_per_machine
        self.additional_data = {}

        # Create batch entities: (machine_id, batch_index) for each machine
        self._batch_entities = []
        self._entities_per_machine = {}
        self.ordered_routing_entities = []
        for machine in range(n_machines):
            # Get tasks eligible for this machine
            self._entities_per_machine[machine] = []
            eligible_tasks = frozenset(
                task
                for task in range(n_jobs)
                if machine in tasks_data[task].eligible_machines
            )

            for batch_idx in range(max_batches_per_machine):
                batch_id = (machine, batch_idx)
                entity = VariableBatchEntity(
                    batch_id=batch_id, candidate_tasks=eligible_tasks
                )
                self._entities_per_machine[machine].append(entity)
                self._batch_entities.append(entity)
            d = DummyEntity(
                start=0,
                end=0,
                attribute=self.machines_data[machine].initial_attribute,
                id_entity=f"init_entity_{machine}",
            )
            list_entities = [d] + self._entities_per_machine[machine]
            attributes = list(range(len(self.setup_costs)))
            self.ordered_routing_entities.append(
                OrderedRoutingEntity(
                    entities=frozenset(list_entities),
                    list_entities=list_entities,
                    attributes=list(range(len(self.setup_costs))),
                    cumul_dimensions=["cost"],
                    possible_attributes={
                        ent: {d.attribute} if ent == d else set(attributes)
                        for ent in list_entities
                    },
                    transition_times=np.array(self.setup_times),
                    cumul_matrix={"cost": np.array(self.setup_costs)},
                    has_to_be_visited={ent: False for ent in list_entities},
                )
            )

    @optional_override_implem
    def get_min_task_duration_in_batch(self, task: Task) -> int:
        return self.tasks_data[task].min_duration

    @optional_override_implem
    def get_max_task_duration_in_batch(self, task: Task) -> int:
        return self.tasks_data[task].max_duration

    @optional_override_implem
    def get_entity_precedence_constraints(self):
        """Enforce temporal precedence: batch[i] must finish before batch[i+1] starts."""
        succ = defaultdict(list)
        batch_entities = self.get_batch_entities()
        for i in range(len(batch_entities) - 1):
            succ[batch_entities[i]] = [batch_entities[i + 1]]
        for machine in self._entities_per_machine:
            batch_entities = self._entities_per_machine[machine]
            for i in range(len(batch_entities) - 1):
                succ[batch_entities[i]].append(batch_entities[i + 1])
        return succ

    def get_list_objective_computer(self) -> list[ObjectiveComputer]:
        dict_weight = {}
        for b in self._batch_entities:
            dict_weight[b] = {StartOrEnd.END: 1, StartOrEnd.START: -1}
        add = self.additional_data
        list_obj = list()
        list_obj.append(
            WeightedSumStartEndObjectiveComputer(
                problem=self,
                weight_objective=add.get("weight_processing", 1),
                dict_weight=dict_weight,
            )
        )
        list_obj.append(
            WeightedNumberLateTasksInBatchComputer(
                problem=self,
                weight_objective=add.get("weight_tardiness", 1),
                max_end_and_weight={
                    task: (self.tasks_data[task].latest_end, 1)
                    for task in self.tasks_list
                },
            )
        )
        list_obj.append(
            RoutingCostComputer(
                problem=self,
                weight_objective=add.get("weight_setup_cost", 1),
                weight_per_routing_entities={
                    r_ent: {"cost": 1} for r_ent in self.ordered_routing_entities
                },
            )
        )
        return list_obj

    @property
    def non_skill_cumulative_resources_list(self) -> list[Skill]:
        return [f"m_{i}" for i in range(self.n_machines)]

    def get_task_mode_duration(self, task: Task, mode: int) -> int:
        return self.tasks_data[task].min_duration

    def get_makespan_upper_bound(self) -> int:
        return 100000

    @property
    def tasks_list(self) -> list[Task]:
        return list(range(self.n_jobs))

    def get_set_task_attributes(self) -> set[TaskAttribute]:
        return set([td.attribute for td in self.tasks_data])

    def fix_availability_intervals(self):
        for m_data in self.machines_data:
            fixed_m = [m_data.availability[0]]
            for slot in m_data.availability[1:]:
                if slot[0] == fixed_m[-1][1]:
                    fixed_m[-1] = (fixed_m[-1][0], slot[1])
                else:
                    fixed_m.append(slot)
            m_data.availability = fixed_m

    def get_task_modes(self, task: Task) -> list[int]:
        """Single mode problem."""
        return [1]

    # BatchingProblem implementation
    def get_batch_entities(self) -> list[VariableBatchEntity[Task]]:
        """Return all batch entities."""
        return self._batch_entities

    def get_candidate_tasks_for_batch(
        self, batch_id: tuple[int, int]
    ) -> frozenset[Task]:
        """Get tasks eligible for this batch (based on machine eligibility)."""
        machine, _ = batch_id
        return frozenset(
            task
            for task in range(self.n_jobs)
            if machine in self.tasks_data[task].eligible_machines
        )

    def get_task_attribute(self, task: Task) -> TaskAttribute:
        """Return product type/attribute of a task."""
        return self.tasks_data[task].attribute

    def get_task_size(self, task: Task) -> int:
        """Return size of a task (for capacity constraint)."""
        return self.tasks_data[task].size

    def get_batch_capacity(self, batch_id: tuple[int, int]) -> int:
        """Return capacity of a batch (machine-dependent)."""
        machine, _ = batch_id
        return self.machines_data[machine].capacity

    def is_batch_optional(self, batch_id: tuple[int, int]) -> bool:
        """Batches can be empty (unused)."""
        return True

    def must_be_batched(self, task: Task) -> bool:
        """All tasks must be assigned to a batch."""
        return True

    def can_be_batched(self, task: Task) -> bool:
        """All tasks can be batched."""
        return True

    def can_batch_together(self, task1: Task, task2: Task) -> bool:
        """Tasks can batch together if they have the same attribute."""
        return self.get_task_attribute(task1) == self.get_task_attribute(task2)

    def get_batch_duration_bounds(
        self, batch_id: tuple[int, int], tasks: frozenset[Task]
    ) -> tuple[int | None, int | None]:
        """Batch duration must accommodate all tasks' min/max duration constraints."""
        if not tasks:
            return None, None

        # Minimum duration: max of all task min_durations
        min_duration = max(self.tasks_data[task].min_duration for task in tasks)
        # Maximum duration: min of all task max_durations
        max_duration = min(self.tasks_data[task].max_duration for task in tasks)

        return min_duration, max_duration

    def get_batch_presence_chains(self) -> list[list[tuple[int, int]]]:
        """One presence chain per machine for symmetry breaking."""
        chains = []
        for machine in range(self.n_machines):
            chain = [
                (machine, batch_idx)
                for batch_idx in range(self.max_batches_per_machine)
            ]
            chains.append(chain)
        return chains

    # TimeWindowProblem implementation
    def get_task_time_window_start_lower_bound(self, task: Task) -> int | None:
        return self.tasks_data[task].earliest_start

    def get_task_time_window_end_upper_bound(self, task: Task) -> int | None:
        return self.tasks_data[task].latest_end

    def get_solution_type(self) -> type[Solution]:
        """Returns the solution class type."""
        from discrete_optimization.ovensched.solution_vector import (
            VectorOvenSchedulingSolution,
        )

        return VectorOvenSchedulingSolution

    def get_objective_register(self) -> ObjectiveRegister:
        """Defines the problem's objectives."""
        if "additional_data" in self.__dict__.keys() and self.additional_data:
            add = self.additional_data
            return ObjectiveRegister(
                objective_sense=ModeOptim.MINIMIZATION,
                objective_handling=ObjectiveHandling.AGGREGATE,
                dict_objective_to_doc={
                    Objective.WEIGHTED_SUM_START_OR_END: ObjectiveDoc(
                        type=TypeObjective.OBJECTIVE,
                        default_weight=add.get("weight_processing", 1),
                    ),
                    Objective.WEIGHTED_NB_LATE_TASKS_BATCH: ObjectiveDoc(
                        type=TypeObjective.OBJECTIVE,
                        default_weight=add.get("weight_tardiness", 1),
                    ),
                    Objective.ROUTING_COSTS: ObjectiveDoc(
                        type=TypeObjective.OBJECTIVE,
                        default_weight=add.get("weight_setup_cost", 1),
                    ),
                },
            )
        else:
            return ObjectiveRegister(
                objective_sense=ModeOptim.MINIMIZATION,
                objective_handling=ObjectiveHandling.AGGREGATE,
                dict_objective_to_doc={
                    Objective.WEIGHTED_SUM_START_OR_END: ObjectiveDoc(
                        type=TypeObjective.OBJECTIVE, default_weight=1
                    ),
                    Objective.WEIGHTED_NB_LATE_TASKS_BATCH: ObjectiveDoc(
                        type=TypeObjective.OBJECTIVE, default_weight=1
                    ),
                    Objective.ROUTING_COSTS: ObjectiveDoc(
                        type=TypeObjective.OBJECTIVE, default_weight=1
                    ),
                },
            )

    def get_attribute_register(self) -> EncodingRegister:
        """Defines the solution's encoding."""
        return EncodingRegister(
            dict_attribute_to_type={"permutation": Permutation(range(self.n_jobs))}
        )

    def get_dummy_solution(self, **kwargs) -> Solution:
        """
        Generate a dummy (random) solution using the vector-based encoding.

        This creates a VectorOvenSchedulingSolution with a random permutation,
        which is then decoded into a feasible schedule using the greedy decoder.

        Args:
            **kwargs: Optional arguments:
                - random_seed: Random seed for reproducibility
                - max_open_batches: Max open batches for decoder (default: use class default)

        Returns:
            VectorOvenSchedulingSolution with random permutation
        """
        import numpy as np

        from discrete_optimization.ovensched.solution_vector import (
            VectorOvenSchedulingSolution,
            generate_random_permutation,
        )

        # Set random seed if provided
        if "random_seed" in kwargs:
            np.random.seed(kwargs["random_seed"])

        # Generate random permutation
        permutation = generate_random_permutation(self)

        # Create vector solution (will be decoded lazily)
        solution = VectorOvenSchedulingSolution(
            problem=self,
            permutation=permutation,
        )

        return solution

    def satisfy(self, variable: OvenSchedulingSolution) -> bool:
        """
        Checks if a solution is feasible by verifying static and temporal constraints.

        If a timed_schedule is already cached in the solution, this function will
        validate the cached timings. Otherwise, it will attempt to compute them.
        """
        # 1. Perform all static checks first (job uniqueness, attributes, capacity, etc.)
        all_jobs = set(range(self.n_jobs))
        scheduled_jobs = set()
        for m in variable.schedule_per_machine:
            capacity = self.machines_data[m].capacity
            for i_batch in range(len(variable.schedule_per_machine[m])):
                schedule_info: ScheduleInfo = variable.schedule_per_machine[m][i_batch]
                batch_tasks = schedule_info.tasks
                # 1. Check if tasks are not already scheduled
                if not batch_tasks.isdisjoint(scheduled_jobs):
                    logger.info("Some tasks are scheduled several time")
                    return False
                scheduled_jobs.update(batch_tasks)
                attribute_batch = schedule_info.task_attribute
                attributes = [self.tasks_data[j].attribute for j in batch_tasks]
                # 2. Check that all the tasks in the batch have the same attribute
                if not all(a == attribute_batch for a in attributes):
                    logger.info(f"Different attributes in a given batch {m, i_batch}")
                    return False
                # 3. Check capacity of the batch.
                if sum(self.tasks_data[j].size for j in batch_tasks) > capacity:
                    logger.info(f"Capacity of the {m, i_batch} batch is broken")
                    return False
                # 4. Check task eligibility to the machine
                for task in batch_tasks:
                    if m not in self.tasks_data[task].eligible_machines:
                        logger.info(f"Machine {m} is not eligible for task {task}")
                        return False
                # 5. Check duration compatibility inside the batch
                if max(self.tasks_data[j].min_duration for j in batch_tasks) > min(
                    self.tasks_data[j].max_duration for j in batch_tasks
                ):
                    logger.info(f"Duration incompatible in the {m, i_batch} batch")
                    return False
                # 6. Check if batch duration is coherent with the tasks inside :
                dur = schedule_info.end_time - schedule_info.start_time
                if dur > min(self.tasks_data[j].max_duration for j in batch_tasks):
                    logger.info(f"Duration of batch {m, i_batch} is too high")
                    return False
                if dur < max(self.tasks_data[j].min_duration for j in batch_tasks):
                    logger.info(
                        f"Duration of batch {m, i_batch} is too low for one task in the batch"
                    )
                    return False
                # 7. Check if the batch is done at an availability interval.
                start_time = schedule_info.start_time
                end_time = schedule_info.end_time
                is_in_valid_window = any(
                    avail_start <= start_time and end_time <= avail_end
                    for avail_start, avail_end in self.machines_data[m].availability
                )
                if not is_in_valid_window:
                    logger.info(
                        f"Batch {m, i_batch} is not in valid window for machine {m}"
                    )
                    logger.debug(
                        start_time, end_time, self.machines_data[m].availability
                    )
                    return False
                if any(
                    start_time < self.tasks_data[j].earliest_start for j in batch_tasks
                ):
                    logger.info(
                        f"Batch {m, i_batch} starts earlier than one task earliest start"
                    )
                    return False
                if i_batch >= 1:
                    prev_batch_attribute = variable.schedule_per_machine[m][
                        i_batch - 1
                    ].task_attribute
                    prev_time = variable.schedule_per_machine[m][i_batch - 1].end_time
                else:
                    prev_batch_attribute = self.machines_data[m].initial_attribute
                    prev_time = 0
                setup_time = self.setup_times[prev_batch_attribute][attribute_batch]
                if start_time < prev_time + setup_time:
                    logger.info(
                        f"Batch {m, i_batch} starts earlier previous batch + setup time"
                    )
                    return False
        if scheduled_jobs != all_jobs:
            logger.info(f"Some jobs are missing")
            return False
        return True

    def evaluate(self, variable: OvenSchedulingSolution) -> dict[str, float]:
        """Evaluates a solution's performance."""
        nb_late_tasks = 0
        processing_time = 0
        setup_cost = 0
        for m in variable.schedule_per_machine:
            for i_batch in range(len(variable.schedule_per_machine[m])):
                batch = variable.schedule_per_machine[m][i_batch]
                start = batch.start_time
                end = batch.end_time
                for task in batch.tasks:
                    if end > self.tasks_data[task].latest_end:
                        nb_late_tasks += 1
                processing_time += end - start
                attribute_i_batch = batch.task_attribute
                if i_batch >= 1:
                    prev_attribute = variable.schedule_per_machine[m][
                        i_batch - 1
                    ].task_attribute
                else:
                    prev_attribute = self.machines_data[m].initial_attribute
                setup_cost += self.setup_costs[prev_attribute][attribute_i_batch]
        return {
            Objective.WEIGHTED_SUM_START_OR_END: processing_time,
            Objective.WEIGHTED_NB_LATE_TASKS_BATCH: nb_late_tasks,
            Objective.ROUTING_COSTS: setup_cost,
        }
