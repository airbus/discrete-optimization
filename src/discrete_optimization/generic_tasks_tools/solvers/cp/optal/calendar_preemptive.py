#  Copyright (c) 2026 AIRBUS and its affiliates.
#  This source code is licensed under the MIT license found in the
#  LICENSE file in the root directory of this source tree.
from enum import Enum
from typing import Generic

import numpy as np

from discrete_optimization.generic_tasks_tools.base import Task
from discrete_optimization.generic_tasks_tools.calendar_preemptive import (
    CalendarKey,
    CumulativeResource,
    OtherCalendarResource,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.base.calendar_preemptive import (
    CalendarPreemptiveCpSolver,
)
from discrete_optimization.generic_tasks_tools.solvers.cp.optal.multimode_scheduling import (
    MultimodeSchedulingOptalSolver,
)


class ModelingCalendarPreemptive(Enum):
    INDICATOR = 0
    ELEMENT = 1
    INTEGRAL = 2


class CalendarPreemptiveOptalSolver(
    CalendarPreemptiveCpSolver[Task, CumulativeResource, OtherCalendarResource],
    MultimodeSchedulingOptalSolver[Task],
    Generic[Task, CumulativeResource, OtherCalendarResource],
):
    calendar_step_functions: dict[CalendarKey, np.ndarray]

    def create_preemptive_duration_constraints(
        self,
        modeling: ModelingCalendarPreemptive = ModelingCalendarPreemptive.INTEGRAL,
    ):
        match modeling:
            case ModelingCalendarPreemptive.INDICATOR:
                self.constraint_duration_of_tasks_indicator()
            case ModelingCalendarPreemptive.ELEMENT:
                self.constraint_duration_of_tasks_element()
            case ModelingCalendarPreemptive.INTEGRAL:
                self.constraint_duration_of_task_integral()
            case _:
                raise NotImplementedError(
                    f"{modeling} is not supported in calendar preemptive modeler"
                )

    def constraint_duration_of_task_integral(self):
        self.create_calendar_step_function()
        durs = self.problem.get_calendar_preemption_data().durations
        for task, mode in durs:
            key = self.problem.get_calendar_preemption_data().task_mode_to_calendar[
                task, mode
            ]
            duration = self.problem.get_task_mode_duration(task, mode)
            nb_modes = len(self.problem.get_task_modes(task))
            if nb_modes == 1:
                itv = self.get_task_interval(task)
                self.cp_model.forbid_start(itv, self.calendar_step_functions[key])
                # self.cp_model.forbid_end(itv, self.calendar_step_functions[key])
                # not really because of convention what we want
                self.cp_model.enforce(
                    self.cp_model.eval(self.calendar_step_functions[key], itv.end() - 1)
                    != 0
                )
                if self.problem.is_optional(task):
                    self.cp_model.enforce(
                        self.cp_model.implies(
                            itv.presence(),
                            self.cp_model.integral(
                                self.calendar_step_functions[key], itv
                            )
                            == int(duration),
                        )
                    )
                else:
                    self.cp_model.enforce(
                        self.cp_model.integral(self.calendar_step_functions[key], itv)
                        == int(duration)
                    )
                continue
            itv = self.get_task_mode_interval(task=task, mode=mode)
            presence_of_mode = itv.presence()
            self.cp_model.forbid_start(itv, self.calendar_step_functions[key])
            # self.cp_model.forbid_end(itv, self.calendar_step_functions[key])
            # not really because of convention what we want
            self.cp_model.enforce(
                self.cp_model.eval(self.calendar_step_functions[key], itv.end() - 1)
                != 0
            )
            # Avoid to artificially start/finish later than needed
            self.cp_model.enforce(
                self.cp_model.implies(
                    presence_of_mode,
                    self.cp_model.integral(self.calendar_step_functions[key], itv)
                    == int(duration),
                )
            )

    def create_calendar_step_function(self):
        self.calendar_step_functions = {}
        resource_cal_dict = (
            self.problem.get_calendar_preemption_data().resource_calendar_dict
        )
        for calendar_key in resource_cal_dict:
            array = resource_cal_dict[calendar_key]
            initial_value = array[0]
            list_val = [(0, int(initial_value))]
            for t in range(1, array.shape[0]):
                if array[t] != array[t - 1]:
                    list_val.append((t, int(array[t])))
            self.calendar_step_functions[calendar_key] = self.cp_model.step_function(
                list_val
            )
