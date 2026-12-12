"""Episode-level behavior selection from student validation performance."""
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class TeacherDecayScheduler:
    guidance: str = 'on'
    p_init: float = 0.5
    teacher_sr: float = 0.0
    rho: float = 0.0

    def __post_init__(self):
        if self.guidance == 'off':
            self.rho = 1.0

    def update_eval(self, student_sr):
        if self.guidance == 'off' or self.teacher_sr <= 1e-9:
            self.rho = 1.0
        else:
            self.rho = float(np.clip(student_sr / self.teacher_sr, 0.0, 1.0))

    def current(self):
        p_teacher = 0.0 if self.guidance == 'off' else self.p_init * (1.0 - self.rho)
        return self.rho, p_teacher

    def episode_actor(self, rng):
        _, p_teacher = self.current()
        return 'teacher' if rng.random() < p_teacher else 'student'

    def state_dict(self):
        return asdict(self)
