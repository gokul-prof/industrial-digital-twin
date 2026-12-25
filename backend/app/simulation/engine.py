"""Sensor simulator. The same physics generates the live stream and the training data.

Degradation: d = (age / life) ** 3, from 0 (new) to 1 (functional failure).
Faults: occasional short abnormal events on a single sensor.
"""
import math
import random

from app.simulation.profiles import MODES, PROFILES, SENSORS, expected

# Sensor shift at full failure (d = 1), in units of normal spread
WEAR_EFFECT = {"temperature": 9.0, "vibration": 12.0, "pressure": -6.0, "rpm": -5.0}

FAULTS = {
    "overheat": ("temperature", 7.0),
    "vibration_burst": ("vibration", 8.0),
    "pressure_drop": ("pressure", -7.0),
    "pressure_surge": ("pressure", 7.0),
    "rpm_instability": ("rpm", 7.0),
}


class MachineSim:
    def __init__(self, profile: str, age_hours: float = 0, life_hours: float = 800,
                 seed: int | None = None, fault_rate: float = 0.006):
        if profile not in PROFILES:
            raise ValueError(f"Unknown profile: {profile}")
        self.profile = profile
        self.age = age_hours
        self.life = life_hours
        self.rng = random.Random(seed)
        self.fault_rate = fault_rate
        self.fault: str | None = None
        self.fault_ticks = 0
        self.mode = "normal"
        self.mode_ticks = 0
        self.tick_no = 0

    @property
    def degradation(self) -> float:
        return min(1.0, (self.age / self.life) ** 3)

    @property
    def rul(self) -> float:
        return max(0.0, self.life - self.age)

    @property
    def failed(self) -> bool:
        return self.age >= self.life

    def step(self, hours: float) -> dict:
        rng = self.rng
        self.tick_no += 1
        self.age = min(self.life, self.age + hours)

        if self.mode_ticks <= 0:
            self.mode = rng.choices(list(MODES), weights=[6, 2, 1, 1])[0]
            self.mode_ticks = rng.randint(30, 90)
        self.mode_ticks -= 1
        mean, var = MODES[self.mode]
        if self.mode == "cyclic":
            mean += 15 * math.sin(self.tick_no / 5)
        load = min(100.0, max(20.0, rng.gauss(mean, var)))

        if self.fault_ticks <= 0:
            self.fault = None
            if rng.random() < self.fault_rate:
                self.fault = rng.choice(list(FAULTS))
                self.fault_ticks = rng.randint(3, 8)
        self.fault_ticks -= 1

        d = self.degradation
        reading = {}
        for sensor in SENSORS:
            spread = PROFILES[self.profile][sensor][1]
            z = rng.gauss(0, 0.7) + WEAR_EFFECT[sensor] * d
            if sensor == "rpm":  # worn machines also run less steadily
                z += rng.gauss(0, 2.0 * d)
            if self.fault and FAULTS[self.fault][0] == sensor:
                z += FAULTS[self.fault][1] * (rng.choice([-1, 1]) if sensor == "rpm" else 1)
            reading[sensor] = round(max(0.0, expected(self.profile, sensor, load) + z * spread), 3)
        reading["load"] = round(load, 2)
        reading["mode"] = self.mode
        reading["status"] = "Failed" if self.failed else "Running"
        return reading
