from contextlib import contextmanager
from dataclasses import dataclass
import signal
import threading
import time
import math


class LimitExceeded(RuntimeError):
    pass


class OperationFailed(RuntimeError):
    pass


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    comp_seconds: float = 0.0
    exec_seconds: float = 0.0

    def cost(self, c):
        return c["alpha"] * ((self.input_tokens + c["output_weight"] * self.output_tokens) / c["n_ref"] + self.comp_seconds / c["time_ref"]) + c["beta"] * (self.calls / c["m_ref"] + self.exec_seconds / c["time_ref"])


class Meter:
    def __init__(self, config, limit, deadline):
        self.c = config
        self.limit = float(limit)
        self.deadline = deadline
        self.usage = Usage()
        self.mode = "comp"
        self.last = time.monotonic()
        self.active = False
        self.call_cap = None

    def tick(self):
        now = time.monotonic()
        if self.active:
            field = self.mode + "_seconds"
            setattr(self.usage, field, getattr(self.usage, field) + now - self.last)
        self.last = now

    def remaining(self):
        self.tick()
        return self.limit - self.usage.cost(self.c)

    def arm(self):
        remaining = self.remaining()
        rate = self.c["alpha" if self.mode == "comp" else "beta"] / self.c["time_ref"]
        seconds = min(remaining / rate, self.deadline - time.monotonic()) - self.c["guard_seconds"]
        if seconds <= 0:
            raise LimitExceeded("Resource or time allowance exhausted")
        if self.active:
            signal.setitimer(signal.ITIMER_REAL, seconds)

    def _alarm(self, signum, frame):
        raise LimitExceeded("Operation interrupted by resource deadline")

    @contextmanager
    def run(self):
        if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "setitimer"):
            raise RuntimeError("Budget enforcement requires a POSIX main-thread worker")
        old = signal.getsignal(signal.SIGALRM)
        if signal.getitimer(signal.ITIMER_REAL)[0] > 0:
            raise RuntimeError("Nested resource meters are unsupported")
        signal.signal(signal.SIGALRM, self._alarm)
        self.active = True
        self.last = time.monotonic()
        try:
            self.arm()
            yield self
            self.arm()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            self.tick()
            self.active = False
            signal.signal(signal.SIGALRM, old)

    @contextmanager
    def execution(self):
        self.tick()
        old = self.mode
        self.mode = "exec"
        try:
            self.arm()
            yield self
        finally:
            self.tick()
            self.mode = old
            self.arm()

    def _add(self, key, n):
        if not isinstance(n, int) or n < 0:
            raise ValueError("Invalid resource count")
        self.tick()
        scale = {"input_tokens": self.c["alpha"] / self.c["n_ref"], "output_tokens": self.c["alpha"] * self.c["output_weight"] / self.c["n_ref"], "calls": self.c["beta"] / self.c["m_ref"]}[key]
        if n * scale >= self.remaining():
            raise LimitExceeded("Discrete resource allowance exhausted")
        setattr(self.usage, key, getattr(self.usage, key) + n)
        self.arm()

    def tokens(self, inputs=0, outputs=0):
        self._add("input_tokens", inputs)
        self._add("output_tokens", outputs)

    def call(self):
        if self.call_cap is not None and self.usage.calls >= self.call_cap:
            raise LimitExceeded("Invocation cap exhausted")
        self._add("calls", 1)

    def cost(self):
        self.tick()
        return self.usage.cost(self.c)

    def time_left(self):
        rate = self.c["alpha" if self.mode == "comp" else "beta"] / self.c["time_ref"]
        return max(0.0, min(self.remaining() / rate, self.deadline - time.monotonic()) - self.c["guard_seconds"])


class Budget:
    def __init__(self, config, initial=None):
        self.c = config
        self.initial = float(config["budget"] if initial is None else initial)
        if not math.isfinite(self.initial) or self.initial <= 0:
            raise ValueError("Invalid budget")
        self.remaining = self.initial
        self.deadline = time.monotonic() + config["episode_seconds"]
        self.usages = []

    def meter(self, limit):
        return Meter(self.c, min(limit, self.remaining), self.deadline)

    def charge(self, meter):
        cost = meter.cost()
        self.usages.append(meter.usage)
        if cost > self.remaining + 1e-8:
            raise RuntimeError(f"Physical resource overrun: {cost} > {self.remaining}")
        self.remaining = max(0.0, self.remaining - cost)
        return cost
