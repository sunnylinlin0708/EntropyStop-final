from collections import deque
from statistics import fmean

from .common import EntropyStopRule


class EMAStopRule(EntropyStopRule):
    def __init__(self, alpha: float = 0.3, **kwargs):
        super().__init__(**kwargs)
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.smoothed = None

    def step(self, metric_value: float) -> bool:
        if self.smoothed is None:
            self.smoothed = metric_value
        else:
            self.smoothed = (
                self.alpha * metric_value + (1 - self.alpha) * self.smoothed
            )
        return super().step(self.smoothed)


class MAStopRule(EntropyStopRule):
    def __init__(self, window: int = 5, **kwargs):
        super().__init__(**kwargs)
        if window < 1:
            raise ValueError("window must be at least 1")
        self.recent = deque(maxlen=window)

    def step(self, metric_value: float) -> bool:
        self.recent.append(metric_value)
        return super().step(fmean(self.recent))