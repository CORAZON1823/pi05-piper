"""Thread-safe action timeline shared by the HTTP bridge and 30 Hz controller.

Python 3.8 compatible: the ROS environment imports this module too. This queue
contains native absolute 14-dimensional actions, never normalized model values.
"""

import threading

import numpy as np


class ActionTimeline:
    def __init__(self, horizon=32):
        self.horizon = horizon
        self.lock = threading.RLock()
        self.step = 0
        self.start = 0
        self.actions = None
        self.revision = 0
        self.limit = 0
        self.started = False
        self.stopped = False
        self.error = None

    def configure(self, steps):
        with self.lock:
            if self.started or self.stopped or steps < 0:
                raise ValueError("Cannot reconfigure an active/stopped timeline or use negative steps")
            self.limit = int(steps)

    def status(self):
        with self.lock:
            return {
                "step": self.step,
                "revision": self.revision,
                "started": self.started,
                "stopped": self.stopped,
                "error": self.error,
                "limit": self.limit,
                "plan_start": self.start,
                "remaining": max(0, self.start + self.horizon - self.step) if self.actions is not None else 0,
            }

    def prefix(self):
        with self.lock:
            previous = np.zeros((self.horizon, 14), dtype=np.float32)
            count = 0
            if self.actions is not None:
                offset = self.step - self.start
                count = max(0, self.horizon - offset)
                if count:
                    previous[:count] = self.actions[offset:]
            return previous, count

    def install(self, start_step, revision, actions):
        actions = np.array(actions, dtype=np.float32, copy=True)
        if actions.shape != (self.horizon, 14) or not np.isfinite(actions).all():
            raise ValueError(f"Expected finite {self.horizon}x14 actions")
        actions[:, [6, 13]] = np.clip(actions[:, [6, 13]], 0, 0.08)
        with self.lock:
            if self.stopped or revision != self.revision:
                raise ValueError("Session stopped or plan revision is stale")
            elapsed = self.step - start_step
            if start_step < self.start or not 0 <= elapsed < self.horizon:
                raise ValueError("Prediction arrived outside its action timeline")
            self.start, self.actions = start_step, actions
            self.started = True
            self.revision += 1
            return {**self.status(), "discarded_steps": elapsed}

    def next_action(self):
        """Caller holds lock until publish completes, so install cannot race it."""
        with self.lock:
            if not self.started or self.stopped:
                return None
            if self.limit and self.step >= self.limit:
                self.stop()
                return None
            offset = self.step - self.start
            if not 0 <= offset < self.horizon:
                self.stop("Action queue underrun: inference did not deliver a new plan in time")
                return None
            index, target = self.step, self.actions[offset].copy()
            self.step += 1
            return index, target

    def stop(self, error=None):
        with self.lock:
            self.stopped = True
            self.error = self.error or error
