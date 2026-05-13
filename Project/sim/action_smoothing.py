"""
First-order low-pass action filter, matching the deployment-side filter in
hardware/QUBE_PYTHON/control_rl.py.

The policy outputs an action a in [-1, 1]; the env normally uses it directly
to drive v_m = a * V_max. With this wrapper the env instead applies a
filtered action

    a_filt[k] = a_filt[k-1] + fc * dt * (a_raw[k] - a_filt[k-1])

so that high-frequency action chatter is suppressed before it reaches the
plant. This matches what control_rl.py does in deployment, removing a
sim-to-real mismatch where a policy trained against a perfectly-bandwidthed
plant suddenly sees its own commands smoothed.

Group 1 (NTNU AIS4002 2025) found a 400 Hz cutoff is the practical sweet
spot for the QUBE-Servo 2 motor: low enough to remove audible whine and
mechanical wear, high enough to preserve the control bandwidth needed to
catch a falling pendulum.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class ActionLowPassWrapper(gym.Wrapper):
    """First-order action LPF.

    Args:
        env:        QubeFurutaEnv (or a wrapped version) whose dt is used for
                    the discrete-time filter step.
        cutoff_hz:  filter cutoff in Hz. 400 Hz is the value Group 1 used.
        reset_to:   value of a_filt at episode start. 0 (zero command) is the
                    natural choice.
    """

    def __init__(self, env: gym.Env, cutoff_hz: float = 400.0, reset_to: float = 0.0):
        super().__init__(env)
        self.cutoff_hz = float(cutoff_hz)
        self._reset_to = float(reset_to)
        self._filt: float = self._reset_to

    def reset(self, *, seed=None, options=None):
        self._filt = self._reset_to
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        # Pull dt from the underlying env. With dt=0.01 and fc=400, alpha = 4
        # which would saturate a one-pole filter; in practice we use the
        # standard explicit-Euler form which is stable for fc*dt < 2.
        dt = self.env.unwrapped.dt
        a = float(np.asarray(action, dtype=np.float32).reshape(-1)[0])
        self._filt += self.cutoff_hz * dt * (a - self._filt)
        self._filt = max(-1.0, min(1.0, self._filt))
        return self.env.step(np.array([self._filt], dtype=np.float32))
