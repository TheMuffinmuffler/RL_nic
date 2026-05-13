"""
Domain randomisation wrapper for QubeFurutaEnv.

On every reset we sample a fresh set of plant parameters, drawing each one from
a uniform interval centred at its nominal value with spread `randomisation`
(fractional). Gravity, encoder cable stiffness, and V_max are not randomised --
the first two because they are physical constants we know precisely, the last
because it is the actuator authority itself.

The previous student project (NTNU AIS4002 2025, Group 1) found that
randomisation around 20 percent gave the best sim-to-real transfer on the
QUBE-Servo 2; >40 percent degraded performance on the real hardware because
the policy started compromising too aggressively for plants we never see in
practice.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from qube_env import QubeFurutaEnv


_RANDOMISED_KEYS = (
    "m_p", "L_p", "r",
    "J_r", "J_p",
    "D_r", "D_p",
    "R_m", "k_t", "k_m",
)


class DomainRandomisationWrapper(gym.Wrapper):
    """Randomise plant parameters on each reset.

    Args:
        env:           QubeFurutaEnv instance (or a wrapped version of one).
        randomisation: fractional spread. params drawn uniformly from
                       [(1-r) * nominal, (1+r) * nominal] where nominal is
                       env.DEFAULTS[key]. r=0 disables.
        seed:          rng seed for the randomiser (independent of env seed).
    """

    def __init__(
        self,
        env: QubeFurutaEnv,
        randomisation: float = 0.20,
        seed: int | None = None,
    ):
        super().__init__(env)
        if randomisation < 0:
            raise ValueError("randomisation must be non-negative")
        self.randomisation = float(randomisation)
        self._rng = np.random.default_rng(seed)
        # Nominal parameter values come from the underlying env.
        self._nominal = {k: env.unwrapped.params[k] for k in _RANDOMISED_KEYS}

    def reset(self, *, seed=None, options=None):
        if self.randomisation > 0:
            r = self.randomisation
            new_params = {
                k: nominal * float(self._rng.uniform(1.0 - r, 1.0 + r))
                for k, nominal in self._nominal.items()
            }
            # Mutate the underlying env's params dict in place; the dynamics
            # functions read from this dict on every step.
            self.env.unwrapped.params.update(new_params)
        return self.env.reset(seed=seed, options=options)
