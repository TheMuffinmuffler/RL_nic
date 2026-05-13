"""
Reward wrapper that replaces the env's coupled reward with an additive form
designed to be paired with persistent torque disturbances during training.

Why a different reward shape?

The default env reward couples its centring term to a Gaussian indicator on
alpha, of the form  M * exp(-2 theta^2) * exp(-10 alpha^2). In undisturbed
simulation the post-balance state is perfectly stationary, so the centring
multiplier acts as a free bonus once balance is reached. On hardware,
constant drift forces theta off zero while alpha stays near zero -- exactly
the regime where this multiplier has the steepest gradient, so the policy
issues sharp corrective shoves that destabilise balance.

This wrapper replaces the reward with an additive, always-on quadratic
penalty on theta and dtheta. The gradient is gentle, never amplified by the
balance state, and forces the policy to use small persistent corrective
voltage rather than position-target behaviour. Pair it with
QubeFurutaEnv(tau_dist_max=...) so the simulator actually exposes the
policy to the drift it has to fight.

Reward (per step):

    r_swing  = 0.5 (1 + cos alpha)               in [0, 1]
    r_lock   = 50 exp(-10 alpha^2) exp(-dalpha^2) in [0, 50]
    r        = r_swing + r_lock
               - 0.05 theta^2          # always-on centring
               - 0.01 dtheta^2         # always-on arm-velocity
               - 0.01 dalpha^2         # pendulum-rate damping
               - 0.001 a^2             # actuator effort

Pairing (recommended):

    env = QubeFurutaEnv(..., tau_dist_max=0.005)   # ~10% of motor max torque
    env = AdditiveCenteringReward(env)
    env = DomainRandomisationWrapper(env, randomisation=0.20)
"""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np


class AdditiveCenteringReward(gym.Wrapper):
    """Replace the wrapped env's reward with the additive form documented above."""

    def __init__(
        self,
        env: gym.Env,
        lock_weight: float = 50.0,
        theta_weight: float = 0.05,
        dtheta_weight: float = 0.01,
        dalpha_weight: float = 0.01,
        action_weight: float = 0.001,
    ):
        super().__init__(env)
        self.lock_weight = float(lock_weight)
        self.theta_weight = float(theta_weight)
        self.dtheta_weight = float(dtheta_weight)
        self.dalpha_weight = float(dalpha_weight)
        self.action_weight = float(action_weight)

    def step(self, action):
        obs, _r_unused, term, trunc, info = self.env.step(action)

        theta = info["theta"]
        alpha = info["alpha"]
        dtheta = info["dtheta"]
        dalpha = info["dalpha"]
        a = float(np.asarray(action, dtype=np.float32).reshape(-1)[0])

        upright_indicator = math.exp(-10.0 * alpha * alpha)
        r_swing = 0.5 * (1.0 + math.cos(alpha))
        r_lock = self.lock_weight * upright_indicator * math.exp(-dalpha * dalpha)
        r = (
            r_swing
            + r_lock
            - self.theta_weight * theta * theta
            - self.dtheta_weight * dtheta * dtheta
            - self.dalpha_weight * dalpha * dalpha
            - self.action_weight * a * a
        )
        return obs, float(r), term, trunc, info
