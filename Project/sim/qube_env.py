"""
Gymnasium environment for the Quanser QUBE-Servo 2 rotary inverted (Furuta) pendulum.

Coordinate convention:
    theta : rotary arm angle (rad), positive counter-clockwise viewed from above
    alpha : pendulum angle from upright (rad). alpha = 0 is upright,
            alpha = +/- pi is hanging down

State vector (internal, 4-dim):
    x = (theta, alpha, dtheta, dalpha)

Observation (6-dim, fed to the policy):
    o = (cos theta, sin theta, cos alpha, sin alpha, dtheta, dalpha)

    The trigonometric encoding removes the +/- pi wrap-around discontinuity
    that a plain (theta, alpha) representation would have.

Action (1-dim, scaled to motor voltage):
    a in [-1, 1]   -->   v_m = a * V_max  volts
"""

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class QubeFurutaEnv(gym.Env):

    metadata = {"render_modes": []}

    # Default plant parameters. These come from the system-identification table
    # used by the previous student project (Le et al. 2020, fitted against the
    # real QUBE-Servo 2). They are starting values for training and should be
    # refined by our own system-ID experiments before serious sim-to-real work.
    DEFAULTS = dict(
        m_p=0.053,        # pendulum mass (kg)
        L_p=0.128,        # pendulum length (m)
        r=0.086,          # rotary arm length (m)
        J_r=1.172e-4,     # arm inertia about pivot (kg m^2)
        J_p=2.35e-5,      # pendulum inertia about COM (kg m^2)
        D_r=4.0e-4,       # arm viscous damping (N m s/rad)
        D_p=3.0e-6,       # pendulum viscous damping (N m s/rad)
        R_m=8.94,         # motor armature resistance (Ohm)
        k_t=0.0431,       # motor torque constant (N m / A)
        k_m=0.0431,       # motor back-EMF constant (V s / rad)
        g=9.81,
        k_cable=0.0,      # encoder-cable elastic restoring torque on theta (N m / rad)
    )

    def __init__(
        self,
        params: dict[str, float] | None = None,
        V_max: float = 10.0,
        dt: float = 0.01,
        max_steps: int = 1000,
        theta_limit: float | None = math.pi / 2,
        reset_alpha_noise: float = 0.05,
        reset_theta_noise: float = 0.05,
        reset_dalpha_noise: float = 0.05,
        tau_dist_max: float = 0.0,
        tau_dist_prob: float = 1.0,
    ):
        """
        Args:
            params:            override any of the plant parameters in DEFAULTS.
                               Useful for domain randomisation.
            V_max:             voltage saturation, |v_m| <= V_max.
            dt:                simulator timestep (s). Match the deployment loop period.
            max_steps:         episode length in env steps. With dt=0.01 s and 1000
                               steps the episode is 10 s long.
            theta_limit:       soft mechanical limit on the rotary arm. If |theta|
                               exceeds this the episode terminates. Set to None to
                               disable.
            reset_alpha_noise: rad. Pendulum is initialised hanging down with
                               +/- this much noise.
            reset_theta_noise: rad. Arm is initialised near zero with +/- this
                               much noise.
            tau_dist_max:      Magnitude of a persistent external torque on the
                               arm (N m). Sampled uniformly from
                               [-tau_dist_max, +tau_dist_max] at every reset and
                               held constant for the whole episode. Models the
                               quasi-stationary drift seen on real hardware
                               (motor cogging, bearing asymmetry, encoder cable
                               bias) so the policy is forced to learn an
                               active drift-correction response. Default 0.0
                               keeps backward-compatible behaviour for the
                               existing dr20/dr20_armctr/v10/v11 checkpoints.
            tau_dist_prob:     Probability that a given episode is run *with*
                               the disturbance enabled. The remaining episodes
                               have _tau_dist forced to zero, so the policy
                               sees a mix of disturbed and clean dynamics.
                               Default 1.0 reproduces the original behaviour
                               (every episode disturbed when tau_dist_max > 0).
                               Use 0.5 for a 50/50 mix.
        """
        super().__init__()

        merged = dict(self.DEFAULTS)
        if params is not None:
            unknown = set(params) - set(self.DEFAULTS)
            if unknown:
                raise ValueError(f"unknown plant parameters: {sorted(unknown)}")
            merged.update(params)
        self.params = merged

        self.V_max = float(V_max)
        self.dt = float(dt)
        self.max_steps = int(max_steps)
        self.theta_limit = theta_limit
        self.reset_alpha_noise = float(reset_alpha_noise)
        self.reset_theta_noise = float(reset_theta_noise)
        self.reset_dalpha_noise = float(reset_dalpha_noise)
        self.tau_dist_max = float(tau_dist_max)
        self.tau_dist_prob = float(tau_dist_prob)
        self._tau_dist: float = 0.0

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )
        # cos/sin in [-1, 1]; angular rates bounded loosely (no hard physical bound
        # but training rarely sees > ~20 rad/s).
        high = np.array([1.0, 1.0, 1.0, 1.0, 30.0, 30.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)

        self._state: np.ndarray | None = None
        self._step_count: int = 0

    # ------------------------------------------------------------------ #
    # Dynamics
    # ------------------------------------------------------------------ #

    def _f(self, state: np.ndarray, v_m: float) -> np.ndarray:
        """Continuous-time state derivative dx/dt for state x and motor voltage v_m."""
        p = self.params
        theta, alpha, dtheta, dalpha = state
        sa, ca = math.sin(alpha), math.cos(alpha)

        m_p, L_p, r = p["m_p"], p["L_p"], p["r"]
        J_r, J_p = p["J_r"], p["J_p"]
        D_r, D_p = p["D_r"], p["D_p"]

        # Mass matrix M(alpha)
        M11 = m_p * r * r + 0.25 * m_p * L_p * L_p * sa * sa + J_r
        M12 = -0.5 * m_p * L_p * r * ca
        M22 = J_p + 0.25 * m_p * L_p * L_p

        # Motor torque (DC armature model)
        tau = p["k_t"] * (v_m - p["k_m"] * dtheta) / p["R_m"]

        # RHS (everything except the acceleration terms). The persistent
        # disturbance _tau_dist is added directly to the arm-torque side; it
        # captures the constant external bias seen on real hardware (motor
        # cogging, bearing asymmetry, encoder cable, etc.) that the
        # multiplicative parameter randomisation does not produce.
        rhs1 = (
            tau
            - D_r * dtheta
            - 0.5 * m_p * L_p * L_p * sa * ca * dtheta * dalpha
            - 0.5 * m_p * L_p * r * sa * dalpha * dalpha
            - p["k_cable"] * theta
            + self._tau_dist
        )
        rhs2 = (
            -D_p * dalpha
            + 0.25 * m_p * L_p * L_p * sa * ca * dtheta * dtheta
            + 0.5 * m_p * L_p * p["g"] * sa
        )

        # Solve M * [ddtheta; ddalpha] = [rhs1; rhs2]   (2x2 inversion)
        det = M11 * M22 - M12 * M12
        ddtheta = (M22 * rhs1 - M12 * rhs2) / det
        ddalpha = (-M12 * rhs1 + M11 * rhs2) / det

        return np.array([dtheta, dalpha, ddtheta, ddalpha], dtype=np.float64)

    def _rk4_step(self, state: np.ndarray, v_m: float) -> np.ndarray:
        h = self.dt
        k1 = self._f(state, v_m)
        k2 = self._f(state + 0.5 * h * k1, v_m)
        k3 = self._f(state + 0.5 * h * k2, v_m)
        k4 = self._f(state + h * k3, v_m)
        return state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    @staticmethod
    def _wrap(angle: float) -> float:
        """Wrap angle to (-pi, pi]."""
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    # ------------------------------------------------------------------ #
    # Gym API
    # ------------------------------------------------------------------ #

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        rng = self.np_random

        theta0 = rng.uniform(-self.reset_theta_noise, self.reset_theta_noise)
        # Hang down on either side with equal probability so the policy
        # cannot bake in a preferred swing-up direction.
        sign = 1.0 if rng.uniform() < 0.5 else -1.0
        alpha0 = sign * (math.pi - rng.uniform(0.0, self.reset_alpha_noise))
        # Wrap so alpha lives in (-pi, pi]
        alpha0 = self._wrap(alpha0)

        dalpha0 = rng.uniform(-self.reset_dalpha_noise, self.reset_dalpha_noise)
        self._state = np.array([theta0, alpha0, 0.0, dalpha0], dtype=np.float64)
        self._step_count = 0

        # Sample a persistent arm-torque disturbance for this episode. Default
        # tau_dist_max == 0 leaves _tau_dist == 0 and the dynamics are
        # bit-identical to before this feature was added. With tau_dist_prob
        # < 1, only that fraction of episodes have a non-zero disturbance --
        # the rest are clean, so the policy sees both regimes.
        if self.tau_dist_max > 0.0 and rng.uniform() < self.tau_dist_prob:
            self._tau_dist = float(
                rng.uniform(-self.tau_dist_max, self.tau_dist_max)
            )
        else:
            self._tau_dist = 0.0

        return self._get_obs(), self._info()

    def step(self, action):
        assert self._state is not None, "Call reset() before step()."
        a = float(np.clip(np.asarray(action, dtype=np.float32).reshape(-1)[0], -1.0, 1.0))
        v_m = a * self.V_max

        new_state = self._rk4_step(self._state, v_m)
        new_state[1] = self._wrap(new_state[1])
        self._state = new_state
        self._step_count += 1

        terminated = (
            self.theta_limit is not None
            and abs(new_state[0]) > self.theta_limit
        )
        truncated = self._step_count >= self.max_steps

        reward = self._reward(new_state, a)
        return self._get_obs(), reward, bool(terminated), bool(truncated), self._info(v_m=v_m)

    # ------------------------------------------------------------------ #
    # Observation, reward, info
    # ------------------------------------------------------------------ #

    def _get_obs(self) -> np.ndarray:
        theta, alpha, dtheta, dalpha = self._state
        return np.array(
            [
                math.cos(theta),
                math.sin(theta),
                math.cos(alpha),
                math.sin(alpha),
                dtheta,
                dalpha,
            ],
            dtype=np.float32,
        )

    def _reward(self, state: np.ndarray, action: float) -> float:
        """
        Shaped reward in five parts; the lock-in term is heavy so balancing
        dominates, the centring bonus pulls the arm to theta=0, and the
        in-bounds factor + soft penalty discourage balancing far off centre:

            r_swing   = 0.5 (1 + cos alpha)         max 1 per step
                        Smooth gradient from hanging (0) to upright (1).

            r_lock    = 80 exp(-10 alpha^2) exp(-alpha_dot^2) * in_bounds
                                                    max 80 per step
                        The dominant reward, BUT only fires when the arm is
                        within +/- pi/2 of centre. The in_bounds factor
                        exp(-(theta / (pi/2))^4) is ~1 inside +/-90 deg and
                        smoothly drops to ~0 outside. This stops the policy
                        from holding balance at extreme arm angles.

            r_centre  = 20 exp(-theta^2) exp(-10 alpha^2)
                                                    max 20 per step
                        Stronger Gaussian centring bonus, gated by upright.
                        Width is 1 rad (~57 deg) so the pull toward theta=0
                        is meaningful across the in-bounds region.

            penalties = -0.01 dalpha^2 - 0.001 a^2 + out_penalty
                        out_penalty = -2 * (1 - exp(-out_excess^2))
                        is a bounded soft penalty that fires only when
                        |theta| > pi/2. Saturates at -2 per step, so total
                        over an episode is at most -2000 -- comparable to
                        the cost of one bad swing-up but far below r_lock's
                        max of 80 000.

        Per-episode (1000 steps) reward scale:
            * hanging the whole time:          ~0
            * partial swinging:                 ~500
            * upright at +/- 90 deg arm:       ~5 000  (in_bounds kills lock)
            * upright at any theta < pi/2:   ~75 000
            * upright AND centred:           ~95 000

        Plant initial state (see reset()) is sampled across the full circle
        when reset_alpha_noise == pi, so the policy sees upright transitions
        early in the replay buffer rather than having to swing up from
        hanging through random exploration.
        """
        theta, alpha, _dtheta, dalpha = state
        upright_indicator = math.exp(-10.0 * alpha * alpha)
        r_swing = 0.5 * (1.0 + math.cos(alpha))

        # Arm-in-bounds factor: ~1 inside |theta| < pi/2, smoothly drops to
        # ~0 outside. Used to gate r_lock so the policy gets no balance
        # reward beyond +/- 90 deg of arm rotation.
        in_bounds = math.exp(-((theta / (0.5 * math.pi)) ** 4))

        r_lock = 80.0 * upright_indicator * math.exp(-dalpha * dalpha) * in_bounds
        # Stronger and wider Gaussian centring bonus. Width 1.0 rad means
        # the gradient toward theta = 0 is meaningful out to about 1.5 rad,
        # complementing the in_bounds cutoff.
        r_centre = 20.0 * upright_indicator * math.exp(-1.0 * theta * theta)

        # Bounded penalty for being outside +/- pi/2. Saturates at -2 per
        # step, so it cannot dominate the value function (worst case over an
        # entire 1000-step episode is -2000, vs. r_lock's max of 80 000).
        out_excess = max(0.0, abs(theta) - 0.5 * math.pi)
        out_penalty = -2.0 * (1.0 - math.exp(-(out_excess ** 2)))

        penalties = -0.01 * dalpha * dalpha - 0.001 * action * action + out_penalty
        return float(r_swing + r_lock + r_centre + penalties)

    def _info(self, v_m: float | None = None) -> dict[str, float]:
        theta, alpha, dtheta, dalpha = self._state
        info = {
            "theta": float(theta),
            "alpha": float(alpha),
            "dtheta": float(dtheta),
            "dalpha": float(dalpha),
            "tau_dist": float(self._tau_dist),
        }
        if v_m is not None:
            info["v_m"] = float(v_m)
        return info

    # Convenience accessor for tests / baseline controller
    @property
    def state(self) -> np.ndarray:
        assert self._state is not None
        return self._state.copy()


# ---------------------------------------------------------------------- #
# Smoke test
# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    env = QubeFurutaEnv()
    obs, info = env.reset(seed=0)
    print(f"obs space: {env.observation_space}")
    print(f"act space: {env.action_space}")
    print(f"initial obs: {obs}")
    print(f"initial state: theta={info['theta']:+.3f}, alpha={info['alpha']:+.3f}")

    # Apply zero voltage for 2 s and verify the pendulum stays near hanging.
    total_reward = 0.0
    for _ in range(200):
        obs, r, term, trunc, info = env.step(np.array([0.0], dtype=np.float32))
        total_reward += r
        if term or trunc:
            break
    print(
        f"after 2 s of zero voltage: theta={info['theta']:+.3f}, "
        f"alpha={info['alpha']:+.3f}, reward sum={total_reward:.2f}"
    )
