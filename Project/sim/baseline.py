"""
Classical baseline controller for the QUBE-Servo 2 simulator: Astrom-style
energy-pumping swing-up that hands off to LQR balance near the upright
equilibrium.

This is the "validate the simulator" baseline required by the assignment. If
this works in our QubeFurutaEnv, the simulator dynamics are correct enough to
train an RL agent on.

Method:

* Lyapunov design. Define the pendulum-energy error E_tilde = E - E_d where
      E   = 0.5 J_pe alpha_dot^2 + m_p g l (cos alpha + 1)
              (pendulum energy referenced to the hanging equilibrium)
      E_d = 2 m_p g l
              (pendulum energy at rest upright)
  with l = L_p / 2 and J_pe = J_p + m_p l^2 the pendulum inertia about the
  pivot. Take the Lyapunov candidate V = 0.5 E_tilde^2 >= 0. Under pivot
  horizontal acceleration u_pivot = r * theta_ddot, the env's coupling term
  M12 = -0.5 m_p L_p r cos(alpha) gives, after the gravity terms cancel,
      E_dot = m_p l u_pivot alpha_dot cos(alpha),
      V_dot = m_p l E_tilde u_pivot alpha_dot cos(alpha).
  V_dot <= 0 whenever u_pivot has the opposite sign of E_tilde alpha_dot
  cos(alpha), so any controller that pushes the pivot in that direction (and
  does nothing or coasts when E_tilde >= 0) drives the pendulum energy to E_d.

* Implementation. The smooth law u_pivot = -k_e E_tilde alpha_dot cos(alpha)
  fights the arm's own inertia in our parameter regime: phase mismatch between
  the commanded pivot acceleration and the actual arm motion bleeds energy
  out at upright crossings, so the pendulum never reaches the unstable
  equilibrium with low velocity. We instead use a bang-bang voltage at +/-
  V_pump in the direction of alpha_dot cos(alpha), gated by E_tilde < 0 (only
  pump when under-energised, coast when over). Phase regulation comes from a
  proportional arm-centring term -k_arm * theta added to the voltage; this
  keeps the rotary arm near its origin without trying to invert the pendulum
  motion.

* Balance. Once |alpha| < alpha_balance and |alpha_dot| < dalpha_balance we
  switch to v_m = -K x with K from a continuous-time LQR on the linearisation
  about upright (lqr_balance_gain).

Convention (matches QubeFurutaEnv): alpha = 0 upright, alpha = +/- pi hanging,
state x = [theta, alpha, dtheta, dalpha].
"""

import math

import numpy as np
from scipy.linalg import solve_continuous_are

from qube_env import QubeFurutaEnv


def lqr_balance_gain(env: QubeFurutaEnv,
                     Q: np.ndarray | None = None,
                     R: np.ndarray | None = None) -> np.ndarray:
    """LQR feedback gain K for stabilising the upright equilibrium.

    Linearises the Furuta dynamics about (theta, alpha, dtheta, dalpha) = 0
    and solves the continuous-time algebraic Riccati equation. State order
    matches the env: [theta, alpha, dtheta, dalpha].

    Args:
        env: a QubeFurutaEnv instance whose plant parameters are used.
        Q:   4x4 state-cost matrix. Defaults to diag(0.5, 50, 0.05, 1) which
             puts most of the cost on alpha.
        R:   1x1 input-cost matrix. Defaults to [[0.05]].

    Returns:
        K: 1-D array of length 4 such that v_m = -K @ state stabilises upright.
    """
    p = env.params
    m, L, rr = p["m_p"], p["L_p"], p["r"]
    Jr, Jp = p["J_r"], p["J_p"]
    Dr, Dp = p["D_r"], p["D_p"]
    Rm, kt = p["R_m"], p["k_t"]
    g, l = p["g"], L / 2.0

    # Mass matrix at alpha=0
    M11 = m * rr * rr + Jr
    M12 = -0.5 * m * L * rr
    M22 = Jp + 0.25 * m * L * L
    det = M11 * M22 - M12 * M12

    # Linearised dynamics  d/dt[state] = A state + B v_m
    A = np.zeros((4, 4))
    B = np.zeros((4, 1))
    A[0, 2] = 1.0
    A[1, 3] = 1.0
    A[2, 1] = -M12 * m * g * l / det
    A[2, 2] = -M22 * Dr / det
    A[2, 3] =  M12 * Dp / det
    A[3, 1] =  M11 * m * g * l / det
    A[3, 2] =  M12 * Dr / det
    A[3, 3] = -M11 * Dp / det
    B[2, 0] =  M22 * kt / (Rm * det)
    B[3, 0] = -M12 * kt / (Rm * det)

    if Q is None:
        Q = np.diag([0.5, 50.0, 0.05, 1.0])
    if R is None:
        R = np.array([[0.05]])

    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T @ P).flatten()
    return K


class LQRController:
    """Saturated LQR state-feedback controller for the rotary pendulum."""

    def __init__(self, env: QubeFurutaEnv, K: np.ndarray | None = None):
        self.env = env
        self.K = lqr_balance_gain(env) if K is None else np.asarray(K).flatten()
        if self.K.shape != (4,):
            raise ValueError("K must be a 4-vector")

    def __call__(self, state: np.ndarray) -> tuple[float, str]:
        v_m = float(-self.K @ np.asarray(state))
        v_m = max(-self.env.V_max, min(self.env.V_max, v_m))
        # Mode label is purely cosmetic for the trace; "balance" once we are
        # in the linear regime, otherwise "swingup".
        mode = "balance" if abs(state[1]) < math.radians(20.0) else "swingup"
        return v_m, mode


class EnergySwingUpLQRController:
    """Energy-gated bang-bang swing-up + LQR balance.

    Swing-up applies v_m = sign(alpha_dot * cos(alpha)) * V_pump while the
    pendulum is under-energised (E < E_d - eps_E) and zero otherwise, with a
    proportional arm-centring term -k_arm * theta superimposed to keep the
    rotary arm near its origin. Balance switches to v_m = -K x once
    |alpha| < alpha_balance and |alpha_dot| < dalpha_balance.

    Args:
        env:            QubeFurutaEnv whose plant parameters define E_d and K.
        K:              Optional 4-vector LQR gain. Defaults to lqr_balance_gain(env).
        V_pump:         Bang-bang voltage magnitude during pumping (V).
        k_arm:          Proportional arm-centring gain (V / rad).
        eps_E:          Dead-band on the energy error around 0 (J). Inside this
                        band the swing-up coasts so it does not chatter once
                        the pendulum has the right energy.
        alpha_balance:  Hand-off angle (rad). Wider than the linearisation
                        region because the LQR catches transient overshoot.
        dalpha_balance: Hand-off angular velocity (rad/s). The pendulum must be
                        slow enough that the linear feedback can capture it.
    """

    def __init__(
        self,
        env: QubeFurutaEnv,
        K: np.ndarray | None = None,
        V_pump: float = 10.0,
        k_arm: float = 1.0,
        eps_E: float = 0.005,
        alpha_balance: float = math.radians(40.0),
        dalpha_balance: float = 12.0,
    ):
        self.env = env
        self.K = lqr_balance_gain(env) if K is None else np.asarray(K).flatten()
        if self.K.shape != (4,):
            raise ValueError("K must be a 4-vector")
        self.V_pump = float(V_pump)
        self.k_arm = float(k_arm)
        self.eps_E = float(eps_E)
        self.alpha_balance = float(alpha_balance)
        self.dalpha_balance = float(dalpha_balance)

        p = env.params
        self.l = p["L_p"] / 2.0
        self.J_pe = p["J_p"] + p["m_p"] * self.l * self.l
        self.E_d = 2.0 * p["m_p"] * p["g"] * self.l

    def _swingup_voltage(self, state: np.ndarray) -> float:
        p = self.env.params
        theta, alpha, _dtheta, dalpha = state

        E = (
            0.5 * self.J_pe * dalpha * dalpha
            + p["m_p"] * p["g"] * self.l * (math.cos(alpha) + 1.0)
        )
        E_tilde = E - self.E_d
        sign_term = dalpha * math.cos(alpha)

        if E_tilde < -self.eps_E:
            # Pump in the direction that adds energy according to E_dot =
            # m_p l u_pivot alpha_dot cos(alpha): set v_m to push the pivot
            # in the same sense as alpha_dot * cos(alpha).
            v_pump = math.copysign(self.V_pump, sign_term)
        else:
            # E >= E_d (within the dead-band); coast and let the pendulum
            # carry its energy through the upper half-plane.
            v_pump = 0.0
        return v_pump - self.k_arm * theta

    def _balance_voltage(self, state: np.ndarray) -> float:
        return float(-self.K @ np.asarray(state))

    def __call__(self, state: np.ndarray) -> tuple[float, str]:
        # Hand off to LQR only when pendulum is both close to upright AND slow
        # enough that the linear feedback can capture it.
        if abs(state[1]) < self.alpha_balance and abs(state[3]) < self.dalpha_balance:
            v_m = self._balance_voltage(state)
            mode = "balance"
        else:
            v_m = self._swingup_voltage(state)
            mode = "swingup"
        v_m = max(-self.env.V_max, min(self.env.V_max, v_m))
        return v_m, mode


def run_episode(env: QubeFurutaEnv, controller, max_seconds: float = 8.0):
    """Run one closed-loop episode. Return a dict of per-step trajectories."""
    env.reset(seed=0)
    log = {
        "t": [], "theta": [], "alpha": [], "dtheta": [], "dalpha": [],
        "v_m": [], "mode": [],
    }
    n_steps = int(max_seconds / env.dt)
    for k in range(n_steps):
        v_m, mode = controller(env.state)
        action = np.array([v_m / env.V_max], dtype=np.float32)
        _obs, _r, term, _trunc, _info = env.step(action)
        s = env.state
        log["t"].append(k * env.dt)
        log["theta"].append(float(s[0]))
        log["alpha"].append(float(s[1]))
        log["dtheta"].append(float(s[2]))
        log["dalpha"].append(float(s[3]))
        log["v_m"].append(v_m)
        log["mode"].append(mode)
        if term:
            break
    return log


def summary(log):
    if not log["t"]:
        return "no steps logged"

    n = len(log["t"])
    final_alpha_deg = math.degrees(log["alpha"][-1])
    final_dalpha_deg = math.degrees(log["dalpha"][-1])

    # First time the state entered the upright band (|alpha| < 5 deg, |dalpha| < 1 rad/s)
    upright_t = None
    for k in range(n):
        if abs(log["alpha"][k]) < math.radians(5.0) and abs(log["dalpha"][k]) < 1.0:
            upright_t = log["t"][k]
            break

    last_sec = log["mode"][-100:] if n >= 100 else log["mode"]
    held = sum(1 for m in last_sec if m == "balance") / max(1, len(last_sec))
    final_balance = held > 0.95

    lines = []
    lines.append(f"steps run:        {n}  ({log['t'][-1]:.2f} s)")
    if upright_t is None:
        lines.append("first upright:    NEVER reached")
    else:
        lines.append(f"first upright:    t = {upright_t:.2f} s")
    lines.append(f"final alpha:      {final_alpha_deg:+.2f} deg")
    lines.append(f"final dalpha:     {final_dalpha_deg:+.1f} deg/s")
    lines.append(f"in balance band:  last 1s = {held*100:.0f}%")

    if upright_t is not None and final_balance:
        verdict = "PASS - simulator validated"
    elif upright_t is not None:
        verdict = "PARTIAL - reached upright but lost balance"
    else:
        verdict = "FAIL - never reached upright"
    lines.append(f"verdict:          {verdict}")
    return "\n".join(lines)


if __name__ == "__main__":
    # Real QUBE has no mechanical stop on the rotary arm, so disable the soft
    # limit during validation. The arm typically swings well past +/-pi/2
    # during the swing-up.
    env = QubeFurutaEnv(theta_limit=None, max_steps=2500)
    controller = EnergySwingUpLQRController(env)
    print(f"LQR gain K = {controller.K}")
    print(
        f"E_d = {controller.E_d:.5f} J,  V_pump = {controller.V_pump} V,  "
        f"k_arm = {controller.k_arm} V/rad,  "
        f"hand-off |alpha| < {math.degrees(controller.alpha_balance):.0f} deg, "
        f"|alpha_dot| < {controller.dalpha_balance} rad/s"
    )
    log = run_episode(env, controller, max_seconds=25.0)
    print(summary(log))
