"""
Hardware deployment of a SAC policy trained in sim/.

This is the RL counterpart to control.py. It loads a Stable-Baselines3 SAC
model (trained by sim/train.py), converts the hardware encoder readings to
the sim's 6-D observation, and forwards the policy action to the motor.

To use it on the QUBE, edit main.py: change

    from control import *

to

    from control_rl import *

Everything else in main.py is unchanged.

Sim-to-real techniques applied here (the four named in main.pdf Section 1.4):

    1. Observation alignment. The hardware encoders read in *degrees* with
       different sign conventions than the sim. We negate alpha and convert
       to radians to match sim convention (alpha = 0 upright, +/- pi hanging).
       Velocities come from finite-differences, not direct sensors, and are
       low-pass filtered to suppress encoder-quantisation spikes.

    2. Timing alignment. The sim trains at dt = 0.01 s (100 Hz). The Python
       serial loop on the host runs much faster, so we rate-limit the policy
       inference to ~100 Hz here. Outside the rate-limit window we hold the
       last action.

    3. Action smoothing. The Group-1 NTNU project found that a 400 Hz
       first-order low-pass on the policy output extends actuator life and
       reduces audible noise without hurting balance. We apply the same
       filter at the voltage stage.

    4. Voltage saturation. We cap |v_m| at V_MAX, which can be set lower than
       the train-time V_max for safety. The policy was trained against
       V_max = 10 V; deploying at V_MAX = 6 V is safe but limits swing-up
       authority.

System ID and domain randomisation are handled at training time in train.py
and the DomainRandomisationWrapper.
"""

from __future__ import annotations

import math
import os
from time import time as _time

import numpy as np
from stable_baselines3 import SAC

from PID import *  # noqa: F401, F403  -- kept for main.py's GUI/PID hooks


# --------------------------------------------------------------------------- #
# Required by main.py.                                                        #
# --------------------------------------------------------------------------- #

COM_PORT = "/dev/tty.usbmodem157515901"
USING_MAC = True
MOTOR_TARGET_ANGLE = 0
PENDULUM_TARGET_ANGLE = 180
MOTOR_TARGET_RPM = 0


# --------------------------------------------------------------------------- #
# RL deployment configuration.                                                #
# --------------------------------------------------------------------------- #

# Path to the trained SAC model, relative to this file.
# Models trained by sim/train.py:
#   sac_sac_v1.zip          -- nominal sim, no DR. 86% sim balance.
#                              Hardware: drifts off-centre always same way.
#   sac_sac_dr20.zip        -- 20% DR. 92% sim balance.
#                              Hardware: drifts off-centre always same way.
#   sac_sac_dr20_armctr.zip -- 20% DR + soft arm-centring penalty.
#                              Hardware: drifts random both ways, still hits limits.
#   sac_sac_v10.zip         -- r_lock=50, r_centre=30. 93.3% sim balance.
#                              Hardware: weak/no swing-up; centring shoves
#                              destabilised balance.
#   sac_sac_v11.zip         -- r_lock=80, r_centre=5. 93.2% sim balance,
#                              first upright 0.64 +/- 0.14 s. Lock-in is
#                              16x stronger than centring -- balance
#                              dominates, centring is a tiebreaker.
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "..", "..", "sim", "models", "sac_dr20_centre20_bounds.zip",
)

# Voltage saturation. Train-time value was 10 V; lower this for hardware safety.
# At 3 V the swing-up takes longer but the magnetic-coupling bond on the
# pendulum cannot be torn off by the policy's startup transient.
V_MAX = 3.0

# Number of control loops to spend with the motor de-energised at startup.
# Lets the velocity LPF reject the encoder-zeroing transient before the policy
# starts driving the motor.
WARMUP_STEPS = 50

# Clip the velocities fed to the policy. Out-of-distribution observations make
# the network output unpredictable; the training observation_space caps these
# at +/- 30 rad/s.
DTHETA_CLIP = 30.0
DALPHA_CLIP = 30.0

# Train-time V_max used to scale the policy output. The action coming out of
# the policy is in [-1, 1]; multiplying by this value gives volts. Must match
# QubeFurutaEnv(V_max=...) used in training.
V_MAX_TRAINING = 10.0

# Loop rate. Match this to the dt the policy was trained at (sim/train.py uses
# 0.01 s == 100 Hz).
TARGET_HZ = 100.0
TARGET_PERIOD = 1.0 / TARGET_HZ

# Velocity low-pass filter (the loop runs faster than encoder ticks; raw
# finite-differences spike to thousands of deg/s). Same as control.py.
VEL_LPF_ALPHA = 0.85

# Action low-pass filter. fc = 400 Hz first-order, per Group-1 NTNU result.
ACTION_LPF_FC = 400.0

# Print debug each ~30 calls (~3 Hz).
DEBUG = True


# --------------------------------------------------------------------------- #
# Internal state.                                                             #
# --------------------------------------------------------------------------- #

_model = None                  # lazy-loaded SAC

_prev_theta = 0.0
_prev_alpha = 0.0
_filt_dtheta = 0.0
_filt_dalpha = 0.0
_initialised = False

_last_inference_t = 0.0
_held_action = 0.0             # last policy action (in [-1, 1])

_filt_voltage = 0.0            # action low-pass filter state (in volts)

_warmup_remaining = 0
_print_throttle = 0


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _load_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"SAC model not found at {MODEL_PATH}. Train it first via "
                f"`python3 sim/train.py --tag sac_v1`."
            )
        print(f"[control_rl] loading SAC policy from {MODEL_PATH}")
        _model = SAC.load(MODEL_PATH, device="cpu")
        print(f"[control_rl] policy loaded. obs dim = "
              f"{_model.observation_space.shape}, "
              f"action dim = {_model.action_space.shape}")
    return _model


def control_system(dt, motor_angle_deg, pendulum_angle_deg, rpm):
    """Return motor voltage from the trained SAC policy."""
    global _prev_theta, _prev_alpha, _filt_dtheta, _filt_dalpha
    global _initialised, _last_inference_t, _held_action, _filt_voltage
    global _warmup_remaining, _print_throttle

    model = _load_model()

    # Hardware -> sim convention. Hardware encoder reads 0 deg at hanging and
    # -180 deg at upright (verified in log0.csv); sim convention is alpha = 0
    # upright, alpha = +/- pi hanging.
    theta = math.radians(motor_angle_deg)
    alpha = _wrap(math.radians(180.0 - pendulum_angle_deg))

    if not _initialised or dt <= 0.0:
        _prev_theta, _prev_alpha = theta, alpha
        _initialised = True
        _last_inference_t = _time()
        _warmup_remaining = WARMUP_STEPS
        return 0.0

    # Hold motor zeroed while the velocity LPF settles. Without this the
    # encoder-zeroing transient (dtheta ~10^6 deg/s on the first sample)
    # propagates into the obs and the policy reacts violently.
    if _warmup_remaining > 0:
        _warmup_remaining -= 1
        # Still update the filter state so it converges before we engage.
        dtheta_raw = (theta - _prev_theta) / dt
        da = alpha - _prev_alpha
        if da > math.pi:
            da -= 2.0 * math.pi
        elif da < -math.pi:
            da += 2.0 * math.pi
        dalpha_raw = da / dt
        _prev_theta, _prev_alpha = theta, alpha
        _filt_dtheta = VEL_LPF_ALPHA * _filt_dtheta + (1.0 - VEL_LPF_ALPHA) * dtheta_raw
        _filt_dalpha = VEL_LPF_ALPHA * _filt_dalpha + (1.0 - VEL_LPF_ALPHA) * dalpha_raw
        return 0.0

    # Velocities by finite-difference, with a wrap fix on alpha and a low-pass
    # filter to suppress encoder-quantisation spikes.
    dtheta_raw = (theta - _prev_theta) / dt
    da = alpha - _prev_alpha
    if da > math.pi:
        da -= 2.0 * math.pi
    elif da < -math.pi:
        da += 2.0 * math.pi
    dalpha_raw = da / dt
    _prev_theta, _prev_alpha = theta, alpha

    _filt_dtheta = VEL_LPF_ALPHA * _filt_dtheta + (1.0 - VEL_LPF_ALPHA) * dtheta_raw
    _filt_dalpha = VEL_LPF_ALPHA * _filt_dalpha + (1.0 - VEL_LPF_ALPHA) * dalpha_raw
    dtheta = _filt_dtheta
    dalpha = _filt_dalpha

    # Clip to training distribution. Out-of-distribution velocities make the
    # policy output unpredictable.
    dtheta_obs = max(-DTHETA_CLIP, min(DTHETA_CLIP, dtheta))
    dalpha_obs = max(-DALPHA_CLIP, min(DALPHA_CLIP, dalpha))

    # Rate-limit policy inference to ~100 Hz to match training dt.
    now = _time()
    if (now - _last_inference_t) >= TARGET_PERIOD:
        obs = np.array(
            [
                math.cos(theta),
                math.sin(theta),
                math.cos(alpha),
                math.sin(alpha),
                dtheta_obs,
                dalpha_obs,
            ],
            dtype=np.float32,
        )
        action, _ = model.predict(obs, deterministic=True)
        _held_action = float(np.clip(action, -1.0, 1.0))
        _last_inference_t = now

    # Scale to voltage and apply a 400 Hz first-order low-pass filter.
    v_target = _held_action * V_MAX_TRAINING
    _filt_voltage += ACTION_LPF_FC * dt * (v_target - _filt_voltage)
    v = max(-V_MAX, min(V_MAX, _filt_voltage))

    if DEBUG:
        _print_throttle += 1
        if _print_throttle >= 30:
            _print_throttle = 0
            print(f"[RL] theta={math.degrees(theta):+7.1f}deg  "
                  f"alpha={math.degrees(alpha):+7.1f}deg  "
                  f"dtheta={math.degrees(dtheta):+6.0f}deg/s  "
                  f"dalpha={math.degrees(dalpha):+6.0f}deg/s  "
                  f"a={_held_action:+.2f}  v={v:+.2f}V")

    return v


def setPidParams(_pid):
    return 0
