from PID import *
import math

# Arduino serial port. On Mac, find with: ls /dev/tty.usb*
# REPLACE THIS with your actual port (e.g. /dev/tty.usbmodem11101).
COM_PORT = "/dev/tty.usbmodem157515901"

# Using Mac? Set True so main.py skips the PyQt live-plot thread.
USING_MAC = True

# Targets are unused by the energy/LQR controller but read by the GUI/log.
MOTOR_TARGET_ANGLE = 0     # degrees (arm reference)
PENDULUM_TARGET_ANGLE = 180  # degrees (upright in hardware encoder convention)
MOTOR_TARGET_RPM = 0

pid = PID()

# ---------------------------------------------------------------------------
# Energy-gated bang-bang swing-up + LQR balance.
# Ported from sim/baseline.py. Sim convention: alpha = 0 upright, alpha = +/- pi
# hanging. The hardware encoder zeros where the pendulum sits at startup
# (hanging), so encoder pendulum_angle = 0 deg corresponds to alpha = -pi and
# pendulum_angle = 180 deg corresponds to alpha = 0 (upright).
# ---------------------------------------------------------------------------

# Plant parameters (must match sim/qube_env.py defaults; refit to your QUBE).
M_P = 0.053
L_P = 0.128
R_ARM = 0.086
J_R = 1.172e-4
J_P = 2.35e-5
G = 9.81
L_COM = L_P / 2.0
J_PE = J_P + M_P * L_COM * L_COM
E_D = 2.0 * M_P * G * L_COM

# Controller gains. Start CONSERVATIVE — set V_PUMP = 0 first to verify the
# encoders and the sign of motor voltage, then raise.
V_PUMP = 4.0                          # bang-bang voltage during pumping (V)
K_ARM = 1.0                           # arm-centring gain (V/rad)
EPS_E = 0.005                         # energy dead-band (J)
ALPHA_BALANCE = math.radians(40.0)    # LQR catch zone (rad)
DALPHA_BALANCE = 12.0                 # LQR catch zone on |alpha_dot| (rad/s)
V_MAX = 6.0                           # Voltage saturation. Raise to 8-10 if needed.

# Velocity low-pass filter: the loop runs faster than the encoder ticks, so
# raw finite-differences spike to thousands of deg/s on every encoder count.
# Smooth them before they reach the LQR/swingup law.
VEL_LPF_ALPHA = 0.85    # 0 = no filtering, ~0.95 = heavy smoothing

# LQR gain K from sim (lqr_balance_gain on default plant). State order:
# [theta, alpha, dtheta, dalpha].
K_LQR = [-3.16227766, 75.76463635, -2.21361249, 6.71354104]

# Finite-difference state for velocities.
_prev_theta = 0.0
_prev_alpha = 0.0
_filt_dtheta = 0.0
_filt_dalpha = 0.0
_initialised = False


def _wrap(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


DEBUG = True   # Set False once signs are verified.
_print_throttle = 0


def control_system(dt, motor_angle_deg, pendulum_angle_deg, rpm):
    global _prev_theta, _prev_alpha, _filt_dtheta, _filt_dalpha
    global _initialised, _print_throttle

    # Hardware -> sim convention. The hardware pendulum encoder reads 0 deg
    # when hanging and -180 deg when upright (verified from log0.csv) -- the
    # opposite sign to a "deg from hanging" convention. Negate it so a
    # rightward tilt gives positive alpha, matching the sim.
    theta = math.radians(motor_angle_deg)
    alpha = _wrap(math.radians(180.0 - pendulum_angle_deg))

    if not _initialised or dt <= 0.0:
        _prev_theta, _prev_alpha = theta, alpha
        _initialised = True
        return 0.0

    # Velocities by finite-difference; unwrap dalpha across the +/- pi seam.
    dtheta_raw = (theta - _prev_theta) / dt
    da = alpha - _prev_alpha
    if da > math.pi:
        da -= 2.0 * math.pi
    elif da < -math.pi:
        da += 2.0 * math.pi
    dalpha_raw = da / dt
    _prev_theta, _prev_alpha = theta, alpha

    # Low-pass filter to suppress encoder-quantisation spikes.
    _filt_dtheta = VEL_LPF_ALPHA * _filt_dtheta + (1.0 - VEL_LPF_ALPHA) * dtheta_raw
    _filt_dalpha = VEL_LPF_ALPHA * _filt_dalpha + (1.0 - VEL_LPF_ALPHA) * dalpha_raw
    dtheta = _filt_dtheta
    dalpha = _filt_dalpha

    if abs(alpha) < ALPHA_BALANCE and abs(dalpha) < DALPHA_BALANCE:
        v = -(K_LQR[0]*theta + K_LQR[1]*alpha
              + K_LQR[2]*dtheta + K_LQR[3]*dalpha)
        mode = "BAL"
    else:
        E = 0.5 * J_PE * dalpha * dalpha + M_P * G * L_COM * (math.cos(alpha) + 1.0)
        E_tilde = E - E_D
        sign_term = dalpha * math.cos(alpha)
        v_pump = math.copysign(V_PUMP, sign_term) if E_tilde < -EPS_E else 0.0
        v = v_pump - K_ARM * theta
        mode = "SWG"

    v = max(-V_MAX, min(V_MAX, v))

    if DEBUG:
        _print_throttle += 1
        if _print_throttle >= 30:   # ~3 Hz print
            _print_throttle = 0
            print(f"[{mode}] theta={math.degrees(theta):+7.1f}deg  "
                  f"alpha={math.degrees(alpha):+7.1f}deg  "
                  f"dtheta={math.degrees(dtheta):+6.0f}deg/s  "
                  f"dalpha={math.degrees(dalpha):+6.0f}deg/s  "
                  f"v={v:+.2f}V")

    return v


def setPidParams(_pid):
    return 0
