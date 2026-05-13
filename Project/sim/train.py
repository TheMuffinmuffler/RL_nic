"""
Train a Soft Actor-Critic (SAC) agent on QubeFurutaEnv.

This is the main RL entry point for the AS3 assignment. Running this script
reproduces the SAC training that the report's "RL on simulator" chapter
discusses. The trained model is saved to ./models/ and can be loaded by the
hardware deployment script later.

Usage:
    python3 train.py                      # default 300k steps, no DR
    python3 train.py --steps 500000       # longer run
    python3 train.py --dr 0.2             # 20 percent domain randomisation
    python3 train.py --tag sac_dr20       # custom save name

Notes on the choices below:

* Algorithm. SAC (off-policy, twin critics, automatic entropy tuning). The
  previous student project found PPO failed to stabilise the inverted
  pendulum on QUBE-Servo 2 while SAC converged in ~270k steps; this matches
  the broader RL literature on continuous low-dim control.

* Reward. We keep the env's existing simple reward
      r = -alpha^2 - 0.1 dalpha^2 - 0.001 a^2
  so the report's reward design can be discussed as a single explicit choice.
  The shaped form (Group 1's design with arm-centring and energy bonus) is
  smoother but the simple version already converges and reaches upright,
  which is enough to validate the training pipeline.

* Episode setup. dt=0.01 (100 Hz) matches the rate the prev project found
  trains and deploys reliably. theta_limit is removed during training so the
  arm can freely swing through the pumping phase.

* Domain randomisation. Off by default; pass --dr 0.20 to enable. Always
  evaluate on the nominal env at the end so we know what the policy learned.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from qube_env import QubeFurutaEnv
from domain_randomization import DomainRandomisationWrapper
from action_smoothing import ActionLowPassWrapper
from additive_reward import AdditiveCenteringReward


def make_env(dr: float = 0.0, theta_limit: float | None = None,
             seed: int | None = None,
             action_lpf_hz: float | None = None,
             tau_dist_max: float = 0.0,
             tau_dist_prob: float = 1.0,
             reward: str = "env") -> object:
    """Build a (possibly randomised, possibly action-LPF'd) training env.

    Reset distribution is uniform across the full pendulum circle. Sampling
    initial states from anywhere -- including near upright -- accelerates
    SAC training: the replay buffer contains balance experience from the
    very first episode, so the policy can learn to stabilise without first
    having to discover a swing-up via random exploration. At deployment
    the pendulum still starts at hanging; the policy just sees more of the
    state space during training.

    Domain randomisation perturbs each plant parameter by +/- (dr * 100)%
    on every reset. dr = 0.20 is the value Group 1 found best on real
    QUBE-Servo 2 hardware.

    The action LPF mirrors the 400 Hz filter applied at deployment in
    control_rl.py, so the policy is trained against the same effective
    actuator bandwidth it will see on hardware. Pass action_lpf_hz=None to
    disable.

    tau_dist_max enables persistent arm-torque disturbances at training
    time (sampled per-episode) to teach the policy active drift correction.
    The reward argument switches between the env's built-in shaped reward
    and the additive-centring form designed to pair with disturbance
    training.
    """
    env = QubeFurutaEnv(
        theta_limit=theta_limit,
        max_steps=1000,
        dt=0.01,
        reset_alpha_noise=math.pi,    # uniform pendulum angle
        reset_dalpha_noise=2.0,       # +/- 2 rad/s initial pendulum velocity
        reset_theta_noise=0.5,        # +/- 0.5 rad initial arm angle
        tau_dist_max=tau_dist_max,
        tau_dist_prob=tau_dist_prob,
    )
    if reward == "additive":
        env = AdditiveCenteringReward(env)
    elif reward != "env":
        raise ValueError(f"unknown reward variant: {reward!r}")
    if dr > 0.0:
        env = DomainRandomisationWrapper(env, randomisation=dr, seed=seed)
    if action_lpf_hz is not None and action_lpf_hz > 0:
        env = ActionLowPassWrapper(env, cutoff_hz=action_lpf_hz)
    return Monitor(env)


def evaluate(model: SAC, n_episodes: int = 8, max_seconds: float = 10.0) -> dict:
    """Run the policy in the nominal env and report balance statistics."""
    import math
    env = QubeFurutaEnv(theta_limit=None, max_steps=int(max_seconds / 0.01))
    results = {"reach_count": 0, "balance_frac": [], "first_upright_s": []}
    for seed in range(n_episodes):
        obs, _ = env.reset(seed=seed)
        balance_steps = 0
        first_upright = None
        for k in range(env.max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, _r, term, trunc, info = env.step(action)
            alpha = info["alpha"]
            dalpha = info["dalpha"]
            if abs(alpha) < math.radians(10) and abs(dalpha) < 2.0:
                balance_steps += 1
                if first_upright is None:
                    first_upright = k * env.dt
            if term or trunc:
                break
        results["balance_frac"].append(balance_steps / env.max_steps)
        if first_upright is not None:
            results["reach_count"] += 1
            results["first_upright_s"].append(first_upright)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--dr", type=float, default=0.0,
                    help="domain randomisation fraction (0 disables)")
    ap.add_argument("--tau-dist", type=float, default=0.0,
                    help="persistent arm-torque disturbance magnitude (N m). "
                         "Sampled per-episode. ~0.005 = ~10%% of motor max "
                         "torque, the recommended starting point.")
    ap.add_argument("--tau-dist-prob", type=float, default=1.0,
                    help="fraction of episodes that get a disturbance (the "
                         "rest are clean). 0.5 = 50/50 mix.")
    ap.add_argument("--reward", type=str, default="env",
                    choices=["env", "additive"],
                    help="reward variant: 'env' uses QubeFurutaEnv._reward "
                         "(coupled lock+centre), 'additive' uses the "
                         "AdditiveCenteringReward wrapper that pairs with "
                         "torque disturbances.")
    ap.add_argument("--tag", type=str, default="sac",
                    help="suffix for the saved model file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="auto",
                    help='"auto", "cpu", "mps", or "cuda"')
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    out_dir = here / "models"
    out_dir.mkdir(exist_ok=True)
    log_dir = here / "logs"
    log_dir.mkdir(exist_ok=True)

    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            # MPS is faster than CPU for the actor/critic MLPs but small enough
            # that the difference is modest. SB3 supports it from 2.x onwards.
            device = "mps"
        else:
            device = "cpu"

    print(f"=== SAC training ===")
    print(f"  steps:          {args.steps}")
    print(f"  dr:             {args.dr}")
    print(f"  tau_dist_max:   {args.tau_dist}")
    print(f"  tau_dist_prob:  {args.tau_dist_prob}")
    print(f"  reward:         {args.reward}")
    print(f"  tag:            {args.tag}")
    print(f"  seed:           {args.seed}")
    print(f"  device:         {device}")
    print(f"  output:         {out_dir}/sac_{args.tag}.zip")
    print()

    env = make_env(
        dr=args.dr,
        theta_limit=None,
        seed=args.seed,
        tau_dist_max=args.tau_dist,
        tau_dist_prob=args.tau_dist_prob,
        reward=args.reward,
    )

    # SAC hyperparameters. SB3 defaults are good for low-dim continuous control;
    # we tweak a few to match the literature on Furuta-style tasks.
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=300_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        learning_starts=2_000,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        policy_kwargs=dict(net_arch=[256, 256]),
        seed=args.seed,
        device=device,
        verbose=1,
        tensorboard_log=str(log_dir),
    )

    checkpoint_cb = CheckpointCallback(
        save_freq=50_000,
        save_path=str(out_dir),
        name_prefix=f"sac_{args.tag}",
    )

    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=checkpoint_cb,
                tb_log_name=f"sac_{args.tag}")
    train_seconds = time.time() - t0

    save_path = out_dir / f"sac_{args.tag}.zip"
    model.save(str(save_path))
    print()
    print(f"Training done in {train_seconds/60:.1f} min.")
    print(f"Model saved to {save_path}")

    print()
    print("=== Evaluation on nominal env (8 seeds, 10 s each) ===")
    eval_stats = evaluate(model, n_episodes=8, max_seconds=10.0)
    bf = np.array(eval_stats["balance_frac"])
    print(f"  reach upright:        {eval_stats['reach_count']}/8 episodes")
    if eval_stats["first_upright_s"]:
        fu = np.array(eval_stats["first_upright_s"])
        print(f"  first upright:        {fu.mean():.2f} +/- {fu.std():.2f} s")
    print(f"  balance fraction:     {bf.mean()*100:.1f}% (over the full episode)")
    print(f"  per-seed balance:     {[f'{x*100:.0f}%' for x in bf]}")


if __name__ == "__main__":
    main()
