#!/usr/bin/env python3
"""
Generate Python Gymnasium reference trajectories for exact Java parity testing.

For each environment we drive a *fixed action sequence* through both the
Python env and the Java env and compare observations / rewards /
terminated / truncated element by element.

Usage:
    python3 tools/gen_gymnasium_reference.py <out.json>
"""
import json
import sys
import numpy as np
import gymnasium as gym


# Fixed deterministic action sequences (cycled).
ACTION_SEQS = {
    "discrete": [0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0],
    "continuous": [0.1, -0.25, 0.5, -0.75, 0.9, -0.1, 0.3, -0.5,
                   0.0, 0.65, -0.35, 0.15, -0.85, 0.45, -0.2, 0.7, 0.0, -0.55, 0.25, -0.4],
    "multi_discrete": [0, 1, 2, 0, 1, 2, 0, 1, 2, 0],
    "multi_binary": [0, 1, 0, 1, 1, 0, 1, 0, 0, 1],
}


def rollout(env_id, seed=42, steps=60, action_kind="discrete"):
    env = gym.make(env_id)
    env.reset(seed=seed)
    obs0, _ = env.reset(seed=seed)
    seq = ACTION_SEQS[action_kind]
    recs = []
    for i in range(steps):
        if action_kind == "continuous":
            act = seq[i % len(seq)]
            space = env.action_space
            if hasattr(space, "low"):
                lo, hi = np.asarray(space.low), np.asarray(space.high)
                act = np.clip(np.asarray(act, dtype=np.float32), lo, hi)
                if act.ndim == 0:
                    act = act.reshape(space.shape)
        elif action_kind == "multi_discrete":
            n = len(env.action_space.nvec)
            act = [seq[(i * n + j) % len(seq)] % int(env.action_space.nvec[j])
                   for j in range(n)]
        elif action_kind == "multi_binary":
            n = env.action_space.n
            act = [seq[(i * n + j) % len(seq)] for j in range(n)]
        else:
            act = seq[i % len(seq)] % env.action_space.n

        obs, rew, term, trunc, info = env.step(act)
        recs.append({
            "obs": np.asarray(obs, dtype=np.float64).ravel().tolist(),
            "reward": float(rew),
            "terminated": bool(term),
            "truncated": bool(trunc),
        })
        if term or trunc:
            env.reset(seed=seed + i + 1)
    env.close()
    return {
        "id": env_id,
        "obs0": np.asarray(obs0, dtype=np.float64).ravel().tolist(),
        "obs_space": str(env.observation_space),
        "act_space": str(env.action_space),
        "steps": recs,
    }


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "gymnasium_reference.json"
    targets = [
        ("CartPole-v1", "discrete"),
        ("CartPole-v0", "discrete"),
        ("MountainCar-v0", "discrete"),
        ("MountainCar-v1", "discrete"),
        ("MountainCarContinuous-v0", "continuous"),
        ("Pendulum-v1", "continuous"),
        ("Acrobot-v1", "discrete"),
        ("Blackjack-v1", "discrete"),
        ("CliffWalking-v1", "discrete"),
        ("CliffWalkingSlippery-v1", "discrete"),
        ("FrozenLake-v1", "discrete"),
        ("FrozenLake8x8-v1", "discrete"),
        ("Taxi-v4", "discrete"),
    ]
    result = {}
    for eid, kind in targets:
        try:
            result[eid] = rollout(eid, action_kind=kind)
            print(f"  ok  {eid}", file=sys.stderr)
        except Exception as e:  # noqa
            print(f"  FAIL {eid}: {e}", file=sys.stderr)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {out} ({len(result)} envs)", file=sys.stderr)


if __name__ == "__main__":
    main()
