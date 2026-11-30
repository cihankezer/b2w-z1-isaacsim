"""WP1 DR configuration (WP1_DR_TEACHER_STUDENT.md v0.4 §3). Ranges and scaling are protocol constants in dr.py."""

from isaaclab.utils import configclass


@configclass
class DRCfg:
    # Own generators (§3 RNG rule): startup DR = seed, motor strength = seed + 1, latency = seed + 2.
    seed: int = 5101
