"""T4 payload configuration (TASK_T4.md v0.9.1 §4.1, §4.4, §9). Values here are the protocol's v1 values.

Fixed conditions without code changes, e.g. with the ordinary train/eval entry points (Hydra override):
  env.payload.fixed=[2.0]            every env carries 2.0 kg
  env.payload.fixed=[0.0,1.0,2.0]    env i carries fixed[i % 3] (an evaluation can lay out its cells this way)
"""

from isaaclab.utils import configclass

from ..reach_height import protocol as T2P


@configclass
class PayloadCfg:
    enabled: bool = False                      # the reset event is registered only when True (D-T4-5)
    body_name: str = T2P.TCP_PARENT            # link06, resolved by name (D-T4-3)
    tcp_offset_m: tuple = tuple(T2P.TCP_OFFSET_M)   # (0.171, 0, 0) in link06; payload point p = offset + c
    zero_probability: float = 0.2              # P(m = 0)
    mass_range_kg: tuple = (0.0, 2.0)          # otherwise U[0, 2.0]
    com_box: tuple = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))   # c range in the TCP frame (x = tool axis); off in v1 (Q2)
    sphere_radius_m: float = 0.04              # payload inertia I_p = 0.4 m r^2 1; no collider
    seed: int = 4101                           # payload's own generator (D-T4-5)
    fixed: tuple = ()                          # () = random; else env i gets fixed[i % len(fixed)] kg
    switch_enabled: bool = False               # evaluation-only runtime switch hook (p_switch = 0 in training)
    curriculum_m_max: bool = False             # exists, must stay off (no payload curriculum without approval)
    feasibility_arm_strength: float = 1.0      # pinned artifact (payload.py FEASIBILITY); nominal eval 1.0, T4 training presets 0.8
    feasibility_path: str = ""                 # empty: T4_PAYLOAD_FEASIBILITY or the pinned path (payload_runtime)
    feasibility_sha256: str = ""               # empty: the pins in walk_reach/payload.py (diagnostics may override)
    feasibility_arrays_sha256: str = ""
    filter_goals: bool = True                  # T4 presets: §6 sampler filter (goal and segment m_max >= m)
    live_read: bool = False                    # WP1 DR presets: read mass/CoM/inertia live before each write (WP1 §3)
