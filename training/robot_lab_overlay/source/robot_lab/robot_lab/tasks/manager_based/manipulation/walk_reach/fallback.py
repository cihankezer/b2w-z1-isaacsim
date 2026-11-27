"""D47 exhaustion fallback: uniform eligible valid routes, with a certified home detour.

Only consulted after the ordinary 20 draws fail. Interpolated paths require clearance certification
in the runtime/builder callback; step transitions send only the goal (the existing D16/D43 rule).
T4 (TASK_T4.md §6.1): with a payload filter, the eligible sets are also split by payload bin (goals with
m_max >= the bin's upper edge), every leg must pass the payload goal/segment check at the env's mass, and an
empty eligible set for any configured condition is a hard error at load time.
"""

import torch

from . import protocol as P
from .kinematics import interpolate


class EligibleFallback:
    def __init__(self, pool, fk, generator, mode_weights, moving_min_height_m, clearance=None, payload_filter=None):
        from .goals import moving_reason
        self.pool, self.fk, self.generator = pool, fk, generator
        self.clearance = clearance
        self.wheels = torch.tensor(P.WHEEL_CONTACT_T_XY, device=pool.g.device)
        self.minimum = moving_min_height_m
        self.samples = torch.linspace(0, 1, P.SEGMENT_SAMPLES, device=pool.g.device)
        moving_ok = moving_reason(fk, pool.g, self.wheels, min_height_m=self.minimum)
        self.eligible = {}
        for mode, weight in enumerate(mode_weights, 1):
            if weight <= 0:
                continue
            for moving in (False, True):
                valid = (pool.mode == mode) & ~pool.dead_end
                if moving:
                    valid &= moving_ok
                ids = valid.nonzero(as_tuple=True)[0]
                if not len(ids):
                    raise ValueError(f"Empty fallback eligible set: mode M{mode}, moving={moving}")
                self.eligible[mode, moving] = ids
                if payload_filter is not None:
                    from .payload import MASS_BINS_KG
                    for k in payload_filter.bins:
                        upper = MASS_BINS_KG[k + 1]
                        kept = ids[payload_filter.goal_m_max[ids.to(payload_filter.goal_m_max.device)].to(ids.device)
                                   >= upper]
                        if not len(kept):
                            raise ValueError(f"Empty fallback eligible set: mode M{mode}, moving={moving}, "
                                             f"payload bin <= {upper} kg")
                        self.eligible[mode, moving, k] = kept
        self.payload_filter = payload_filter

    def legal(self, start, node, moving, step, source_mode, mass=None):
        from .goals import moving_reason
        goal = self.pool.g[node]
        points = goal[None] if step else interpolate(start[None], goal[None], self.samples)
        if moving and not bool(moving_reason(self.fk, points, self.wheels,
                                             min_height_m=self.minimum).all()):
            return False
        if mass is not None and not bool(self.payload_filter.ok(
                None, torch.tensor([node], device=self.payload_filter.goal_m_max.device), start[None], goal[None],
                mass=mass)[0]):
            return False
        if step:
            return True  # endpoints are certified pool goals; no intermediate reference is sent
        if self.clearance is None:
            raise RuntimeError("Interpolated fallback requires a clearance certificate callback")
        return self.clearance(start, goal, step, source_mode, int(self.pool.mode[node]))

    def route(self, start, mode, moving, force_step, source_mode, mass=None):
        """Return [(node, step)] or [(home, step), (node, False)]; fail instead of keeping an invalid goal.

        A random permutation followed by the first passing goal is uniform over passing eligible goals.
        Home is only an intermediate reference, never a replacement for the drawn goal mode.
        """
        if mass is None:
            eligible = self.eligible[mode, moving]
        else:
            from .payload import mass_bin
            eligible = self.eligible[mode, moving, int(mass_bin(mass)[0])]
        order = eligible[torch.randperm(len(eligible), device=eligible.device,
                                       generator=self.generator)].tolist()
        for node in order:
            if self.legal(start, node, moving, force_step, source_mode, mass):
                return [(node, force_step)]
        home = self.pool.home
        if self.legal(start, home, moving, force_step, source_mode, mass):
            for node in order:
                if self.legal(self.pool.g[home], node, moving, False, 0, mass):
                    return [(home, force_step), (node, False)]
        raise RuntimeError(f"No certified fallback route, including through home: M{mode}, moving={moving}")
