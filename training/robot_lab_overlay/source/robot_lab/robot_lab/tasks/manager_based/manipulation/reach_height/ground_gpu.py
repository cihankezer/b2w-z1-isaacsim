"""Batched equivalent of the established collider/plane ground test, in float64.

Preserves the collider AABB gate, physical polytope/capsule support, unresolved classification,
and numerical tolerance. Near a classification/boundary threshold the caller uses the CPU oracle.
"""

import numpy as np
import torch

from ..standing_ee.clearance import NUMERICAL_TOLERANCE_M
from ..standing_ee.kinematics import corners


class GroundSurfaceBatch:
    def __init__(self, model, body_names, device):
        bounds, points, shape_body, point_shape, radii, unresolved = [], [], [], [], [], []
        self.names = []
        for name in model.bounds:
            if name.endswith("_foot") or name not in body_names:
                continue
            for bound, shape in zip(model.collider_bounds[name], model.shapes[name]):
                index = len(bounds)
                bounds.append(corners(np.asarray(bound)))
                shape_body.append(body_names.index(name))
                self.names.append(name)
                unresolved.append(not shape.get("resolved", True))
                if unresolved[-1]:
                    vertices, radius = corners(np.asarray(bound)), 0.0
                elif shape["kind"] == "capsule":
                    vertices, radius = shape["ends"], shape["radius"]
                elif shape["kind"] == "polytope":
                    vertices, radius = shape["vertices"], 0.0
                else:
                    raise NotImplementedError(f"Ground GPU shape: {shape['kind']}")
                points.extend(vertices)
                radii.extend([radius] * len(vertices))
                point_shape.extend([index] * len(vertices))
        self.bounds = torch.tensor(np.asarray(bounds), dtype=torch.float64, device=device)
        self.body = torch.tensor(shape_body, dtype=torch.long, device=device)
        self.unresolved = torch.tensor(unresolved, dtype=torch.bool, device=device)
        max_points = max(point_shape.count(i) for i in range(len(bounds)))
        padded = np.zeros((len(bounds), max_points, 3))
        padding = np.ones((len(bounds), max_points), dtype=bool)
        shape_radii = []
        for i in range(len(bounds)):
            vertices = np.asarray(points)[np.asarray(point_shape) == i]
            padded[i, :len(vertices)] = vertices
            padding[i, :len(vertices)] = False
            shape_radii.append(radii[point_shape.index(i)])
        self.padded = torch.tensor(padded, dtype=torch.float64, device=device)
        self.padding = torch.tensor(padding, dtype=torch.bool, device=device)
        self.shape_radii = torch.tensor(shape_radii, dtype=torch.float64, device=device)

    def evaluate(self, positions, quaternions, origins_z, margin, gate):
        labels = torch.zeros(len(positions), len(self.names), dtype=torch.int8, device=positions.device)
        near = torch.zeros(len(positions), dtype=torch.bool, device=positions.device)
        env_ids = gate.nonzero(as_tuple=True)[0]
        if not len(env_ids):
            return labels, near
        # scipy Rotation (CPU oracle) normalizes its input quaternion, so do the same in double.
        q = quaternions[env_ids][:, self.body].double()
        q = q / q.norm(dim=-1, keepdim=True)
        w, x, y, z = q.unbind(-1)
        rz = torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=-1)
        height = positions[env_ids][:, self.body, 2].double() - origins_z[env_ids, None].double()
        bound_min = (self.bounds[None] * rz[:, :, None]).sum(dim=-1).amin(dim=-1) + height
        rows, shapes = (bound_min < margin).nonzero(as_tuple=True)
        # Only surface candidates reach the vertex/endpoint calculation.
        point_z = (self.padded[shapes] * rz[rows, shapes, None]).sum(dim=-1)
        point_z.masked_fill_(self.padding[shapes], float("inf"))
        distance = point_z.amin(dim=-1) + height[rows, shapes] - self.shape_radii[shapes]
        codes = torch.zeros_like(distance, dtype=torch.int8)
        codes[distance < margin - NUMERICAL_TOLERANCE_M] = 2
        codes[distance < -NUMERICAL_TOLERANCE_M] = 1
        codes[self.unresolved[shapes]] = 3
        labels[env_ids[rows], shapes] = codes
        # Keep exact CPU decisions at floating-point-sensitive thresholds (including label changes).
        near[env_ids] = ((bound_min - margin).abs() < 1e-9).any(dim=1)
        near_distance = ((distance - (margin - NUMERICAL_TOLERANCE_M)).abs() < 1e-9
                         ) | ((distance + NUMERICAL_TOLERANCE_M).abs() < 1e-9)
        near[env_ids[rows[near_distance]]] = True
        return labels, near
