"""Kernel frame and Spherical Voronoi (SV8) colour, as evaluated by the official viewer (sv8.wgsl)."""
import torch


def quat_to_rot(q):
    """(N, 4) quaternion (w, x, y, z), not necessarily normalised -> (N, 3, 3), axes as columns."""
    q = torch.nn.functional.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    c0 = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1)
    c1 = torch.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], -1)
    c2 = torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
    return torch.stack([c0, c1, c2], -1)


def sv_color(sites, colors, log_tau, view):
    """sites (N, S, 3), colors (N, S, 3), log_tau (N, S), view (N, 3) unit vectors camera -> primitive.
    Soft Voronoi partition of the sphere: weights = softmax(-exp(log_tau) * |site - view|)."""
    dist = (torch.nn.functional.normalize(sites, dim=-1, eps=1e-12) - view[:, None]).norm(dim=-1)
    w = torch.softmax(-torch.exp(log_tau) * dist, dim=-1)
    return ((w[..., None] * colors).sum(1) + 0.5).clamp_min(0)
