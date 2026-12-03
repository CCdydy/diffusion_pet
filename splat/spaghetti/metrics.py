"""PSNR, SSIM (11x11 Gaussian window, as in 3DGS) and LPIPS-VGG."""
import torch
import torch.nn.functional as F

_window = {}


def _win(channels, device, size=11, sigma=1.5):
    key = (channels, str(device))
    if key not in _window:
        x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
        g = torch.exp(-x * x / (2 * sigma * sigma))
        g = g / g.sum()
        _window[key] = (g[:, None] * g[None]).expand(channels, 1, size, size).contiguous()
    return _window[key]


def ssim(a, b):
    """a, b: (H, W, 3) in [0, 1]. Returns the mean SSIM."""
    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    w = _win(3, a.device)
    mu_a, mu_b = F.conv2d(a, w, padding=5, groups=3), F.conv2d(b, w, padding=5, groups=3)
    s_aa = F.conv2d(a * a, w, padding=5, groups=3) - mu_a * mu_a
    s_bb = F.conv2d(b * b, w, padding=5, groups=3) - mu_b * mu_b
    s_ab = F.conv2d(a * b, w, padding=5, groups=3) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a * mu_a + mu_b * mu_b + c1) * (s_aa + s_bb + c2))).mean()


def psnr(a, b):
    return -10.0 * torch.log10(((a - b) ** 2).mean())


_lpips = None


def lpips_vgg(a, b):
    global _lpips
    if _lpips is None:
        import lpips
        _lpips = lpips.LPIPS(net="vgg", verbose=False).to(a.device).eval()
    with torch.no_grad():
        return _lpips(a.permute(2, 0, 1)[None] * 2 - 1, b.permute(2, 0, 1)[None] * 2 - 1).mean()
