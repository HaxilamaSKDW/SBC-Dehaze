import torch
import torch.nn.functional as F


def gaussian(window_size: int, sigma: float, dtype=torch.float32, device=None):
    coords = torch.arange(window_size, dtype=dtype, device=device)
    coords -= window_size // 2
    gauss = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return gauss / gauss.sum()


def create_window(window_size: int, channel: int, sigma: float = 1.5, dtype=torch.float32, device=None):
    w1 = gaussian(window_size, sigma, dtype=dtype, device=device).unsqueeze(1)
    w2 = w1.mm(w1.t()).unsqueeze(0).unsqueeze(0)
    return w2.expand(channel, 1, window_size, window_size).contiguous()


def _cache_key(window_size: int, channel: int, device, dtype):
    dev_key = f"{device.type}:{device.index}" if hasattr(device, "type") else str(device)
    return (window_size, channel, dev_key, str(dtype))


_WINDOW_CACHE = {}


def _get_window(window_size: int, channel: int, device, dtype):
    key = _cache_key(window_size, channel, device, dtype)
    if key not in _WINDOW_CACHE:
        sigma = 1.5 if window_size == 11 else max(0.8, 0.15 * window_size + 0.35)
        _WINDOW_CACHE[key] = create_window(window_size, channel, sigma=sigma, dtype=dtype, device=device)
    return _WINDOW_CACHE[key]


def _adaptive_window_size(img: torch.Tensor, requested: int) -> int:
    h, w = img.shape[-2:]
    ws = min(int(requested), int(h), int(w))
    if ws % 2 == 0:
        ws = max(1, ws - 1)
    return max(1, ws)


def _ssim(img1: torch.Tensor, img2: torch.Tensor, window: torch.Tensor, window_size: int, channel: int,
          size_average: bool = True, data_range: float = 1.0):
    if window_size > 1:
        pad = window_size // 2
        img1_pad = F.pad(img1, (pad, pad, pad, pad), mode='reflect')
        img2_pad = F.pad(img2, (pad, pad, pad, pad), mode='reflect')
    else:
        img1_pad, img2_pad = img1, img2

    mu1 = F.conv2d(img1_pad, window, groups=channel)
    mu2 = F.conv2d(img2_pad, window, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = torch.clamp(F.conv2d(img1_pad * img1_pad, window, groups=channel) - mu1_sq, min=0.0)
    sigma2_sq = torch.clamp(F.conv2d(img2_pad * img2_pad, window, groups=channel) - mu2_sq, min=0.0)
    sigma12 = F.conv2d(img1_pad * img2_pad, window, groups=channel) - mu1_mu2

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-12
    )
    ssim_map = torch.clamp(ssim_map, min=0.0, max=1.0)

    per_image = ssim_map.mean(dim=(1, 2, 3))
    return per_image.mean() if size_average else per_image


def calculate_ssim(img1, img2, window_size=11, size_average=True, data_range=1.0):
    if img1.shape != img2.shape:
        raise ValueError(f"SSIM input shape mismatch: {img1.shape} vs {img2.shape}")
    if img1.dim() != 4:
        raise ValueError("SSIM inputs must have shape (B, C, H, W)")

    img1 = img1.float().contiguous()
    img2 = img2.float().contiguous()

    ws = _adaptive_window_size(img1, window_size)
    channel = img1.size(1)
    device = img1.device
    dtype = img1.dtype
    window = _get_window(ws, channel, device, dtype).to(device=device, dtype=dtype)
    return _ssim(img1, img2, window, ws, channel, size_average, data_range)


def calculate_psnr(img1: torch.Tensor, img2: torch.Tensor, data_range: float = 1.0, size_average: bool = True):
    if img1.shape != img2.shape:
        raise ValueError(f"PSNR input shape mismatch: {img1.shape} vs {img2.shape}")
    if img1.dim() != 4:
        raise ValueError("PSNR inputs must have shape (B, C, H, W)")

    img1 = img1.float()
    img2 = img2.float()

    mse = torch.mean((img1 - img2) ** 2, dim=(1, 2, 3))
    psnr = torch.empty_like(mse)
    inf_mask = mse <= 1e-12
    psnr[inf_mask] = float('inf')
    psnr[~inf_mask] = 10.0 * torch.log10((data_range ** 2) / mse[~inf_mask])
    return psnr.mean() if size_average else psnr
