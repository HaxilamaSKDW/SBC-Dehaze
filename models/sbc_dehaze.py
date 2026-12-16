from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MSPLCK(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.pre = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim, 5, padding=2, groups=1, padding_mode='reflect', bias=False),
        )
        self.dw19 = nn.Conv2d(dim, dim, 7, padding=9, dilation=3, groups=dim, padding_mode='reflect', bias=False)
        self.dw13 = nn.Conv2d(dim, dim, 5, padding=6, dilation=3, groups=dim, padding_mode='reflect', bias=False)
        self.dw7 = nn.Conv2d(dim, dim, 3, padding=3, dilation=3, groups=dim, padding_mode='reflect', bias=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(dim * 3, dim * 4, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim * 4, dim, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pre(x)
        z = torch.cat([self.dw19(z), self.dw13(z), self.dw7(z)], dim=1)
        return self.fuse(z)


class EPA(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hid = max(4, dim // 8)
        self.spa_feat = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1, padding_mode='reflect', bias=False),
        )
        self.spa_gate = nn.Sequential(nn.Conv2d(dim, dim, 1), nn.Sigmoid())
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim, 1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1),
            nn.Sigmoid(),
        )
        self.pa = nn.Sequential(
            nn.Conv2d(dim, hid, 1),
            nn.GELU(),
            nn.Conv2d(hid, 1, 1),
            nn.Sigmoid(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(dim * 3, dim * 4, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim * 4, dim, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fs = self.spa_feat(x) * self.spa_gate(x)
        fc = x * self.ca(x)
        fp = x * self.pa(x)
        return self.fuse(torch.cat([fs, fc, fp], dim=1))


class MixStructureBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim)
        self.norm2 = nn.BatchNorm2d(dim)
        self.msplck = MSPLCK(dim)
        self.epa = EPA(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.msplck(self.norm1(x))
        x = x + self.epa(self.norm2(x))
        return x


class BasicLayer(nn.Module):
    def __init__(self, dim: int, depth: int):
        super().__init__()
        self.blocks = nn.ModuleList([MixStructureBlock(dim) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x


class PatchEmbed(nn.Module):
    def __init__(self, patch_size: int, in_chans: int, embed_dim: int, kernel_size: int = 3):
        super().__init__()
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=kernel_size,
            stride=patch_size,
            padding=(kernel_size - patch_size + 1) // 2,
            padding_mode='reflect',
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class PatchUnEmbed(nn.Module):
    def __init__(self, patch_size: int, out_chans: int, embed_dim: int, kernel_size: int = 1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(embed_dim, out_chans * patch_size ** 2, kernel_size=kernel_size, padding=kernel_size // 2, padding_mode='reflect'),
            nn.PixelShuffle(patch_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class SKFusion(nn.Module):
    def __init__(self, dim: int, height: int = 2, reduction: int = 8):
        super().__init__()
        self.height = height
        hidden = max(int(dim / reduction), 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, dim * height, 1, bias=False),
        )
        self.softmax = nn.Softmax(dim=1)

    def forward(self, feats: List[torch.Tensor]) -> torch.Tensor:
        b, c, h, w = feats[0].shape
        x = torch.cat(feats, dim=1).view(b, self.height, c, h, w)
        s = x.sum(dim=1)
        attn = self.mlp(self.avg_pool(s)).view(b, self.height, c, 1, 1)
        attn = self.softmax(attn)
        return (x * attn).sum(dim=1)


class StateEncoder(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, groups=max(1, out_channels // 8), padding_mode='reflect'),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StageEmbedding(nn.Module):
    def __init__(self, num_stages: int, emb_dim: int = 16, out_dim: int = 32):
        super().__init__()
        self.emb = nn.Embedding(num_stages, emb_dim)
        self.mlp = nn.Sequential(nn.Linear(emb_dim, out_dim), nn.GELU(), nn.Linear(out_dim, out_dim))

    def forward(self, stage_idx: int, b: int, h: int, w: int, device: torch.device) -> torch.Tensor:
        idx = torch.tensor([stage_idx], dtype=torch.long, device=device)
        z = self.mlp(self.emb(idx)).view(1, -1, 1, 1)
        return z.expand(b, -1, h, w)


class CloseStageHead(nn.Module):
    def __init__(self, in_channels: int, hidden: int = 64, init_bias: float = 0.0):
        super().__init__()
        mid = max(16, hidden // 2)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=max(1, hidden // 8), padding_mode='reflect'),
            nn.GELU(),
            nn.Conv2d(hidden, mid, 1),
            nn.GELU(),
            nn.Conv2d(mid, 3, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, init_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SBCDehaze(nn.Module):
    def __init__(
        self,
        in_chans: int = 3,
        embed_dims: Sequence[int] = (24, 48, 96, 48, 24),
        depths: Sequence[int] = (8, 8, 16, 8, 8),
        num_iters: int = 8,
        input_range: str = 'minus_one_one',
        gamma_limit_t: float = 0.14,
        gamma_limit_r: float = 0.18,
        curve_eps: float = 1e-6,
        state_eps: float = 1e-3,
        clamp_each_step: bool = False,
        t_bias_init: float = 0.01,
        r_bias_init: float = 0.03,
        curve_stage_t_init: Sequence[float] | None = (0.07, 0.06, 0.055, 0.05, 0.045, 0.04, 0.035, 0.03),
        curve_stage_r_init: Sequence[float] | None = (0.04, 0.038, 0.035, 0.032, 0.03, 0.028, 0.026, 0.024),
        t_only_positive: bool = False,
        r_signed: bool = True,
        final_clamp_only: bool = True,
        use_refine_head: bool = True,
        refine_scale: float = 0.10,
        use_detail_branch: bool = True,
        detail_scale: float = 0.20,
        detail_gate_init_bias: float = -1.25,
    ):
        super().__init__()
        self.in_chans = int(in_chans)
        self.patch_size = 4
        self.num_iters = int(num_iters)
        self.input_range = str(input_range).lower()
        self.gamma_limit_t = float(gamma_limit_t)
        self.gamma_limit_r = float(gamma_limit_r)
        self.curve_eps = float(curve_eps)
        self.state_eps = float(state_eps)
        self.clamp_each_step = bool(clamp_each_step)
        self.t_only_positive = bool(t_only_positive)
        self.r_signed = bool(r_signed)
        self.final_clamp_only = bool(final_clamp_only)
        self.use_refine_head = bool(use_refine_head)
        self.refine_scale = float(refine_scale)
        self.use_detail_branch = bool(use_detail_branch)
        self.detail_scale = float(detail_scale)
        self.detail_gate_init_bias = float(detail_gate_init_bias)

        d0, d1, d2, d3, d4 = [int(x) for x in embed_dims]
        dp0, dp1, dp2, dp3, dp4 = [int(x) for x in depths]

        self.patch_embed = PatchEmbed(1, self.in_chans, d0, 3)
        self.layer1 = BasicLayer(d0, dp0)
        self.down1 = PatchEmbed(2, d0, d1, 3)
        self.skip1 = nn.Conv2d(d0, d0, 1)
        self.layer2 = BasicLayer(d1, dp1)
        self.down2 = PatchEmbed(2, d1, d2, 3)
        self.skip2 = nn.Conv2d(d1, d1, 1)
        self.layer3 = BasicLayer(d2, dp2)
        self.up1 = PatchUnEmbed(2, d3, d2)
        self.fuse1 = SKFusion(d3)
        self.layer4 = BasicLayer(d3, dp3)
        self.up2 = PatchUnEmbed(2, d4, d3)
        self.fuse2 = SKFusion(d4)
        self.layer5 = BasicLayer(d4, dp4)

        self.shared_proj = nn.Sequential(
            nn.Conv2d(d4, d4, 3, padding=1, padding_mode='reflect'),
            nn.GELU(),
            nn.Conv2d(d4, d4, 1),
            nn.GELU(),
        )

        self.refine_head = None
        if self.use_refine_head:
            mid = max(16, d4)
            self.refine_head = nn.Sequential(
                nn.Conv2d(d4 + 6, d4, 3, padding=1, padding_mode='reflect'),
                nn.GELU(),
                nn.Conv2d(d4, d4, 3, padding=1, padding_mode='reflect'),
                nn.GELU(),
                nn.Conv2d(d4, mid, 3, padding=1, padding_mode='reflect'),
                nn.GELU(),
                nn.Conv2d(mid, 3, 3, padding=1, padding_mode='reflect'),
            )

        self.detail_head = None
        self.detail_gate_head = None
        fusion_ch = d4 + 6
        if self.use_detail_branch:
            hid = max(24, d4)
            self.detail_head = nn.Sequential(
                nn.Conv2d(fusion_ch, hid, 3, padding=1, padding_mode='reflect'),
                nn.GELU(),
                nn.Conv2d(hid, hid, 3, padding=1, padding_mode='reflect'),
                nn.GELU(),
                nn.Conv2d(hid, max(16, hid // 2), 3, padding=1, padding_mode='reflect'),
                nn.GELU(),
                nn.Conv2d(max(16, hid // 2), 3, 3, padding=1, padding_mode='reflect'),
            )
            gate_hid = max(16, d4 // 2)
            self.detail_gate_head = nn.Sequential(
                nn.Conv2d(fusion_ch, gate_hid, 3, padding=1, padding_mode='reflect'),
                nn.GELU(),
                nn.Conv2d(gate_hid, gate_hid, 3, padding=1, padding_mode='reflect'),
                nn.GELU(),
                nn.Conv2d(gate_hid, 1, 3, padding=1, padding_mode='reflect'),
            )
            nn.init.zeros_(self.detail_gate_head[-1].weight)
            nn.init.constant_(self.detail_gate_head[-1].bias, self.detail_gate_init_bias)

        state_ch = max(16, d4 // 2)
        stage_ch = max(16, d4 // 2)
        self.t_state = StateEncoder(9, state_ch)
        self.r_state = StateEncoder(12, state_ch)
        self.stage_t = StageEmbedding(self.num_iters, 16, stage_ch)
        self.stage_r = StageEmbedding(self.num_iters, 16, stage_ch)

        head_in = d4 + state_ch + stage_ch
        self.t_head = nn.ModuleList([CloseStageHead(head_in, d4, init_bias=0.0) for _ in range(self.num_iters)])
        self.r_head = nn.ModuleList([CloseStageHead(head_in, d4, init_bias=0.0) for _ in range(self.num_iters)])
        self._init_head_biases(t_bias_init, r_bias_init, curve_stage_t_init, curve_stage_r_init)

        kx = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sobel_kx', kx)
        self.register_buffer('sobel_ky', ky)

    def _init_head_biases(self, t_bias_init, r_bias_init, curve_stage_t_init, curve_stage_r_init):
        t_list = list(curve_stage_t_init) if curve_stage_t_init is not None else [float(t_bias_init)] * self.num_iters
        r_list = list(curve_stage_r_init) if curve_stage_r_init is not None else [float(r_bias_init)] * self.num_iters
        if len(t_list) < self.num_iters:
            t_list += [t_list[-1]] * (self.num_iters - len(t_list))
        if len(r_list) < self.num_iters:
            r_list += [r_list[-1]] * (self.num_iters - len(r_list))
        for k in range(self.num_iters):
            nn.init.zeros_(self.t_head[k].net[-1].weight)
            nn.init.zeros_(self.r_head[k].net[-1].weight)
            tv = max(1e-5, min(self.gamma_limit_t * 0.95, float(t_list[k]))) if self.gamma_limit_t > 0 else 0.0
            rv = max(-self.gamma_limit_r * 0.95, min(self.gamma_limit_r * 0.95, float(r_list[k]))) if self.gamma_limit_r > 0 else 0.0
            if self.gamma_limit_t > 0:
                ratio = max(1e-6, min(1.0 - 1e-6, tv / self.gamma_limit_t))
                tbias = torch.log(torch.tensor(ratio / (1.0 - ratio))).item()
            else:
                tbias = 0.0
            rbias = (rv / self.gamma_limit_r) if self.gamma_limit_r > 0 else 0.0
            nn.init.constant_(self.t_head[k].net[-1].bias, tbias)
            nn.init.constant_(self.r_head[k].net[-1].bias, rbias)

    def _to_01(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_range in ('minus_one_one', '-1_1', 'neg1_1'):
            return ((x + 1.0) * 0.5).clamp(0.0, 1.0)
        return x.clamp(0.0, 1.0)

    def _from_01(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_range in ('minus_one_one', '-1_1', 'neg1_1'):
            return x * 2.0 - 1.0
        return x

    def check_image_size(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        h, w = x.shape[-2:]
        pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - w % self.patch_size) % self.patch_size
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        return x, h, w

    def trunk_forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = self.layer1(x)
        skip1 = x
        x = self.down1(x)
        x = self.layer2(x)
        skip2 = x
        x = self.down2(x)
        x = self.layer3(x)
        x = self.up1(x)
        x = self.fuse1([x, self.skip2(skip2)]) + x
        x = self.layer4(x)
        x = self.up2(x)
        x = self.fuse2([x, self.skip1(skip1)]) + x
        x = self.layer5(x)
        return self.shared_proj(x)

    def _edge_mag(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        kx = self.sobel_kx.expand(c, 1, 3, 3)
        ky = self.sobel_ky.expand(c, 1, 3, 3)
        xp = F.pad(x, (1, 1, 1, 1), mode='reflect')
        gx = F.conv2d(xp, kx, groups=c)
        gy = F.conv2d(xp, ky, groups=c)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def close_curve(self, u: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        out = u * (1.0 + gamma) / (1.0 + gamma * (2.0 * u - 1.0) + self.curve_eps)
        if self.clamp_each_step:
            out = out.clamp(self.state_eps, 1.0 - self.state_eps)
        return out

    def _gamma_t(self, raw_t: torch.Tensor) -> torch.Tensor:
        if self.t_only_positive:
            return self.gamma_limit_t * torch.sigmoid(raw_t)
        return self.gamma_limit_t * torch.tanh(raw_t)

    def _gamma_r(self, raw_r: torch.Tensor) -> torch.Tensor:
        if self.r_signed:
            return self.gamma_limit_r * torch.tanh(raw_r)
        return self.gamma_limit_r * torch.sigmoid(raw_r)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor | List[torch.Tensor]]:
        x_pad, h, w = self.check_image_size(x)
        haze_01 = self._to_01(x_pad)
        feat = self.trunk_forward(haze_01)

        cur = haze_01
        haze_edge = self._edge_mag(haze_01)
        gamma_t_list: List[torch.Tensor] = []
        gamma_r_list: List[torch.Tensor] = []
        raw_t_list: List[torch.Tensor] = []
        raw_r_list: List[torch.Tensor] = []
        delta_t_list: List[torch.Tensor] = []
        delta_r_list: List[torch.Tensor] = []
        stage_preds_01: List[torch.Tensor] = []
        inverse_preds_01: List[torch.Tensor] = []

        inv_first = None
        b, _, hh, ww = cur.shape
        dev = cur.device

        for k in range(self.num_iters):
            cur = cur.clamp(self.state_eps, 1.0 - self.state_eps)
            u = (1.0 - cur).clamp(self.state_eps, 1.0 - self.state_eps)
            inv_cur = 1.0 - u
            haze_res = haze_01 - cur

            st = self.t_state(torch.cat([u, inv_cur, haze_res], dim=1))
            et = self.stage_t(k, b, hh, ww, dev)
            raw_t = self.t_head[k](torch.cat([feat, st, et], dim=1))
            gamma_t = self._gamma_t(raw_t)

            u_t = self.close_curve(u, gamma_t)
            t_img = 1.0 - u_t
            delta_t = t_img - cur
            if inv_first is None:
                inv_first = t_img

            t_edge = self._edge_mag(t_img)
            sr = self.r_state(torch.cat([t_img, t_edge, haze_edge, delta_t], dim=1))
            er = self.stage_r(k, b, hh, ww, dev)
            raw_r = self.r_head[k](torch.cat([feat, sr, er], dim=1))
            gamma_r = self._gamma_r(raw_r)

            u_r = self.close_curve(u_t, gamma_r)
            rec = 1.0 - u_r
            if self.clamp_each_step:
                rec = rec.clamp(self.state_eps, 1.0 - self.state_eps)
            delta_r = rec - t_img
            cur = rec

            raw_t_list.append(raw_t)
            raw_r_list.append(raw_r)
            gamma_t_list.append(gamma_t)
            gamma_r_list.append(gamma_r)
            delta_t_list.append(delta_t)
            delta_r_list.append(delta_r)
            inverse_preds_01.append(t_img)
            stage_preds_01.append(rec)

        curve_out_01 = cur[:, :, :h, :w]
        pred_01 = curve_out_01
        feat = feat[:, :, :h, :w]
        haze_crop = haze_01[:, :, :h, :w]

        if self.use_refine_head and self.refine_head is not None:
            refine_in = torch.cat([feat, pred_01, haze_crop], dim=1)
            refine_res = self.refine_head(refine_in)
            pred_01 = pred_01 + self.refine_scale * torch.tanh(refine_res)

        detail_res_01 = pred_01.new_zeros(pred_01.shape)
        detail_gate = pred_01.new_zeros((pred_01.shape[0], 1, pred_01.shape[2], pred_01.shape[3]))
        detail_pred_01 = pred_01
        if self.use_detail_branch and self.detail_head is not None:
            fusion_in = torch.cat([feat, pred_01, haze_crop], dim=1)
            detail_res_01 = torch.tanh(self.detail_head(fusion_in))
            if self.detail_gate_head is not None:
                detail_gate = torch.sigmoid(self.detail_gate_head(fusion_in))
            else:
                detail_gate = pred_01.new_ones((pred_01.shape[0], 1, pred_01.shape[2], pred_01.shape[3]))
            detail_pred_01 = (pred_01 + self.detail_scale * detail_res_01).clamp(0.0, 1.0)
            pred_01 = pred_01 + self.detail_scale * detail_gate * detail_res_01

        if self.final_clamp_only or not self.clamp_each_step:
            pred_01 = pred_01.clamp(self.state_eps, 1.0 - self.state_eps)
        else:
            pred_01 = pred_01.clamp(0.0, 1.0)
        pred = self._from_01(pred_01)
        gamma_t_list = [g[:, :, :h, :w] for g in gamma_t_list]
        gamma_r_list = [g[:, :, :h, :w] for g in gamma_r_list]
        raw_t_list = [g[:, :, :h, :w] for g in raw_t_list]
        raw_r_list = [g[:, :, :h, :w] for g in raw_r_list]
        delta_t_list = [g[:, :, :h, :w] for g in delta_t_list]
        delta_r_list = [g[:, :, :h, :w] for g in delta_r_list]
        stage_preds_01 = [s[:, :, :h, :w] for s in stage_preds_01]
        inverse_preds_01 = [s[:, :, :h, :w] for s in inverse_preds_01]
        inv_first = inv_first[:, :, :h, :w] if inv_first is not None else pred_01

        return {
            'pred': pred,
            'pred_01': pred_01,
            'gamma_t': gamma_t_list,
            'gamma_r': gamma_r_list,
            'gamma_t_last': gamma_t_list[-1],
            'gamma_r_last': gamma_r_list[-1],
            'raw_t': raw_t_list,
            'raw_r': raw_r_list,
            'delta_t': delta_t_list,
            'delta_r': delta_r_list,
            'inverse_first_01': inv_first,
            'inverse_preds_01': inverse_preds_01,
            'stage_preds_01': stage_preds_01,
            'curve_intermediate_last': stage_preds_01[-1],
            'curve_out_01': curve_out_01,
            'detail_res_01': detail_res_01,
            'detail_gate': detail_gate,
            'detail_pred_01': detail_pred_01,
            'feat': feat,
        }
