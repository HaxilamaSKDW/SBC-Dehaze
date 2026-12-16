import os
import copy
import yaml
import argparse
import warnings
import random
import numpy as np
import cv2
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
from torch.cuda.amp import autocast, GradScaler
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm

from models import build_model
from utils.contrast_res import ContrastLossRes
from utils.metrics import calculate_psnr, calculate_ssim
from losses.edge_loss import EdgeLoss


class ModelEMA:
    def __init__(self, model, decay=0.999):
        base = model.module if hasattr(model, 'module') else model
        self.ema = copy.deepcopy(base).eval()
        self.decay = float(decay)
        for p in self.ema.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model):
        src = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
        dst = self.ema.state_dict()
        for k in dst.keys():
            if dst[k].dtype.is_floating_point:
                dst[k].copy_(dst[k] * self.decay + (1.0 - self.decay) * src[k])
            else:
                dst[k].copy_(src[k])


class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        return torch.mean(torch.sqrt((pred - target) ** 2 + self.eps ** 2))


class SSIMLoss(nn.Module):
    def __init__(self, window_size=11):
        super().__init__()
        self.window_size = int(window_size)

    def forward(self, x, y):
        return 1.0 - calculate_ssim(x, y, window_size=self.window_size, size_average=True, data_range=1.0)


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_distributed():
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        dist.init_process_group(backend='nccl', init_method='env://')
        torch.cuda.set_device(local_rank)
        return True, rank, world, local_rank
    return False, 0, 1, 0


def cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def is_main_process() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def load_config():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, required=True)
    args = p.parse_args()
    with open(args.config, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def strip_module_prefix(state_dict):
    return {k[7:] if k.startswith('module.') else k: v for k, v in state_dict.items()}


def load_partial_matching(model, ckpt_path, key_preference=('ema_state_dict', 'model_state_dict', 'state_dict')):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state = None
    if isinstance(ckpt, dict):
        for k in key_preference:
            if k in ckpt and ckpt[k] is not None:
                state = ckpt[k]
                break
        if state is None:
            state = ckpt
    else:
        state = ckpt
    state = strip_module_prefix(state)
    model_dict = model.state_dict()
    matched = {}
    for k, v in state.items():
        if k in model_dict and model_dict[k].shape == v.shape:
            matched[k] = v
    model_dict.update(matched)
    model.load_state_dict(model_dict, strict=False)
    return len(matched)


def save_checkpoint(path, epoch, model, ema, optimizer, scaler, scheduler, best_psnr, cfg):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
        'ema_state_dict': ema.ema.state_dict() if ema is not None else None,
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
        'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
        'best_psnr': best_psnr,
        'config': cfg,
    }, path)


def to_01(x: torch.Tensor, input_range: str) -> torch.Tensor:
    if str(input_range).lower() in ('minus_one_one', '-1_1', 'neg1_1'):
        return ((x + 1.0) * 0.5).clamp(0.0, 1.0)
    return x.clamp(0.0, 1.0)


def staged_tv(gamma_list, stage_weights):
    loss = gamma_list[0].new_tensor(0.0)
    for k, g in enumerate(gamma_list):
        tv_h = (g[:, :, 1:, :] - g[:, :, :-1, :]).abs().mean()
        tv_w = (g[:, :, :, 1:] - g[:, :, :, :-1]).abs().mean()
        wk = stage_weights[k] if k < len(stage_weights) else stage_weights[-1]
        loss = loss + float(wk) * (tv_h + tv_w)
    return loss


def align_tb_image(x: torch.Tensor, target_hw=None) -> torch.Tensor:
    if x.dim() == 3:
        x = x.unsqueeze(0)
    if target_hw is not None and tuple(x.shape[-2:]) != tuple(target_hw):
        x = F.interpolate(x, size=target_hw, mode='bilinear', align_corners=False)
    return x.squeeze(0).float().cpu()





def split_param_groups(model, trunk_lr, head_lr, weight_decay=1e-4):
    trunk, heads = [], []
    head_keys = ['t_head', 'r_head', 't_state', 'r_state', 'stage_t', 'stage_r', 'refine_head', 'detail_head', 'detail_gate_head']
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(key in n for key in head_keys):
            heads.append(p)
        else:
            trunk.append(p)
    groups = []
    if trunk:
        groups.append({'params': trunk, 'lr': trunk_lr, 'weight_decay': weight_decay})
    if heads:
        groups.append({'params': heads, 'lr': head_lr, 'weight_decay': weight_decay})
    return groups


def maybe_build_contrast_loss(cfg, device):
    loss_cfg = cfg['TRAINING']['LOSS']
    cr_weight = float(loss_cfg.get('CONTRAST_WEIGHT', 0.0))
    if cr_weight <= 0:
        return None, 0.0
    backbone_weights = loss_cfg.get('CONTRAST_BACKBONE_WEIGHTS', 'imagenet')
    if isinstance(backbone_weights, str) and backbone_weights not in ('imagenet', '', 'none', 'None') and not os.path.isfile(backbone_weights):
        raise FileNotFoundError(f'Contrast backbone weights not found: {backbone_weights}')
    ablation = bool(loss_cfg.get('CONTRAST_ABLATION', False))
    feature_weights = loss_cfg.get('CONTRAST_FEATURE_WEIGHTS', [1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0])
    criterion = ContrastLossRes(feature_weights=feature_weights, backbone_weights=backbone_weights, ablation=ablation).to(device)
    criterion.eval()
    return criterion, cr_weight


def resolve_dataloaders(cfg):
    from datasets.paired_dataset import get_dataloaders as get_generic_dataloaders

    data_mode = str(cfg['TRAINING'].get('DATA_MODE', 'haze4k')).lower()
    if data_mode in ('haze4k', 'h4k', 'synthetic', 'nhhaze', 'nh', 'real', 'ohaze', 'o', 'densehaze', 'dense', 'mix_h4k', 'synthetic_from_nh_pipe'):
        train_loader, val_loader = get_generic_dataloaders(cfg)
        return train_loader, val_loader
    raise ValueError(f'Unsupported DATA_MODE: {data_mode}')


@torch.no_grad()
def validate(model, loader, device, input_range, use_ema=False, return_visuals=False):
    if loader is None:
        return 0.0, 0.0, None
    net = model.ema if use_ema else (model.module if hasattr(model, 'module') else model)
    net.eval()
    psnr_sum = torch.zeros(1, device=device)
    ssim_sum = torch.zeros(1, device=device)
    count = torch.zeros(1, device=device)

    visuals = None
    for batch_idx, batch in enumerate(loader):
        haze = batch['haze'].to(device, non_blocking=True)
        clean = batch['clean'].to(device, non_blocking=True)
        out = net(haze)
        pred_01 = out['pred_01'].clamp(0.0, 1.0)
        clean_01 = to_01(clean, input_range)
        haze_01 = to_01(haze, input_range)
        psnr_sum += calculate_psnr(pred_01, clean_01).detach()
        ssim_sum += calculate_ssim(pred_01, clean_01).detach()
        count += 1

        if return_visuals and visuals is None:
            target_hw = haze_01[0:1].shape[-2:]
            gt = out['gamma_t_last'][0:1].float().mean(dim=1, keepdim=True)
            gr = out['gamma_r_last'][0:1].float().mean(dim=1, keepdim=True)
            gt = (gt - gt.amin(dim=[2, 3], keepdim=True)) / (gt.amax(dim=[2, 3], keepdim=True) - gt.amin(dim=[2, 3], keepdim=True) + 1e-6)
            gr = (gr - gr.amin(dim=[2, 3], keepdim=True)) / (gr.amax(dim=[2, 3], keepdim=True) - gr.amin(dim=[2, 3], keepdim=True) + 1e-6)
            detail_gate = out['detail_gate'][0:1].float().clamp(0.0, 1.0)
            detail_res = out['detail_res_01'][0:1].float()
            detail_res = detail_res.abs().mean(dim=1, keepdim=True)
            detail_res = (detail_res - detail_res.amin(dim=[2, 3], keepdim=True)) / (detail_res.amax(dim=[2, 3], keepdim=True) - detail_res.amin(dim=[2, 3], keepdim=True) + 1e-6)
            visuals = {
                'haze': align_tb_image(haze_01[0:1], target_hw),
                'inverse': align_tb_image(out['inverse_first_01'][0:1], target_hw),
                'curve_out': align_tb_image(out['curve_out_01'][0:1], target_hw),
                'detail_pred': align_tb_image(out['detail_pred_01'][0:1], target_hw),
                'detail_gate': align_tb_image(detail_gate.repeat(1, 3, 1, 1), target_hw),
                'detail_res': align_tb_image(detail_res.repeat(1, 3, 1, 1), target_hw),
                'detail_res_abs': align_tb_image(detail_res.repeat(1, 3, 1, 1), target_hw),
                'pred': align_tb_image(pred_01[0:1], target_hw),
                'clean': align_tb_image(clean_01[0:1], target_hw),
                'gamma_t': align_tb_image(gt.repeat(1, 3, 1, 1), target_hw),
                'gamma_r': align_tb_image(gr.repeat(1, 3, 1, 1), target_hw),
            }

    if dist.is_initialized():
        dist.all_reduce(psnr_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(ssim_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
    psnr = (psnr_sum / count.clamp(min=1)).item()
    ssim = (ssim_sum / count.clamp(min=1)).item()
    return psnr, ssim, visuals


def maybe_log_train_visuals(logger, step, batch, outputs, input_range):
    if logger is None or (step % 400 != 0):
        return

    vis_device = outputs['pred_01'].device
    haze_01 = to_01(batch['haze'][:1].to(vis_device, non_blocking=True), input_range)
    clean_01 = to_01(batch['clean'][:1].to(vis_device, non_blocking=True), input_range)
    pred_01 = outputs['pred_01'][:1].detach().clamp(0.0, 1.0)
    inv_01 = outputs['inverse_first_01'][:1].detach().clamp(0.0, 1.0)

    gt = outputs['gamma_t_last'][:1].detach().float().mean(dim=1, keepdim=True)
    gr = outputs['gamma_r_last'][:1].detach().float().mean(dim=1, keepdim=True)
    gt = (gt - gt.amin(dim=[2, 3], keepdim=True)) / (gt.amax(dim=[2, 3], keepdim=True) - gt.amin(dim=[2, 3], keepdim=True) + 1e-6)
    gr = (gr - gr.amin(dim=[2, 3], keepdim=True)) / (gr.amax(dim=[2, 3], keepdim=True) - gr.amin(dim=[2, 3], keepdim=True) + 1e-6)

    target_hw = haze_01.shape[-2:]
    curve_01 = outputs['curve_out_01'][:1].detach().clamp(0.0, 1.0)
    detail_pred_01 = outputs['detail_pred_01'][:1].detach().clamp(0.0, 1.0)
    detail_gate_01 = outputs['detail_gate'][:1].detach().clamp(0.0, 1.0)
    detail_res_01 = outputs['detail_res_01'][:1].detach().float().abs().mean(dim=1, keepdim=True)
    detail_res_01 = (detail_res_01 - detail_res_01.amin(dim=[2, 3], keepdim=True)) / (detail_res_01.amax(dim=[2, 3], keepdim=True) - detail_res_01.amin(dim=[2, 3], keepdim=True) + 1e-6)

    logger.log_image('VisualTrain/1_Haze', align_tb_image(haze_01, target_hw), step)
    logger.log_image('VisualTrain/2_InverseFirst', align_tb_image(inv_01, target_hw), step)
    logger.log_image('VisualTrain/3_CurveOut', align_tb_image(curve_01, target_hw), step)
    logger.log_image('VisualTrain/4_DetailPred', align_tb_image(detail_pred_01, target_hw), step)
    logger.log_image('VisualTrain/5_DetailGate', align_tb_image(detail_gate_01.repeat(1, 3, 1, 1), target_hw), step)
    logger.log_image('VisualTrain/6_Pred', align_tb_image(pred_01, target_hw), step)
    logger.log_image('VisualTrain/7_Clean', align_tb_image(clean_01, target_hw), step)
    logger.log_image('VisualTrain/8_GammaT_Last', align_tb_image(gt.repeat(1, 3, 1, 1), target_hw), step)
    logger.log_image('VisualTrain/9_GammaR_Last', align_tb_image(gr.repeat(1, 3, 1, 1), target_hw), step)
    logger.log_image('VisualTrain/10_DetailResAbs', align_tb_image(detail_res_01.repeat(1, 3, 1, 1), target_hw), step)


def main():
    cfg = load_config()
    distributed, rank, world_size, local_rank = init_distributed()
    seed_all(int(cfg.get('SEED', 3407)) + rank)
    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')

    log_cfg = cfg.get('LOGGING', {})
    use_tb = bool(log_cfg.get('USE_TENSORBOARD', True))
    save_tb_images = bool(log_cfg.get('SAVE_TB_IMAGES', True))

    logger = None
    if is_main_process() and use_tb:
        from utils.logger import TensorboardLogger
        log_dir = log_cfg.get('LOG_DIR', None)
        if log_dir:
            logger = TensorboardLogger(log_dir, flush_every=50)

    os.makedirs(cfg['LOGGING']['CHECKPOINT_DIR'], exist_ok=True)

    model = build_model(cfg).to(device)
    if cfg['MODEL'].get('INIT_BACKBONE_PATH', ''):
        matched = load_partial_matching(model, cfg['MODEL']['INIT_BACKBONE_PATH'])
        if is_main_process():
            print(f'[*] partial init matched params: {matched}', flush=True)

    if distributed:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=bool(cfg['TRAINING'].get('FIND_UNUSED_PARAMETERS', False)),
        )

    ema_decay = float(cfg['TRAINING'].get('EMA_DECAY', 0.0))
    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0 else None

    trunk_lr = float(cfg['OPTIM'].get('TRUNK_LR', cfg['OPTIM'].get('LR', 2e-4)))
    head_lr = float(cfg['OPTIM'].get('HEAD_LR', cfg['OPTIM'].get('LR', 2e-4)))
    min_lr = float(cfg['OPTIM'].get('MIN_LR', 1e-6))
    optimizer = AdamW(
        split_param_groups(model.module if hasattr(model, 'module') else model, trunk_lr, head_lr, cfg['OPTIM'].get('WEIGHT_DECAY', 1e-4)),
        betas=(0.9, 0.999),
    )
    total_epochs = int(cfg['TRAINING']['EPOCHS'])
    warmup_epochs = int(cfg['TRAINING'].get('WARMUP_EPOCHS', 5))
    if warmup_epochs > 0 and total_epochs > warmup_epochs:
        warmup = LinearLR(optimizer, start_factor=float(cfg['TRAINING'].get('WARMUP_START_FACTOR', 0.25)), end_factor=1.0, total_iters=max(1, warmup_epochs))
        cosine = CosineAnnealingLR(optimizer, T_max=max(1, total_epochs - warmup_epochs), eta_min=min_lr)
        scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=min_lr)
    scaler = GradScaler(enabled=bool(cfg['TRAINING'].get('USE_AMP', True)))

    start_epoch = 0
    best_psnr = -1.0
    resume_path = cfg['MODEL'].get('RESUME_PATH', '')
    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location='cpu')
        base = model.module if hasattr(model, 'module') else model
        base.load_state_dict(strip_module_prefix(ckpt['model_state_dict']), strict=True)
        if ema is not None and ckpt.get('ema_state_dict') is not None:
            ema.ema.load_state_dict(strip_module_prefix(ckpt['ema_state_dict']), strict=True)
        if 'optimizer_state_dict' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if 'scheduler_state_dict' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        if 'scaler_state_dict' in ckpt and ckpt['scaler_state_dict'] is not None:
            scaler.load_state_dict(ckpt['scaler_state_dict'])
        start_epoch = int(ckpt.get('epoch', 0)) + 1
        best_psnr = float(ckpt.get('best_psnr', -1.0))
        if is_main_process():
            print(f'[*] Resume from: {resume_path} | start_epoch={start_epoch}', flush=True)

    char_loss = CharbonnierLoss(eps=float(cfg['TRAINING']['LOSS'].get('CHAR_EPS', 1e-3))).to(device)
    ssim_loss = SSIMLoss(window_size=11).to(device)
    edge_loss = EdgeLoss().to(device)
    contrast_loss, contrast_weight = maybe_build_contrast_loss(cfg, device)

    train_loader, val_loader = resolve_dataloaders(cfg)
    train_sampler = getattr(train_loader, 'sampler', None)
    val_freq = int(cfg['LOGGING'].get('VAL_FREQ', 5))
    clip_grad = float(cfg['TRAINING'].get('CLIP_GRAD', 1.0))
    input_range = cfg['MODEL'].get('INPUT_RANGE', 'minus_one_one')

    loss_cfg = cfg['TRAINING']['LOSS']
    w_char = float(loss_cfg.get('CHAR', 1.0))
    w_ssim = float(loss_cfg.get('SSIM', 1.0))
    w_edge = float(loss_cfg.get('EDGE', 0.0))
    w_detail_aux = float(loss_cfg.get('DETAIL_AUX', 0.15))
    w_gate_reg = float(loss_cfg.get('DETAIL_GATE_REG', 0.02))
    detail_gate_target = float(loss_cfg.get('DETAIL_GATE_TARGET', 0.18))
    w_tv_t = float(loss_cfg.get('CURVE_TV_T', 0.0))
    w_tv_r = float(loss_cfg.get('CURVE_TV_R', 0.0))
    tv_stage_weights = loss_cfg.get('CURVE_TV_STAGE_WEIGHTS', [1.0, 0.9, 0.8, 0.7, 0.55, 0.4, 0.3, 0.2])

    global_step = start_epoch * max(1, len(train_loader))
    for epoch in range(start_epoch, total_epochs):
        if hasattr(train_sampler, 'set_epoch'):
            train_sampler.set_epoch(epoch)

        model.train()
        pbar = tqdm(train_loader, disable=not is_main_process(), desc=f'Epoch [{epoch + 1}/{total_epochs}]')
        running = {'loss': 0.0, 'char': 0.0, 'ssim': 0.0, 'edge': 0.0, 'detail_aux': 0.0, 'gate_reg': 0.0, 'tv_t': 0.0, 'tv_r': 0.0, 'contrast': 0.0, 'detail_gate_mean': 0.0}

        for it, batch in enumerate(pbar, start=1):
            haze = batch['haze'].to(device, non_blocking=True)
            clean = batch['clean'].to(device, non_blocking=True)
            clean_01 = to_01(clean, input_range)
            haze_01 = to_01(haze, input_range)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=bool(cfg['TRAINING'].get('USE_AMP', True))):
                outputs = model(haze)
                pred = outputs['pred']
                pred_01 = outputs['pred_01']
                loss_char = char_loss(pred, clean)
                loss_ssim = ssim_loss(pred_01, clean_01)
                loss_edge = edge_loss(pred_01, clean_01) if w_edge > 0 else pred_01.new_tensor(0.0)
                detail_pred_01 = outputs.get('detail_pred_01', pred_01)
                detail_gate = outputs.get('detail_gate', pred_01[:, :1])
                loss_detail_aux = F.l1_loss(detail_pred_01, clean_01) if w_detail_aux > 0 else pred_01.new_tensor(0.0)
                loss_gate_reg = (detail_gate.mean() - detail_gate_target) ** 2 if w_gate_reg > 0 else pred_01.new_tensor(0.0)
                loss_tv_t = staged_tv(outputs['gamma_t'], tv_stage_weights) if w_tv_t > 0 else pred_01.new_tensor(0.0)
                loss_tv_r = staged_tv(outputs['gamma_r'], tv_stage_weights) if w_tv_r > 0 else pred_01.new_tensor(0.0)
                loss_contrast = contrast_loss(pred_01, clean_01, haze_01) if contrast_loss is not None and contrast_weight > 0 else pred_01.new_tensor(0.0)
                loss = (
                    w_char * loss_char +
                    w_ssim * loss_ssim +
                    w_edge * loss_edge +
                    w_detail_aux * loss_detail_aux +
                    w_gate_reg * loss_gate_reg +
                    w_tv_t * loss_tv_t +
                    w_tv_r * loss_tv_r +
                    contrast_weight * loss_contrast
                )

            scaler.scale(loss).backward()
            if clip_grad > 0:
                scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), clip_grad)
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model)

            running['loss'] += float(loss.detach().item())
            running['char'] += float(loss_char.detach().item())
            running['ssim'] += float(loss_ssim.detach().item())
            running['edge'] += float(loss_edge.detach().item())
            running['detail_aux'] += float(loss_detail_aux.detach().item())
            running['gate_reg'] += float(loss_gate_reg.detach().item())
            running['tv_t'] += float(loss_tv_t.detach().item())
            running['tv_r'] += float(loss_tv_r.detach().item())
            running['contrast'] += float(loss_contrast.detach().item())

            gamma_t_mean = torch.stack([g.abs().mean() for g in outputs['gamma_t']]).mean().detach()
            gamma_r_mean = torch.stack([g.abs().mean() for g in outputs['gamma_r']]).mean().detach()
            detail_gate_mean = outputs.get('detail_gate', pred_01[:, :1]).mean().detach()
            detail_gate_min = outputs.get('detail_gate', pred_01[:, :1]).amin().detach()
            detail_gate_max = outputs.get('detail_gate', pred_01[:, :1]).amax().detach()
            pred_curve_l1 = (pred_01 - outputs.get('curve_out_01', pred_01)).abs().mean().detach()
            pred_detail_l1 = (pred_01 - outputs.get('detail_pred_01', pred_01)).abs().mean().detach()
            running['detail_gate_mean'] += float(detail_gate_mean.item())
            dtr = (outputs['gamma_t_last'].abs().mean() - outputs['gamma_r_last'].abs().mean()).abs() / (outputs['gamma_t_last'].abs().mean() + 1e-6)
            pbar.set_postfix(loss=f"{running['loss'] / it:.4f}", gt=f"{gamma_t_mean.item():.4f}", gr=f"{gamma_r_mean.item():.4f}", dg=f"{detail_gate_mean.item():.3f}")

            if logger is not None:
                logger.log_scalars({
                    'Loss/Train_Iter_Total': loss.detach(),
                    'Loss/Train_Iter_Char': loss_char.detach(),
                    'Loss/Train_Iter_SSIM': loss_ssim.detach(),
                    'Loss/Train_Iter_Edge': loss_edge.detach(),
                    'Loss/Train_Iter_DetailAux': loss_detail_aux.detach(),
                    'Loss/Train_Iter_DetailGateReg': loss_gate_reg.detach(),
                    'Loss/Train_Iter_TV_t': loss_tv_t.detach(),
                    'Loss/Train_Iter_TV_r': loss_tv_r.detach(),
                    'Loss/Train_Iter_Contrast': loss_contrast.detach(),
                    'Params/Gamma_t_MeanAbs': gamma_t_mean,
                    'Params/Gamma_r_MeanAbs': gamma_r_mean,
                    'Params/DetailGate_Mean': detail_gate_mean,
                    'Params/DetailGate_Min': detail_gate_min,
                    'Params/DetailGate_Max': detail_gate_max,
                    'Params/PredCurve_L1': pred_curve_l1,
                    'Params/PredDetail_L1': pred_detail_l1,
                    'Params/Gamma_Dtr': dtr.detach(),
                    'Hyperparams/LR_trunk': torch.tensor(optimizer.param_groups[0]['lr'], device=device),
                    'Hyperparams/LR_head': torch.tensor(optimizer.param_groups[-1]['lr'], device=device),
                }, global_step)
                if global_step % 500 == 0:
                    logger.log_histogram('Hist/Gamma_t_Last', outputs['gamma_t_last'], global_step)
                    logger.log_histogram('Hist/Gamma_r_Last', outputs['gamma_r_last'], global_step)
                if save_tb_images:
                    maybe_log_train_visuals(logger, global_step, batch, outputs, input_range)
            global_step += 1

        scheduler.step()

        if logger is not None:
            n = max(1, len(train_loader))
            logger.log_scalars({
                'Loss/Train_Epoch_Total': running['loss'] / n,
                'Loss/Train_Epoch_Char': running['char'] / n,
                'Loss/Train_Epoch_SSIM': running['ssim'] / n,
                'Loss/Train_Epoch_Edge': running['edge'] / n,
                'Loss/Train_Epoch_DetailAux': running['detail_aux'] / n,
                'Loss/Train_Epoch_DetailGateReg': running['gate_reg'] / n,
                'Loss/Train_Epoch_TV_t': running['tv_t'] / n,
                'Loss/Train_Epoch_TV_r': running['tv_r'] / n,
                'Loss/Train_Epoch_Contrast': running['contrast'] / n,
                'Params/Train_Epoch_DetailGateMean': running['detail_gate_mean'] / n,
            }, epoch + 1)

        if val_loader is not None and (((epoch + 1) % val_freq == 0) or (epoch + 1 == total_epochs)):
            eval_holder = ema if ema is not None else model
            psnr, ssim, visuals = validate(
                eval_holder,
                val_loader,
                device,
                input_range,
                use_ema=(ema is not None),
                return_visuals=(is_main_process() and logger is not None and save_tb_images)
            )
            if is_main_process():
                print(f'[Val] epoch={epoch + 1} psnr={psnr:.4f} ssim={ssim:.4f} best={best_psnr:.4f}', flush=True)
                if logger is not None:
                    logger.log_scalars({'Metrics/Val_PSNR': psnr, 'Metrics/Val_SSIM': ssim}, epoch + 1)
                    if visuals is not None:
                        logger.log_image('VisualVal/1_Haze', visuals['haze'], epoch + 1)
                        logger.log_image('VisualVal/2_InverseFirst', visuals['inverse'], epoch + 1)
                        logger.log_image('VisualVal/3_CurveOut', visuals['curve_out'], epoch + 1)
                        logger.log_image('VisualVal/4_DetailPred', visuals['detail_pred'], epoch + 1)
                        logger.log_image('VisualVal/5_DetailGate', visuals['detail_gate'], epoch + 1)
                        logger.log_image('VisualVal/6_Pred', visuals['pred'], epoch + 1)
                        logger.log_image('VisualVal/7_Clean', visuals['clean'], epoch + 1)
                        logger.log_image('VisualVal/8_Gamma_t_Last', visuals['gamma_t'], epoch + 1)
                        logger.log_image('VisualVal/9_Gamma_r_Last', visuals['gamma_r'], epoch + 1)
                        if 'detail_res_abs' in visuals:
                            logger.log_image('VisualVal/10_DetailResAbs', visuals['detail_res_abs'], epoch + 1)
                        elif 'detail_res' in visuals:
                            logger.log_image('VisualVal/10_DetailResAbs', visuals['detail_res'], epoch + 1)
                save_checkpoint(
                    os.path.join(cfg['LOGGING']['CHECKPOINT_DIR'], 'last.pth'),
                    epoch,
                    model,
                    ema,
                    optimizer,
                    scaler,
                    scheduler,
                    max(best_psnr, psnr),
                    cfg,
                )
                if psnr > best_psnr:
                    best_psnr = psnr
                    save_checkpoint(
                        os.path.join(cfg['LOGGING']['CHECKPOINT_DIR'], 'best.pth'),
                        epoch,
                        model,
                        ema,
                        optimizer,
                        scaler,
                        scheduler,
                        best_psnr,
                        cfg,
                    )
        else:
            if is_main_process():
                save_checkpoint(
                    os.path.join(cfg['LOGGING']['CHECKPOINT_DIR'], 'last.pth'),
                    epoch,
                    model,
                    ema,
                    optimizer,
                    scaler,
                    scheduler,
                    best_psnr,
                    cfg,
                )

    if logger is not None:
        logger.close()
    cleanup_distributed()


if __name__ == '__main__':
    main()
