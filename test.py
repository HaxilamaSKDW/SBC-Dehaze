import os
import cv2
import yaml
import math
import argparse
import warnings
from glob import glob
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

warnings.filterwarnings('ignore')
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

from models import build_model
from utils.metrics import calculate_psnr, calculate_ssim

IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.PNG', '.JPG', '.JPEG')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, required=True, help='Path to the training or evaluation configuration')
    p.add_argument('--ckpt', type=str, required=True, help='Path to a model checkpoint or exported state dictionary')
    p.add_argument('--save_dir', type=str, required=True, help='Evaluation output directory')
    p.add_argument('--haze_dir', type=str, default='', help='Hazy image directory; defaults to TEST_HAZE_DIR or VAL_HAZE_DIR')
    p.add_argument('--clean_dir', type=str, default='', help='Ground-truth directory; defaults to TEST_CLEAN_DIR or VAL_CLEAN_DIR')
    p.add_argument('--batch_size', type=int, default=1, help='Evaluation batch size (1 recommended)')
    p.add_argument('--num_workers', type=int, default=2, help='dataloader workers')
    p.add_argument('--device', type=str, default='cuda', help='cuda / cpu / cuda:0')
    p.add_argument('--max_size', type=int, default=None, help='Maximum image side length; defaults to the configuration')
    p.add_argument('--no_resize', action='store_true', help='Disable resizing and evaluate full-resolution images')
    p.add_argument('--save_aux', action='store_true', help='Save auxiliary curve, detail and gamma visualizations')
    p.add_argument('--unpaired', action='store_true', help='Disable ground-truth lookup')
    p.add_argument('--use_ema', action='store_true', help='Prefer ema_state_dict in a full checkpoint')
    return p.parse_args()


def load_yaml(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def strip_module_prefix(state_dict):
    return {k[7:] if k.startswith('module.') else k: v for k, v in state_dict.items()}


def to_01(x: torch.Tensor, input_range: str) -> torch.Tensor:
    if str(input_range).lower() in ('minus_one_one', '-1_1', 'neg1_1'):
        return ((x + 1.0) * 0.5).clamp(0.0, 1.0)
    return x.clamp(0.0, 1.0)


def from_numpy_to_tensor(img_rgb: np.ndarray, input_range: str) -> torch.Tensor:
    x = torch.from_numpy(img_rgb.transpose(2, 0, 1)).float() / 255.0
    if str(input_range).lower() in ('minus_one_one', '-1_1', 'neg1_1'):
        x = x * 2.0 - 1.0
    return x


def imread_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f'OpenCV could not read image: {path}')
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def imwrite_rgb(path: str, img_01: np.ndarray):
    img_u8 = np.clip(np.round(img_01 * 255.0), 0, 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, img_bgr)


def resize_long_side(img: np.ndarray, max_size: int) -> np.ndarray:
    if max_size is None or max_size <= 0:
        return img
    h, w = img.shape[:2]
    long_side = max(h, w)
    if long_side <= max_size:
        return img
    scale = max_size / float(long_side)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def normalize_map_for_vis(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    x = x - x.amin(dim=[2, 3], keepdim=True)
    x = x / (x.amax(dim=[2, 3], keepdim=True) + 1e-6)
    return x

def normalize_pair_stem(stem: str) -> str:
    s = stem.lower()

    remove_tokens = [
        '_hazy', '-hazy', 'hazy',
        '_haze', '-haze', 'haze',
        '_gt', '-gt', 'gt',
        '_clean', '-clean', 'clean',
        '_clear', '-clear', 'clear',
    ]

    for token in remove_tokens:
        s = s.replace(token, '')

    s = s.replace('__', '_')
    s = s.strip('_- ')
    return s


def build_clean_map(clean_paths):
    clean_map = {}
    for p in clean_paths:
        stem = Path(p).stem

        clean_map[stem] = p

        clean_map[normalize_pair_stem(stem)] = p

    return clean_map
class PairedOrUnpairedFolderDataset(Dataset):
    def __init__(self, haze_dir: str, clean_dir: str, input_range: str, max_size: int = -1):
        self.haze_dir = haze_dir
        self.clean_dir = clean_dir.strip() if clean_dir else ''
        self.input_range = input_range
        self.max_size = int(max_size)

        haze_paths = []
        for ext in IMG_EXTS:
            haze_paths.extend(glob(os.path.join(haze_dir, f'*{ext}')))
        self.haze_paths = sorted(haze_paths)
        if len(self.haze_paths) == 0:
            raise RuntimeError(f'No test images found in directory: {haze_dir}')

        self.clean_map = {}
        if self.clean_dir:
            clean_paths = []
            for ext in IMG_EXTS:
                clean_paths.extend(glob(os.path.join(self.clean_dir, f'*{ext}')))

            self.clean_map = build_clean_map(clean_paths)

            print(f'[*] found GT images: {len(clean_paths)}')

    def __len__(self):
        return len(self.haze_paths)

    def __getitem__(self, idx):
        haze_path = self.haze_paths[idx]
        stem = Path(haze_path).stem
        haze = imread_rgb(haze_path)
        haze = resize_long_side(haze, self.max_size)
        haze_tensor = from_numpy_to_tensor(haze, self.input_range)

        sample = {
            'haze': haze_tensor,
            'name': stem,
            'haze_path': haze_path,
            'has_gt': False,
        }

        if self.clean_dir:
            key1 = stem
            key2 = normalize_pair_stem(stem)

            clean_path = None
            if key1 in self.clean_map:
                clean_path = self.clean_map[key1]
            elif key2 in self.clean_map:
                clean_path = self.clean_map[key2]

            if clean_path is not None:
                clean = imread_rgb(clean_path)
                clean = resize_long_side(clean, self.max_size)
                sample['clean'] = from_numpy_to_tensor(clean, self.input_range)
                sample['has_gt'] = True
        return sample






@torch.no_grad()
def load_checkpoint(model, ckpt_path: str, use_ema: bool = False):
    ckpt = torch.load(ckpt_path, map_location='cpu')

    if not isinstance(ckpt, dict):
        state = ckpt
        chosen_key = 'raw_state_dict'
    else:
        if use_ema and ckpt.get('ema_state_dict') is not None:
            state = ckpt['ema_state_dict']
            chosen_key = 'ema_state_dict'
        elif ckpt.get('model_state_dict') is not None:
            state = ckpt['model_state_dict']
            chosen_key = 'model_state_dict'
        elif ckpt.get('ema_state_dict') is not None:
            state = ckpt['ema_state_dict']
            chosen_key = 'ema_state_dict'
        elif ckpt.get('state_dict') is not None:
            state = ckpt['state_dict']
            chosen_key = 'state_dict'
        else:
            state = ckpt
            chosen_key = 'raw_dict'

    state = strip_module_prefix(state)
    msg = model.load_state_dict(state, strict=True)
    return chosen_key, msg


@torch.no_grad()
def run_test(model, loader, device, save_dir, input_range='minus_one_one', save_aux=False):
    model.eval()
    os.makedirs(save_dir, exist_ok=True)
    pred_dir = os.path.join(save_dir, 'pred')
    os.makedirs(pred_dir, exist_ok=True)

    aux_dirs = {}
    if save_aux:
        for k in ['inverse_first', 'curve_out', 'detail_pred', 'detail_gate', 'detail_res_abs', 'gamma_t', 'gamma_r']:
            aux_dirs[k] = os.path.join(save_dir, k)
            os.makedirs(aux_dirs[k], exist_ok=True)

    metric_rows = []
    psnr_sum = 0.0
    ssim_sum = 0.0
    metric_count = 0

    for batch in tqdm(loader, desc='Testing'):
        haze = batch['haze'].to(device, non_blocking=True)
        names = batch['name']
        outputs = model(haze)
        pred_01 = outputs['pred_01'].clamp(0.0, 1.0)

        for i in range(pred_01.shape[0]):
            name = names[i]
            pred_np = pred_01[i].detach().cpu().permute(1, 2, 0).numpy()
            imwrite_rgb(os.path.join(pred_dir, f'{name}.png'), pred_np)

            row = {'name': name}
            if bool(batch['has_gt'][i]):
                clean = batch['clean'][i:i+1].to(device, non_blocking=True)
                clean_01 = to_01(clean, input_range)
                cur_pred = pred_01[i:i+1]
                psnr = float(calculate_psnr(cur_pred, clean_01, data_range=1.0, size_average=True).item())
                ssim = float(calculate_ssim(cur_pred, clean_01, window_size=11, size_average=True, data_range=1.0).item())
                row['psnr'] = psnr
                row['ssim'] = ssim
                psnr_sum += psnr
                ssim_sum += ssim
                metric_count += 1

            metric_rows.append(row)

            if save_aux:
                inverse_first = outputs['inverse_first_01'][i].detach().clamp(0.0, 1.0).cpu().permute(1, 2, 0).numpy()
                curve_out = outputs['curve_out_01'][i].detach().clamp(0.0, 1.0).cpu().permute(1, 2, 0).numpy()
                detail_pred = outputs['detail_pred_01'][i].detach().clamp(0.0, 1.0).cpu().permute(1, 2, 0).numpy()
                detail_gate = outputs['detail_gate'][i:i+1].detach().clamp(0.0, 1.0)
                detail_gate = detail_gate.repeat(1, 3, 1, 1).cpu().squeeze(0).permute(1, 2, 0).numpy()
                detail_res = outputs['detail_res_01'][i:i+1].detach().float().abs().mean(dim=1, keepdim=True)
                detail_res = normalize_map_for_vis(detail_res).repeat(1, 3, 1, 1).cpu().squeeze(0).permute(1, 2, 0).numpy()
                gamma_t = outputs['gamma_t_last'][i:i+1].detach().float().mean(dim=1, keepdim=True)
                gamma_t = normalize_map_for_vis(gamma_t).repeat(1, 3, 1, 1).cpu().squeeze(0).permute(1, 2, 0).numpy()
                gamma_r = outputs['gamma_r_last'][i:i+1].detach().float().mean(dim=1, keepdim=True)
                gamma_r = normalize_map_for_vis(gamma_r).repeat(1, 3, 1, 1).cpu().squeeze(0).permute(1, 2, 0).numpy()

                imwrite_rgb(os.path.join(aux_dirs['inverse_first'], f'{name}.png'), inverse_first)
                imwrite_rgb(os.path.join(aux_dirs['curve_out'], f'{name}.png'), curve_out)
                imwrite_rgb(os.path.join(aux_dirs['detail_pred'], f'{name}.png'), detail_pred)
                imwrite_rgb(os.path.join(aux_dirs['detail_gate'], f'{name}.png'), detail_gate)
                imwrite_rgb(os.path.join(aux_dirs['detail_res_abs'], f'{name}.png'), detail_res)
                imwrite_rgb(os.path.join(aux_dirs['gamma_t'], f'{name}.png'), gamma_t)
                imwrite_rgb(os.path.join(aux_dirs['gamma_r'], f'{name}.png'), gamma_r)

    metrics_txt = os.path.join(save_dir, 'metrics.txt')
    metrics_csv = os.path.join(save_dir, 'metrics.csv')
    with open(metrics_csv, 'w', encoding='utf-8') as f:
        if metric_count > 0:
            f.write('name,psnr,ssim\n')
            for row in metric_rows:
                if 'psnr' in row:
                    f.write(f"{row['name']},{row['psnr']:.6f},{row['ssim']:.6f}\n")
        else:
            f.write('name\n')
            for row in metric_rows:
                f.write(f"{row['name']}\n")

    with open(metrics_txt, 'w', encoding='utf-8') as f:
        f.write(f'total_images: {len(metric_rows)}\n')
        f.write(f'with_gt: {metric_count}\n')
        if metric_count > 0:
            f.write(f'avg_psnr: {psnr_sum / metric_count:.6f}\n')
            f.write(f'avg_ssim: {ssim_sum / metric_count:.6f}\n')

    return {
        'total_images': len(metric_rows),
        'with_gt': metric_count,
        'avg_psnr': (psnr_sum / metric_count) if metric_count > 0 else None,
        'avg_ssim': (ssim_sum / metric_count) if metric_count > 0 else None,
        'metrics_txt': metrics_txt,
        'metrics_csv': metrics_csv,
        'pred_dir': pred_dir,
    }



def infer_test_dirs(cfg, args):
    haze_dir = args.haze_dir.strip() if args.haze_dir else ''
    clean_dir = args.clean_dir.strip() if args.clean_dir else ''
    ds = cfg.get('DATASET', {})

    if not haze_dir:
        haze_dir = ds.get('TEST_HAZE_DIR', '') or ds.get('VAL_HAZE_DIR', '')
    if not clean_dir:
        clean_dir = ds.get('TEST_CLEAN_DIR', '') or ds.get('VAL_CLEAN_DIR', '')
    if args.unpaired:
        clean_dir = ''
    return haze_dir, clean_dir



def main():
    args = parse_args()
    cfg = load_yaml(args.config)

    haze_dir, clean_dir = infer_test_dirs(cfg, args)
    if not haze_dir:
        raise ValueError('Provide --haze_dir or configure TEST_HAZE_DIR / VAL_HAZE_DIR')

    input_range = cfg['MODEL'].get('INPUT_RANGE', 'minus_one_one')
    if args.no_resize:
        max_size = -1
    elif args.max_size is not None:
        max_size = int(args.max_size)
    else:
        max_size = int(cfg.get('DATASET', {}).get('VAL_MAX_SIZE', -1))

    device_str = args.device
    if device_str == 'cuda' and not torch.cuda.is_available():
        device_str = 'cpu'
    device = torch.device(device_str)

    os.makedirs(args.save_dir, exist_ok=True)

    model = build_model(cfg).to(device)
    chosen_key, _ = load_checkpoint(model, args.ckpt, use_ema=args.use_ema)
    print(f'[*] checkpoint loaded from: {args.ckpt}')
    print(f'[*] loaded key: {chosen_key}')
    print(f'[*] haze_dir: {haze_dir}')
    print(f'[*] clean_dir: {clean_dir if clean_dir else "<None>"}')
    print(f'[*] input_range: {input_range}')
    print(f'[*] resize_enabled: {max_size > 0}')
    print(f'[*] max_size: {max_size}')

    dataset = PairedOrUnpairedFolderDataset(
        haze_dir=haze_dir,
        clean_dir=clean_dir,
        input_range=input_range,
        max_size=max_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=max(1, args.batch_size),
        shuffle=False,
        num_workers=max(0, args.num_workers),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    results = run_test(
        model=model,
        loader=loader,
        device=device,
        save_dir=args.save_dir,
        input_range=input_range,
        save_aux=args.save_aux,
    )

    print('\n===== Test Summary =====')
    print(f"total_images: {results['total_images']}")
    print(f"with_gt: {results['with_gt']}")
    if results['with_gt'] > 0:
        print(f"avg_psnr: {results['avg_psnr']:.6f}")
        print(f"avg_ssim: {results['avg_ssim']:.6f}")
    print(f"pred_dir: {results['pred_dir']}")
    print(f"metrics_txt: {results['metrics_txt']}")
    print(f"metrics_csv: {results['metrics_csv']}")


if __name__ == '__main__':
    main()
