import os
import cv2
import json
import torch
import random
import numpy as np
from typing import List, Dict, Optional
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler


IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.JPG', '.PNG', '.JPEG')


class _PairNormTransform:
    def __call__(self, image, image_clean):
        image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        image_clean = torch.from_numpy(image_clean.transpose(2, 0, 1)).float() / 255.0
        image = image * 2.0 - 1.0
        image_clean = image_clean * 2.0 - 1.0
        return {'image': image, 'image_clean': image_clean}


class _PairAugTransform:
    def __init__(self, strong_aug: bool = False):
        self.strong_aug = bool(strong_aug)

    def __call__(self, image, image_clean):
        if random.random() < 0.5:
            image = np.ascontiguousarray(image[:, ::-1, :])
            image_clean = np.ascontiguousarray(image_clean[:, ::-1, :])

        if self.strong_aug:
            if random.random() < 0.30:
                k = random.randint(0, 3)
                if k > 0:
                    image = np.ascontiguousarray(np.rot90(image, k))
                    image_clean = np.ascontiguousarray(np.rot90(image_clean, k))
            if random.random() < 0.25:
                alpha = random.uniform(0.9, 1.1)
                beta = random.uniform(-8.0, 8.0)
                image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
                image_clean = np.clip(image_clean.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        return {'image': image, 'image_clean': image_clean}


def _is_dist_ready() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def worker_init_fn(worker_id: int):
    cv2.setNumThreads(0)
    seed = int(np.random.get_state()[1][0]) + worker_id
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)


def _read_image(path: str):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"[!] OpenCV could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _pad_to_min_size(img: np.ndarray, patch_size: int) -> np.ndarray:
    h, w = img.shape[:2]
    pad_h = max(0, patch_size - h)
    pad_w = max(0, patch_size - w)
    if pad_h > 0 or pad_w > 0:
        img = cv2.copyMakeBorder(
            img, 0, pad_h, 0, pad_w,
            borderType=cv2.BORDER_REFLECT_101,
        )
    return img


def _resize_max_side(img: np.ndarray, max_size: Optional[int]) -> np.ndarray:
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


def _match_clean_path(clean_dir: str, haze_name: str) -> str:
    candidates = [os.path.join(clean_dir, haze_name)]
    stem, ext = os.path.splitext(haze_name)
    if '_hazy' in stem:
        candidates.append(os.path.join(clean_dir, stem.replace('_hazy', '_GT') + ext))
        candidates.append(os.path.join(clean_dir, stem.replace('_hazy', '') + ext))
    if '_' in stem:
        candidates.append(os.path.join(clean_dir, stem.split('_')[0] + ext))

    base_names = []
    if '_hazy' in stem:
        base_names.extend([stem.replace('_hazy', '_GT'), stem.replace('_hazy', '')])
    if '_' in stem:
        base_names.append(stem.split('_')[0])
    base_names.append(stem)

    for base in base_names:
        for e in IMG_EXTS:
            candidates.append(os.path.join(clean_dir, base + e))

    seen = set()
    uniq_candidates = []
    for path in candidates:
        if path not in seen:
            uniq_candidates.append(path)
            seen.add(path)

    for path in uniq_candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"[!] No clean image matching {haze_name} in {clean_dir}")


def _make_norm_transform():
    return _PairNormTransform()


def _make_joint_pair_aug(strong_aug: bool = False):
    return _PairAugTransform(strong_aug=strong_aug)


class PatchFolderPairedDataset(Dataset):

    def __init__(self, haze_dir: str, clean_dir: str, patch_size: int = 256, is_train: bool = True,
                 strong_aug: bool = False, train_repeat_factor: int = 1):
        super().__init__()
        if not os.path.isdir(haze_dir) or not os.path.isdir(clean_dir):
            raise FileNotFoundError(f"[!] Training directory not found:\n{haze_dir}\n{clean_dir}")

        self.haze_dir = haze_dir
        self.clean_dir = clean_dir
        self.patch_size = int(patch_size)
        self.is_train = bool(is_train)
        self.norm = _make_norm_transform()
        self.aug = _make_joint_pair_aug(strong_aug=strong_aug) if self.is_train else None
        self.train_repeat_factor = max(1, int(train_repeat_factor))

        haze_names = sorted([f for f in os.listdir(haze_dir) if f.endswith(IMG_EXTS)])
        if len(haze_names) == 0:
            raise ValueError(f"[!] No images found in {haze_dir}.")

        valid_names = []
        for name in haze_names:
            try:
                _ = _match_clean_path(clean_dir, name)
                valid_names.append(name)
            except FileNotFoundError:
                continue

        if len(valid_names) == 0:
            raise ValueError(f"[!] No paired samples in {haze_dir} and {clean_dir}.")
        self.img_names = valid_names

    def __len__(self):
        base_len = len(self.img_names)
        if self.is_train:
            return base_len * self.train_repeat_factor
        return base_len

    def _random_crop_pair(self, haze: np.ndarray, clean: np.ndarray):
        haze = _pad_to_min_size(haze, self.patch_size)
        clean = _pad_to_min_size(clean, self.patch_size)
        h, w = haze.shape[:2]
        if self.is_train:
            y = 0 if h == self.patch_size else random.randint(0, h - self.patch_size)
            x = 0 if w == self.patch_size else random.randint(0, w - self.patch_size)
        else:
            y = max(0, (h - self.patch_size) // 2)
            x = max(0, (w - self.patch_size) // 2)
        haze = haze[y:y + self.patch_size, x:x + self.patch_size]
        clean = clean[y:y + self.patch_size, x:x + self.patch_size]
        return haze, clean

    def __getitem__(self, idx: int):
        if self.is_train:
            idx = idx % len(self.img_names)
        img_name = self.img_names[idx]
        haze = _read_image(os.path.join(self.haze_dir, img_name))
        clean = _read_image(_match_clean_path(self.clean_dir, img_name))

        haze, clean = self._random_crop_pair(haze, clean)
        if self.aug is not None:
            out = self.aug(image=haze, image_clean=clean)
            haze, clean = out['image'], out['image_clean']

        transformed = self.norm(image=haze, image_clean=clean)
        return {'haze': transformed['image'], 'clean': transformed['image_clean'], 'name': img_name}


class IndexedCropPairedDataset(Dataset):

    def __init__(self, json_path: str, haze_dir: str, clean_dir: str, patch_size: int = 256,
                 is_train: bool = True, strong_aug: bool = False):
        super().__init__()
        if not os.path.isfile(json_path):
            raise FileNotFoundError(f"[!] Patch index not found: {json_path}")
        self.haze_dir = haze_dir
        self.clean_dir = clean_dir
        self.patch_size = int(patch_size)
        self.is_train = bool(is_train)
        self.norm = _make_norm_transform()
        self.aug = _make_joint_pair_aug(strong_aug=strong_aug) if self.is_train else None

        with open(json_path, 'r', encoding='utf-8') as f:
            self.valid_patches: List[Dict] = json.load(f)
        if len(self.valid_patches) == 0:
            raise ValueError(f"[!] Empty patch index: {json_path}")

    def __len__(self):
        return len(self.valid_patches)

    def __getitem__(self, idx: int):
        info = self.valid_patches[idx]
        haze_name = info['image_name']
        y = int(info.get('y', 0))
        x = int(info.get('x', 0))

        haze = _read_image(os.path.join(self.haze_dir, haze_name))
        clean = _read_image(_match_clean_path(self.clean_dir, haze_name))

        haze = _pad_to_min_size(haze, self.patch_size)
        clean = _pad_to_min_size(clean, self.patch_size)
        h, w = haze.shape[:2]
        y = min(max(0, y), max(0, h - self.patch_size))
        x = min(max(0, x), max(0, w - self.patch_size))
        haze = haze[y:y + self.patch_size, x:x + self.patch_size]
        clean = clean[y:y + self.patch_size, x:x + self.patch_size]

        if self.aug is not None:
            out = self.aug(image=haze, image_clean=clean)
            haze, clean = out['image'], out['image_clean']

        transformed = self.norm(image=haze, image_clean=clean)
        return {'haze': transformed['image'], 'clean': transformed['image_clean'], 'name': haze_name}


class FullImageValDataset(Dataset):
    def __init__(self, haze_dir: str, clean_dir: str, max_size: Optional[int] = 1024):
        super().__init__()
        if not os.path.isdir(haze_dir) or not os.path.isdir(clean_dir):
            raise FileNotFoundError(f"[!] Validation directory not found:\n{haze_dir}\n{clean_dir}")
        self.haze_dir = haze_dir
        self.clean_dir = clean_dir
        self.max_size = max_size
        self.is_train = False
        self.train_repeat_factor = 1
        self.img_names = sorted([f for f in os.listdir(haze_dir) if f.endswith(IMG_EXTS)])
        if len(self.img_names) == 0:
            raise ValueError(f"[!] Empty validation directory: {haze_dir}")

        self.transform = _make_norm_transform()

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx: int):
        haze_name = self.img_names[idx]
        haze = _read_image(os.path.join(self.haze_dir, haze_name))
        clean = _read_image(_match_clean_path(self.clean_dir, haze_name))

        orig_h, orig_w = haze.shape[:2]
        haze = _resize_max_side(haze, self.max_size)
        clean = _resize_max_side(clean, self.max_size)

        transformed = self.transform(image=haze, image_clean=clean)
        return {
            'haze': transformed['image'],
            'clean': transformed['image_clean'],
            'name': haze_name,
            'orig_hw': (orig_h, orig_w),
        }


def _maybe_subsample_train_dataset(train_dataset, params):
    data_cfg = params['DATASET']
    max_samples = int(data_cfg.get('MAX_TRAIN_SAMPLES', 0) or 0)
    if max_samples <= 0:
        return train_dataset

    seed = int(params.get('SEED', 3407))
    if hasattr(train_dataset, 'img_names'):
        total = len(train_dataset.img_names)
        if max_samples < total:
            rng = random.Random(seed)
            train_dataset.img_names = sorted(rng.sample(train_dataset.img_names, max_samples))
            print(f"[*] Training subset enabled: {max_samples}/{total} images")
    elif hasattr(train_dataset, 'valid_patches'):
        total = len(train_dataset.valid_patches)
        if max_samples < total:
            rng = random.Random(seed)
            indices = rng.sample(range(total), max_samples)
            train_dataset.valid_patches = [train_dataset.valid_patches[i] for i in sorted(indices)]
            print(f"[*] Training subset enabled: {max_samples}/{total} indexed patches")
    return train_dataset


def get_dataloaders(params):
    data_cfg = params['DATASET']
    num_workers = int(params['SYSTEM']['NUM_WORKERS'])
    val_num_workers = max(1, int(params['SYSTEM'].get('VAL_NUM_WORKERS', 2)))
    patch_size = int(data_cfg.get('PATCH_SIZE', data_cfg.get('H4K_PATCH_SIZE', 256)))
    strong_aug = bool(data_cfg.get('H4K_STRONG_AUG', False) or data_cfg.get('STRONG_AUG', False))
    train_repeat_factor = int(data_cfg.get('TRAIN_REPEAT_FACTOR', 1) or 1)

    use_json = bool(data_cfg.get('H4K_USE_JSON', False))
    json_path = data_cfg.get('TRAIN_JSON_PATH', None)
    if use_json and json_path and os.path.isfile(json_path):
        train_dataset = IndexedCropPairedDataset(
            json_path=json_path,
            haze_dir=data_cfg['TRAIN_HAZE_DIR'],
            clean_dir=data_cfg['TRAIN_CLEAN_DIR'],
            patch_size=patch_size,
            is_train=True,
            strong_aug=strong_aug,
        )
        train_dataset = _maybe_subsample_train_dataset(train_dataset, params)
        base_count = len(train_dataset)
        effective_count = len(train_dataset)
        print(f"[*] Using JSON patch index: {json_path} | patches={effective_count}")
    else:
        train_dataset = PatchFolderPairedDataset(
            haze_dir=data_cfg['TRAIN_HAZE_DIR'],
            clean_dir=data_cfg['TRAIN_CLEAN_DIR'],
            patch_size=patch_size,
            is_train=True,
            strong_aug=strong_aug,
            train_repeat_factor=train_repeat_factor,
        )
        train_dataset = _maybe_subsample_train_dataset(train_dataset, params)
        base_count = len(train_dataset.img_names)
        effective_count = len(train_dataset)
        print(f"[*] Training sample count | base={base_count} | repeat_factor={train_repeat_factor} | effective={effective_count}")

    if _is_dist_ready():
        sampler = DistributedSampler(train_dataset, shuffle=True)
        shuffle = False
    else:
        sampler = None
        shuffle = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(params['OPTIM']['BATCH_SIZE']),
        sampler=sampler,
        shuffle=shuffle,
        num_workers=num_workers,
        worker_init_fn=worker_init_fn,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(num_workers > 0),
    )

    val_loader = None
    if 'VAL_HAZE_DIR' in data_cfg and 'VAL_CLEAN_DIR' in data_cfg:
        val_dataset = FullImageValDataset(
            haze_dir=data_cfg['VAL_HAZE_DIR'],
            clean_dir=data_cfg['VAL_CLEAN_DIR'],
            max_size=int(data_cfg.get('VAL_MAX_SIZE', 1024)),
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=val_num_workers if val_num_workers > 0 else 0,
            pin_memory=True,
            drop_last=False,
        )

    return train_loader, val_loader
