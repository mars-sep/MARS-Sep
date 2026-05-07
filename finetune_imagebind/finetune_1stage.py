# -*- coding: utf-8 -*-
"""
ImageBind Single-Stage Mixed-Modality Fine-tuning
All modalities (Audio, Text, Video) are mixed and trained in a single stage
to validate the effectiveness of the multi-stage strategy.
"""

from dataclasses import dataclass
from typing import Optional, Dict, Tuple
from tqdm import tqdm
import math
import pandas as pd
from pathlib import Path
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from imagebind import data as imagebind_data
from imagebind.models.imagebind_model import ImageBindModel, ModalityType

# DDP and other utilities from your original code are assumed to be available
from ddp_utils import *

# ==============================================================================
# Model Definition and Utilities (Unchanged from original code)
# ProjectionHead, ImageBindFineTune, loss functions, PairIndex, etc.
# These components are reusable for the single-stage approach.
# ==============================================================================

class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 0, norm=True):
        super().__init__()
        if hidden > 0:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, out_dim),
            )
        else:
            self.net = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim) if norm else nn.Identity()

    def forward(self, x):
        x = self.net(x)
        return F.normalize(self.norm(x), dim=-1)

class ImageBindFineTune(ImageBindModel):
    def __init__(self,
                 use_shared_temperature: bool = True,
                 shared_temp_init: float = 1/0.07,
                 **kwargs):
        super().__init__(**kwargs)
        self.use_shared_temperature = use_shared_temperature
        if use_shared_temperature:
            self.logit_scale = nn.Parameter(torch.tensor(math.log(shared_temp_init), dtype=torch.float32))

    @torch.no_grad()
    def _maybe_reduce_list(self, x: torch.Tensor) -> (torch.Tensor, bool, tuple):
        reduce_list = (x.ndim >= 5)
        shape_info = None
        if reduce_list:
            B, S = x.shape[:2]
            x = x.reshape(B * S, *x.shape[2:])
            shape_info = (B, S)
        return x, reduce_list, shape_info

    def _encode_single(self, modality_key, x: torch.Tensor) -> torch.Tensor:
        x, reduce_list, shape_info = self._maybe_reduce_list(x)
        mval = self.modality_preprocessors[modality_key](**{modality_key: x})
        trunk_inputs = mval["trunk"]
        head_inputs = mval["head"]
        feats = self.modality_trunks[modality_key](**trunk_inputs)
        feats = self.modality_heads[modality_key](feats, **head_inputs)
        emb = self.modality_postprocessors[modality_key](feats)
        if reduce_list:
            B, S = shape_info
            emb = emb.reshape(B, S, -1).mean(dim=1)
        return emb

    def encode(self, modality_key, x: torch.Tensor) -> torch.Tensor:
        return self._encode_single(modality_key, x)

    def encode_audio(self, audio: torch.Tensor) -> torch.Tensor:
        return self.encode(ModalityType.AUDIO, audio)

    def encode_text(self, text_tokens: torch.Tensor) -> torch.Tensor:
        return self.encode(ModalityType.TEXT, text_tokens)

    def encode_video(self, video_tensor: torch.Tensor) -> torch.Tensor:
        return self.encode(ModalityType.VISION, video_tensor)

    @staticmethod
    def set_freeze(m: nn.Module, freeze: bool = True):
        for p in m.parameters():
            p.requires_grad = not freeze

    def pairwise_logits(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a = F.normalize(a, dim=-1)
        b = F.normalize(b, dim=-1)
        logits = a @ b.t()
        if self.use_shared_temperature:
            temp = self.logit_scale.exp().clamp(1e-3, 100)
            logits = logits * temp
        return logits

# Loss functions remain the same
def info_nce(a: torch.Tensor, b: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    temp = logit_scale.exp().clamp(1e-3, 100)
    logits_ab = a @ b.t() * temp
    logits_ba = b @ a.t() * temp
    labels = torch.arange(a.size(0), device=a.device)
    loss_ab = F.cross_entropy(logits_ab, labels)
    loss_ba = F.cross_entropy(logits_ba, labels)
    return 0.5 * (loss_ab + loss_ba)

def triplet_loss(a, p, n, margin=0.2):
    d_ap = 1 - F.cosine_similarity(a, p)
    d_an = 1 - F.cosine_similarity(a, n)
    return F.relu(d_ap - d_an + margin).mean()

# Data Indexing and Frame Loading utilities remain the same
class PairIndex:
    def __init__(self, root_dir, frames_dirname="frames"):
        self.root = Path(root_dir)
        self.frames_root = self.root / frames_dirname
        csv_path = self.root / "finetune_vgg" / "train.csv"
        if not csv_path.exists():
            raise ValueError(f"Metadata CSV not found: {csv_path}")
        meta = pd.read_csv(csv_path, header=None)
        meta = meta.rename(columns={0: "audio_path", meta.columns[-1]: "label"})
        meta["audio_path"] = meta["audio_path"].astype(str)
        meta["youtube_id"] = meta["audio_path"].apply(lambda p: Path(p).stem)
        self.metadata = meta
        label_to_rows = {}
        for _, row in meta.iterrows():
            label_to_rows.setdefault(row["label"], []).append(row)
        self.label_to_rows = label_to_rows
        self.all_labels = list(label_to_rows.keys())
        valid = []
        for _, row in meta.iterrows():
            a_path = Path(row["audio_path"])
            yid = str(row["youtube_id"])
            fdir = self.frames_dir(yid)
            if a_path.exists() and fdir.exists() and any(fdir.glob("*.jpg")):
                valid.append({"youtube_id": yid, "audio_path": str(a_path), "label": row["label"]})
        if not valid:
            raise RuntimeError("No valid samples found.")
        self.samples = valid
        self.id_to_label = {s["youtube_id"]: s["label"] for s in valid}
        self.id_to_audio = {s["youtube_id"]: s["audio_path"] for s in valid}
        self.audio_ids = [s["youtube_id"] for s in valid]

    def frames_dir(self, youtube_id: str) -> Path:
        return self.frames_root / str(youtube_id)

    def _has_frames(self, youtube_id: str) -> bool:
        d = self.frames_dir(youtube_id)
        return d.exists() and any(d.glob("*.jpg"))

    def pick_same_label_other(self, label: str, exclude_id: str):
        rows = self.label_to_rows.get(label, [])
        cand_ids = [str(Path(r["audio_path"]).stem) for r in rows if str(Path(r["audio_path"]).stem) != str(exclude_id)]
        random.shuffle(cand_ids)
        for cid in cand_ids:
            if cid in self.id_to_audio and self._has_frames(cid):
                return cid, self.id_to_audio[cid]
        return None, None

    def pick_diff_label_and_id(self, cur_label: str):
        other_labels = [l for l in self.all_labels if l != cur_label]
        random.shuffle(other_labels)
        for lab in other_labels:
            rows = self.label_to_rows.get(lab, [])
            cids = [str(Path(r["audio_path"]).stem) for r in rows]
            random.shuffle(cids)
            for cid in cids:
                if cid in self.id_to_audio and self._has_frames(cid):
                    return lab, cid, self.id_to_audio[cid]
        return None, None, None

def _gather_frame_paths(frames_dir: str | Path, target_frames: int) -> list[str]:
    frames_dir = Path(frames_dir)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = sorted([p for p in frames_dir.glob("*") if p.suffix.lower() in exts])
    if len(files) == 0:
        return []
    if len(files) >= target_frames:
        idxs = torch.linspace(0, len(files) - 1, steps=target_frames).long().tolist()
    else:
        reps = (target_frames + len(files) - 1) // len(files)
        idxs = (list(range(len(files))) * reps)[:target_frames]
    return [str(files[i]) for i in idxs]


# ==============================================================================
# NEW: Unified Dataset and Collate Function for Single-Stage Training
# ==============================================================================

class MixedModalityDataset(Dataset):
    """
    A unified dataset that prepares data for all contrastive tasks simultaneously:
    1. Audio-Text (positive pair)
    2. Audio-Audio (anchor, positive, negative)
    3. Audio-Video (anchor, positive, negative)
    """
    def __init__(self, root_dir, num_samples=-1, shuffle=True, use_label_text=True, video_sample_frames=8):
        self.index = PairIndex(root_dir)
        self.video_sample_frames = video_sample_frames
        self.use_label_text = use_label_text

        ids = list(self.index.audio_ids)
        if shuffle:
            random.shuffle(ids)
        self.ids = ids[:num_samples] if num_samples > 0 else ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        yid = self.ids[idx]
        label = self.index.id_to_label[yid]
        anchor_audio_path = self.index.id_to_audio[yid]

        # --- Task 1: Audio-Text data ---
        text = label if self.use_label_text else " " # Use label as text

        # --- Task 2: Audio-Audio data (positive and negative audio) ---
        pos_a_id, pos_a_path = self.index.pick_same_label_other(label, yid)
        if pos_a_id is None:  # Fallback: use anchor itself as positive
            pos_a_path = anchor_audio_path

        _, neg_a_id, neg_a_path = self.index.pick_diff_label_and_id(label)
        if neg_a_id is None: # Fallback: use anchor as negative
            neg_a_path = anchor_audio_path

        # --- Task 3: Audio-Video data (positive and negative video frames) ---
        pos_v_dir = self.index.frames_dir(yid)
        if not (pos_v_dir.exists() and any(pos_v_dir.glob("*.jpg"))):
            # Fallback: find another sample with the same label
            pos_v_id_fallback, _ = self.index.pick_same_label_other(label, yid)
            if pos_v_id_fallback:
                pos_v_dir = self.index.frames_dir(pos_v_id_fallback)

        _, neg_v_id, _ = self.index.pick_diff_label_and_id(label)
        neg_v_dir = self.index.frames_dir(neg_v_id) if neg_v_id else pos_v_dir

        return {
            # Anchor
            "audio_path": anchor_audio_path,
            # Text data
            "text": text,
            # Audio contrastive data
            "a_pos_path": pos_a_path,
            "a_neg_path": neg_a_path,
            # Video contrastive data
            "v_pos_dir": str(pos_v_dir),
            "v_neg_dir": str(neg_v_dir),
        }

def collate_mixed(batch, device, video_sample_frames: int = 8):
    """
    Unified collate function to process the mixed-modality batch.
    """
    # 1. Audio Data
    anchor_audio = imagebind_data.load_and_transform_audio_data([b["audio_path"] for b in batch], "cpu")
    pos_audio = imagebind_data.load_and_transform_audio_data([b["a_pos_path"] for b in batch], "cpu")
    neg_audio = imagebind_data.load_and_transform_audio_data([b["a_neg_path"] for b in batch], "cpu")

    # 2. Text Data
    texts = [b["text"] for b in batch]
    text_tokens = imagebind_data.load_and_transform_text(texts, "cpu")

    # 3. Video Data (Frames)
    v_pos_clips, v_neg_clips = [], []
    for b in batch:
        # Positive video frames
        pos_paths = _gather_frame_paths(b["v_pos_dir"], video_sample_frames)
        pos_clip = torch.zeros(video_sample_frames, 3, 224, 224, dtype=torch.float32)
        if pos_paths:
            pos_imgs = imagebind_data.load_and_transform_vision_data(pos_paths, "cpu")
            if isinstance(pos_imgs, (list, tuple)): pos_imgs = torch.stack(pos_imgs, dim=0)
            pos_clip = pos_imgs.contiguous()
        
        # Negative video frames
        neg_paths = _gather_frame_paths(b["v_neg_dir"], video_sample_frames)
        neg_clip = torch.zeros(video_sample_frames, 3, 224, 224, dtype=torch.float32)
        if neg_paths:
            neg_imgs = imagebind_data.load_and_transform_vision_data(neg_paths, "cpu")
            if isinstance(neg_imgs, (list, tuple)): neg_imgs = torch.stack(neg_imgs, dim=0)
            neg_clip = neg_imgs.contiguous()

        v_pos_clips.append(pos_clip)
        v_neg_clips.append(neg_clip)

    v_pos = torch.stack(v_pos_clips, dim=0)
    v_neg = torch.stack(v_neg_clips, dim=0)

    return {
        "audio": anchor_audio,
        "text": text_tokens,
        "audio_pos": pos_audio,
        "audio_neg": neg_audio,
        "video_pos": v_pos,
        "video_neg": v_neg,
    }


# ==============================================================================
# NEW: Unified Training Loop for Single-Stage Training
# ==============================================================================

@dataclass
class TrainConfig:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    lr: float = 3e-4
    epochs: int = 10
    batch_size: int = 64
    grad_clip: float = 1.0
    # Loss weights
    w_a_t: float = 1.0  # Audio-Text
    w_a_a: float = 1.0  # Audio-Audio
    w_a_v: float = 1.0  # Audio-Video

def optimizer_for(model: ImageBindFineTune, lr=3e-4):
    m = unwrap_ddp(model)
    params = []
    # Collect all trainable parameters (projection heads and temperature)
    for head in [m.modality_heads[ModalityType.AUDIO], m.modality_heads[ModalityType.TEXT], m.modality_heads[ModalityType.VISION]]:
        params += list(head.parameters())
    if hasattr(m, "logit_scale"):
        params += [m.logit_scale]
    return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=1e-4)

def train_single_stage(model, loader, cfg: TrainConfig, local_device: torch.device, saver):
    if isinstance(loader.sampler, DistributedSampler):
        loader.sampler.set_epoch(0)

    model_unwrapped = unwrap_ddp(model)

    # Freeze all encoders, only train projection heads and logit_scale
    for modality in [ModalityType.AUDIO, ModalityType.TEXT, ModalityType.VISION]:
        ImageBindFineTune.set_freeze(model_unwrapped.modality_preprocessors[modality], True)
        ImageBindFineTune.set_freeze(model_unwrapped.modality_trunks[modality], True)
        ImageBindFineTune.set_freeze(model_unwrapped.modality_heads[modality], False)
        
    if hasattr(model_unwrapped, "logit_scale"):
        model_unwrapped.logit_scale.requires_grad = True

    opt = optimizer_for(model, cfg.lr)
    model.train()

    if is_main_process():
        print("Starting single-stage mixed-modality training!")

    for ep in range(cfg.epochs):
        if isinstance(loader.sampler, DistributedSampler):
            loader.sampler.set_epoch(ep)
        
        running_loss = 0.0
        n_batches = 0

        pbar = tqdm(loader, disable=not is_main_process(), desc=f"Epoch {ep+1}/{cfg.epochs}")
        for batch in pbar:
            # Move data to the correct device
            audio_anchor = batch["audio"].to(local_device, non_blocking=True)
            text = batch["text"].to(local_device, non_blocking=True)
            audio_pos = batch["audio_pos"].to(local_device, non_blocking=True)
            audio_neg = batch["audio_neg"].to(local_device, non_blocking=True)
            video_pos = batch["video_pos"].to(local_device, non_blocking=True)
            video_neg = batch["video_neg"].to(local_device, non_blocking=True)

            # --- Encode all modalities ---
            z_a_anchor = model_unwrapped.encode_audio(audio_anchor)
            z_t = model_unwrapped.encode_text(text)
            z_a_pos = model_unwrapped.encode_audio(audio_pos)
            z_a_neg = model_unwrapped.encode_audio(audio_neg)
            z_v_pos = model_unwrapped.encode_video(video_pos)
            z_v_neg = model_unwrapped.encode_video(video_neg)

            # --- Calculate losses for all tasks ---
            # 1. Audio-Text Loss
            loss_at = info_nce(z_a_anchor, z_t, model_unwrapped.logit_scale)

            # 2. Audio-Audio Loss (Contrastive + Triplet)
            loss_aa_con = info_nce(z_a_anchor, z_a_pos, model_unwrapped.logit_scale)
            loss_aa_tri = triplet_loss(z_a_anchor, z_a_pos, z_a_neg, margin=0.2)
            loss_aa = loss_aa_con + 0.5 * loss_aa_tri

            # 3. Audio-Video Loss (Contrastive + Triplet)
            loss_av_con = info_nce(z_a_anchor, z_v_pos, model_unwrapped.logit_scale)
            loss_av_tri = triplet_loss(z_a_anchor, z_v_pos, z_v_neg, margin=0.2)
            loss_av = loss_av_con + 0.5 * loss_av_tri

            # --- Combine losses with weights ---
            total_loss = (cfg.w_a_t * loss_at +
                          cfg.w_a_a * loss_aa +
                          cfg.w_a_v * loss_av)

            # --- Backpropagation ---
            opt.zero_grad(set_to_none=True)
            total_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

            running_loss += total_loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{total_loss.item():.4f}")

        epoch_loss = running_loss / max(n_batches, 1)
        if is_main_process():
            print(f"Epoch {ep+1}/{cfg.epochs} finished. Mean Loss: {epoch_loss:.4f}")
            saver.update(model, epoch_loss, tag=f"Epoch_{ep+1}")

    release_cuda_cache("after_training", local_device)

# ==============================================================================
# MODIFIED Main Execution Block
# ==============================================================================

root_dir = '/data/home/jzn/workspace/zzh/datasets/VGGSOUND'
save_path = '/data/home/jzn/workspace/zzh/models/Imagebind/1_stage/best_model.pt'

def main():
    torch.manual_seed(42)
    rank, world_size, local_rank = setup_ddp()
    local_device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    
    # Model instantiation is the same
    model = ImageBindFineTune(
        use_shared_temperature=True,
        vision_embed_dim=1280, vision_num_blocks=32, vision_num_heads=16,
        text_embed_dim=1024, text_num_blocks=24, text_num_heads=16,
        out_embed_dim=1024, audio_drop_path=0.1, imu_drop_path=0.7,
    ).to(local_device)

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    # --- Create the single, unified dataset and dataloader ---
    video_frames = 8
    dataset = MixedModalityDataset(root_dir=root_dir, num_samples=10000, shuffle=True, video_sample_frames=video_frames)
    
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    
    loader = DataLoader(
        dataset,
        batch_size=8,  # Adjust batch size based on your GPU memory
        shuffle=(sampler is None),
        drop_last=True,
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
        collate_fn=lambda b: collate_mixed(b, "cpu", video_sample_frames=video_frames)
    )

    if is_main_process():
        print("Unified dataloader ready.")

    # --- Setup a single saver and config for the training run ---
    save_dir = str(Path(save_path).parent)
    saver = BestSaver(save_dir=save_dir, filename_best="best_model_1_stage.pt")

    cfg = TrainConfig(
        lr=3e-4, 
        epochs=10, 
        batch_size=8,
        w_a_t=1.0,  # Example weights, you can tune these
        w_a_a=1.0,
        w_a_v=1.2
    )

    # --- Run the single-stage training ---
    train_single_stage(model, loader, cfg, local_device, saver)

    if is_main_process():
        saver.save_final(filename="final_model_1_stage.pt")
        print("Training finished.")

    cleanup_ddp()

if __name__ == "__main__":
    main()