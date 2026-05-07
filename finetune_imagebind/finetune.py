# -*- coding: utf-8 -*-
"""
ImageBind Progressive Fine-tuning (Audio-centric) – Minimal PyTorch Skeleton
Stages:
  S1: Audio–Text contrastive alignment
  S2: Audio–Audio discrimination + robustness
  S3: Audio–Video bridging with temporal alignment
  S4 (optional): Embedding-guided separation (mask head + SI-SDR + PIT)
"""

from dataclasses import dataclass
from typing import Optional, Dict, Tuple
from tqdm import tqdm
import argparse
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

from ddp_utils import *

def parse_args():
    parser = argparse.ArgumentParser(description="ImageBind Fine-tuning")
    parser.add_argument("--root_dir", type=str, required=True, help="Root directory of the dataset")
    parser.add_argument("--model_path", type=str, default=None, help="Path to pretrained ImageBind model checkpoint")
    # parser.add_argument("--save_path", type=str, default=None, help="Path to save fine-tuned model checkpoints")
    parser.add_argument("--save_dir", type=str, required=True, help="Directory to save fine-tuned model checkpoints")
    return parser.parse_args()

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


def freeze(module: nn.Module):
    for p in module.parameters():
        p.requires_grad = False


def unfreeze(module: nn.Module):
    for p in module.parameters():
        p.requires_grad = True

class ImageBindFineTune(ImageBindModel):
    """
    A thin fine-tuning wrapper on top of ImageBindModel.
    - Reuses parent's modality_preprocessors/trunks/heads/postprocessors
    - Adds single-modality encode helpers and optional shared InfoNCE temperature
    """
    def __init__(self,
                 use_shared_temperature: bool = True,
                 shared_temp_init: float = 1/0.07,
                 **kwargs):
        """
        Args:
            use_shared_temperature: if True, use a single learnable temperature
                                    for InfoNCE across modalities; otherwise rely
                                    on per-modality scaling inside postprocessors.
            shared_temp_init: initial value for shared temperature (before log)
            **kwargs: pass-through to ImageBindModel super().__init__(**kwargs)
        """
        super().__init__(**kwargs)

        self.use_shared_temperature = use_shared_temperature
        if use_shared_temperature:
            self.logit_scale = nn.Parameter(torch.tensor(math.log(shared_temp_init), dtype=torch.float32))
            
        # enc：等价于“编码器” => preprocessor + trunk（不含 head）
        self.audio_enc = nn.ModuleList([
            self.modality_preprocessors[ModalityType.AUDIO],
            self.modality_trunks[ModalityType.AUDIO],
        ])
        self.text_enc = nn.ModuleList([
            self.modality_preprocessors[ModalityType.TEXT],
            self.modality_trunks[ModalityType.TEXT],
        ])
        # 视觉这边按你的用法，如果是视频帧输入，也走 VISION 分支
        self.video_enc = nn.ModuleList([
            self.modality_preprocessors[ModalityType.VISION],
            self.modality_trunks[ModalityType.VISION],
        ])

        # proj：等价于 projection head（原 SimpleImageBind 的 *proj）
        self.audio_proj = self.modality_heads[ModalityType.AUDIO]
        self.text_proj  = self.modality_heads[ModalityType.TEXT]
        self.vid_proj   = self.modality_heads[ModalityType.VISION]

        # 可选：暴露 postprocessor（Normalize/温度缩放等）
        self.audio_post = self.modality_postprocessors[ModalityType.AUDIO]
        self.text_post  = self.modality_postprocessors[ModalityType.TEXT]
        self.vid_post   = self.modality_postprocessors[ModalityType.VISION]

    # ---------- low-level helpers ----------

    @torch.no_grad()
    def _maybe_reduce_list(self, x: torch.Tensor) -> (torch.Tensor, bool, tuple):
        """
        与父类 forward 的 reduce_list 逻辑保持一致：
        Audio/Video 可能带有 'clips' 维度，需在 trunk/head 前展平，完成后再还原并平均。
        """
        reduce_list = (x.ndim >= 5)  # 例如 [B, S, ...]
        shape_info = None
        if reduce_list:
            B, S = x.shape[:2]
            x = x.reshape(B * S, *x.shape[2:])
            shape_info = (B, S)
        return x, reduce_list, shape_info

    def _encode_single(self, modality_key, x: torch.Tensor) -> torch.Tensor:
        """
        单模态编码路径：preprocessor -> trunk -> head -> postprocessor
        返回 postprocessor 后的向量（父类已经 Normalize/LogitScaling 过，取决于配置）
        """
        # 1) reduce-list 处理
        x, reduce_list, shape_info = self._maybe_reduce_list(x)

        # 2) preprocessor
        # 传参形式与父类 forward 保持一致：**{modality_key: x}
        mval = self.modality_preprocessors[modality_key](**{modality_key: x})

        # 3) trunk
        trunk_inputs = mval["trunk"]
        head_inputs  = mval["head"]
        feats = self.modality_trunks[modality_key](**trunk_inputs)

        # 4) head
        feats = self.modality_heads[modality_key](feats, **head_inputs)

        # 5) postprocessor（Normalize / Learnable scaling 等）
        emb = self.modality_postprocessors[modality_key](feats)  # [B, D] or [B*S, D]

        # 6) 还原 / 平均 clips
        if reduce_list:
            B, S = shape_info
            emb = emb.reshape(B, S, -1).mean(dim=1)

        return emb

    # ---------- public single-modality encoders ----------

    def encode(self, modality_key, x: torch.Tensor) -> torch.Tensor:
        return self._encode_single(modality_key, x)

    def encode_audio(self, audio: torch.Tensor) -> torch.Tensor:
        return self.encode(ModalityType.AUDIO, audio)

    def encode_text(self, text_tokens: torch.Tensor) -> torch.Tensor:
        return self.encode(ModalityType.TEXT, text_tokens)

    def encode_video(self, video_tensor: torch.Tensor) -> torch.Tensor:
        # 这里的 VISION 通常用于图像或视频（父类 RGBDTPreprocessor 已支持视频帧）
        return self.encode(ModalityType.VISION, video_tensor)
    
    @staticmethod
    def set_freeze(m: nn.Module, freeze: bool = True):
        for p in m.parameters():
            p.requires_grad = not freeze

    def freeze_audio_encoder(self, freeze: bool = True):
        self.set_freeze(self.modality_preprocessors[ModalityType.AUDIO], freeze)
        self.set_freeze(self.modality_trunks[ModalityType.AUDIO], freeze)

    def freeze_text_encoder(self, freeze: bool = True):
        self.set_freeze(self.modality_preprocessors[ModalityType.TEXT], freeze)
        self.set_freeze(self.modality_trunks[ModalityType.TEXT], freeze)

    def freeze_vision_encoder(self, freeze: bool = True):
        self.set_freeze(self.modality_preprocessors[ModalityType.VISION], freeze)
        self.set_freeze(self.modality_trunks[ModalityType.VISION], freeze)

    # ---------- InfoNCE utilities ----------

    def pairwise_logits(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """
        生成 a vs b 的相似度矩阵。
        若使用 shared temperature，则 logits = a @ b^T * exp(logit_scale)
        否则，postprocessor 内部已做 Normalize/Scaling，你可以直接用点积。
        """
        a = F.normalize(a, dim=-1)
        b = F.normalize(b, dim=-1)
        logits = a @ b.t()
        if self.use_shared_temperature:
            temp = self.logit_scale.exp().clamp(1e-3, 100)
            logits = logits * temp
        return logits

    def info_nce(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        labels = torch.arange(a.size(0), device=a.device)
        logits_ab = self.pairwise_logits(a, b)
        logits_ba = self.pairwise_logits(b, a)
        loss = 0.5 * (F.cross_entropy(logits_ab, labels) +
                      F.cross_entropy(logits_ba, labels))
        return loss
    
    def freeze_all_postprocessors(self, freeze: bool = True):
        for k, module in self.modality_postprocessors.items():
            for p in module.parameters():
                p.requires_grad = not freeze

# -----------------------------
# Losses: InfoNCE (NT-Xent), triplet, consistency
# -----------------------------

def info_nce(a: torch.Tensor, b: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    """Symmetric InfoNCE with learnable temperature."""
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

def consistency_loss(z1, z2):
    return F.mse_loss(z1, z2)

# -----------------------------
# Optional Stage-4: SI-SDR & PIT
# -----------------------------

def si_sdr(est, ref, eps=1e-8):
    """Scale-invariant SDR (higher is better) -> we minimize -SI-SDR."""
    ref_energy = (ref ** 2).sum(dim=-1, keepdim=True) + eps
    proj = ( (est * ref).sum(dim=-1, keepdim=True) / ref_energy ) * ref
    e_noise = est - proj
    ratio = (proj ** 2).sum(dim=-1) / ((e_noise ** 2).sum(dim=-1) + eps)
    return 10 * torch.log10(ratio + eps)

def pit_min_loss(est_sources, ref_sources):
    """
    est_sources: [B, S, T], ref_sources: [B, S, T]  (S sources)
    returns: negative SI-SDR with best permutation (minimization)
    """
    B, S, T = est_sources.shape
    perms = list(torch.permute(torch.eye(S), (1,0)).long().argmax(-1))  # dummy, we'll brute force below
    # Brute-force all permutations for small S
    import itertools
    all_perms = list(itertools.permutations(range(S)))
    best = None
    for p in all_perms:
        # stack according to permutation
        ref = ref_sources[:, torch.tensor(p, device=ref_sources.device), :]
        sdr = si_sdr(est_sources, ref).mean(dim=(1,0))  # average over sources and batch
        loss = -sdr.mean()
        if best is None or loss < best:
            best = loss
    return best

# ----------------------------
# 共享的索引/元数据构建
# ----------------------------
from pathlib import Path
import random
import pandas as pd

class PairIndex:
    """
    读取 CSV（无表头），第1列为音频绝对路径，最后1列为标签；
    根据音频路径的 stem 作为 youtube_id，用于 frames/{youtube_id} 匹配。
    目录结构：
      root/
        ├─ frames/{youtube_id}/*.jpg
        └─ finetune_vgg/train.csv
    """
    def __init__(self, root_dir, frames_dirname="frames"):
        self.root = Path(root_dir)
        self.frames_root = self.root / frames_dirname

        csv_path = self.root / "finetune_vgg" / "train.csv"
        if not csv_path.exists():
            raise ValueError(f"Metadata CSV not found: {csv_path}")

        # 假设列：audio_path, frame, length, label（只有第1列与最后1列可靠）
        meta = pd.read_csv(csv_path, header=None)
        if meta.shape[1] < 2:
            raise ValueError("CSV must have at least 2 columns: audio_path and label")

        # 约定：第 0 列 = audio_path，第 -1 列 = label
        meta = meta.rename(columns={0: "audio_path", meta.columns[-1]: "label"})
        meta["audio_path"] = meta["audio_path"].astype(str)
        meta["youtube_id"] = meta["audio_path"].apply(lambda p: Path(p).stem)
        self.metadata = meta

        # label -> rows（包含 audio_path & youtube_id）
        label_to_rows = {}
        for _, row in meta.iterrows():
            lab = row["label"]
            label_to_rows.setdefault(lab, []).append(row)
        self.label_to_rows = label_to_rows
        self.all_labels = list(label_to_rows.keys())

        # 只保留：音频文件存在 且 frames/{yid}/*.jpg 存在
        valid = []
        for _, row in meta.iterrows():
            a_path = Path(row["audio_path"])
            yid = str(row["youtube_id"])
            fdir = self.frames_dir(yid)
            print("a_path: {}, yid: {}, fdir: {}".format(a_path, yid, fdir))
            if a_path.exists() and fdir.exists() and any(fdir.glob("*.jpg")):
                valid.append({"youtube_id": yid,
                              "audio_path": str(a_path),
                              "label": row["label"]})

        if not valid:
            raise RuntimeError("No valid samples: check audio paths in CSV and frames/{youtube_id}/*.jpg")

        # 主索引
        self.samples = valid
        # 快速映射
        self.id_to_label = {s["youtube_id"]: s["label"] for s in valid}
        self.id_to_audio = {s["youtube_id"]: s["audio_path"] for s in valid}
        self.audio_ids = [s["youtube_id"] for s in valid]

    # ---------- 路径 ----------
    def frames_dir(self, youtube_id: str) -> Path:
        return self.frames_root / str(youtube_id)

    # ---------- 条件 ----------
    def _has_frames(self, youtube_id: str) -> bool:
        d = self.frames_dir(youtube_id)
        return d.exists() and any(d.glob("*.jpg"))

    # ---------- 采样 ----------
    def pick_same_label_other(self, label: str, exclude_id: str):
        """
        返回 (youtube_id, audio_path)；需有帧目录。
        """
        rows = self.label_to_rows.get(label, [])
        cand_ids = [str(Path(r["audio_path"]).stem) for r in rows if str(Path(r["audio_path"]).stem) != str(exclude_id)]
        random.shuffle(cand_ids)
        for cid in cand_ids:
            if cid in self.id_to_audio and self._has_frames(cid):
                return cid, self.id_to_audio[cid]
        return None, None

    def pick_diff_label_and_id(self, cur_label: str):
        """
        返回 (label, youtube_id, audio_path)；需有帧目录。
        """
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

# ========== 工具：从 frames/{yid}/*.jpg 采样到 [3, F, 224, 224] ==========
def _load_frames_jpg_dir(frames_dir: Path, target_frames: int = 8) -> torch.Tensor:
    files = sorted(frames_dir.glob("*.jpg"))
    if not files:
        return torch.zeros(3, target_frames, 224, 224, dtype=torch.float32)

    if len(files) >= target_frames:
        idxs = torch.linspace(0, len(files)-1, steps=target_frames).long().tolist()
    else:
        reps = (target_frames + len(files) - 1) // len(files)
        idxs = (list(range(len(files))) * reps)[:target_frames]

    frames = []
    for i in idxs:
        arr = np.load(files[i])
        t = torch.from_numpy(arr)
        if t.dim() == 3:
            if t.shape[0] in (1, 3):     # CHW
                pass
            elif t.shape[-1] in (1, 3):  # HWC -> CHW
                t = t.permute(2, 0, 1).contiguous()
            else:
                raise ValueError(f"Bad frame shape {t.shape} in {files[i]}")
        elif t.dim() == 2:  # HW
            t = t.unsqueeze(0)
        else:
            raise ValueError(f"Unsupported frame dims {t.dim()} in {files[i]}")

        if t.shape[0] == 1:
            t = t.repeat(3, 1, 1)
        elif t.shape[0] != 3:
            raise ValueError(f"Channels must be 1 or 3, got {t.shape[0]}")
        t = t.float()
        if t.max() > 1.0:
            t = t / 255.0
        t = TF.resize(t, [224, 224])
        frames.append(t)

    clip = torch.stack(frames, dim=0).permute(1, 0, 2, 3).contiguous()  # [3, F, 224, 224]
    return clip

# ========== Stage-1: Audio–Text ==========
class ATDataset(Dataset):
    def __init__(self, root_dir, num_samples=1000, shuffle=True, use_label_text=True):
        self.index = PairIndex(root_dir)
        ids = list(self.index.audio_ids)
        if shuffle:
            random.shuffle(ids)
        self.ids = ids[:num_samples] if num_samples > 0 else ids
        self.use_label_text = use_label_text

    def __len__(self): return len(self.ids)

    def __getitem__(self, idx):
        yid = self.ids[idx]
        audio_path = self.index.id_to_audio[yid]
        label = self.index.id_to_label[yid]
        text = label if self.use_label_text else label
        return {"audio_path": audio_path, "text": text}

def collate_at(batch, device):
    audio_paths = [b["audio_path"] for b in batch]
    texts       = [b["text"]       for b in batch]
    audio = imagebind_data.load_and_transform_audio_data(audio_paths, "cpu")
    text  = imagebind_data.load_and_transform_text(texts, "cpu")
    return {"audio": audio, "text": text}
    # return {"audio": audio.to(device), "text": text.to(device)}

# ========== Stage-2: Audio–Audio ==========
class AADataset(Dataset):
    def __init__(self, root_dir, num_samples=1000, shuffle=True):
        self.index = PairIndex(root_dir)
        ids = list(self.index.audio_ids)
        if shuffle:
            random.shuffle(ids)
        self.ids = ids[:num_samples] if num_samples > 0 else ids

    def __len__(self): return len(self.ids)

    def __getitem__(self, idx):
        yid = self.ids[idx]
        lab = self.index.id_to_label[yid]
        a1_path = self.index.id_to_audio[yid]

        # 正样本：同标签不同 id（需有帧）
        pos_id, pos_audio = self.index.pick_same_label_other(lab, yid)
        if pos_id is None:   # 退化：同一个
            pos_id, pos_audio = yid, a1_path

        # 负样本：不同标签 id（需有帧）
        _, neg_id, neg_audio = self.index.pick_diff_label_and_id(lab)
        if neg_id is None:
            neg_id, neg_audio = yid, a1_path

        return {"a1_path": a1_path, "a2_pos_path": pos_audio, "a_neg_path": neg_audio}

def collate_aa(batch, device):
    a1 = imagebind_data.load_and_transform_audio_data([b["a1_path"] for b in batch], "cpu")
    a2 = imagebind_data.load_and_transform_audio_data([b["a2_pos_path"] for b in batch], "cpu")
    an = imagebind_data.load_and_transform_audio_data([b["a_neg_path"] for b in batch], "cpu")
    return {"a1": a1, "a2_pos": a2, "a_neg": an}

def _load_frames_npy_dir(frames_dir: Path, target_frames: int = 8) -> torch.Tensor:
    files = sorted(frames_dir.glob("*.npy"))
    if not files:
        return torch.zeros(3, target_frames, 224, 224, dtype=torch.float32)
    if len(files) >= target_frames:
        idxs = torch.linspace(0, len(files)-1, steps=target_frames).long().tolist()
    else:
        reps = (target_frames + len(files) - 1) // len(files)
        idxs = (list(range(len(files))) * reps)[:target_frames]

    frames = []
    for i in idxs:
        t = torch.from_numpy(np.load(files[i]))
        if t.dim() == 3:
            if t.shape[0] in (1, 3):   # CHW
                pass
            elif t.shape[-1] in (1, 3):  # HWC -> CHW
                t = t.permute(2, 0, 1).contiguous()
            else:
                raise ValueError(f"Bad frame shape {t.shape} in {files[i]}")
        elif t.dim() == 2:
            t = t.unsqueeze(0)
        else:
            raise ValueError(f"Unsupported dims {t.dim()} in {files[i]}")
        if t.shape[0] == 1:
            t = t.repeat(3, 1, 1)
        elif t.shape[0] != 3:
            raise ValueError(f"Channels must be 1 or 3, got {t.shape[0]}")
        t = t.float()
        if t.max() > 1.0:
            t = t / 255.0
        t = TF.resize(t, [224, 224])
        frames.append(t)
    return torch.stack(frames, dim=0).permute(1, 0, 2, 3).contiguous()  # [3,F,224,224]

# ========== Stage-3: Audio–Video（帧采样） ==========
class AVDataset(Dataset):
    def __init__(self, root_dir, num_samples=1000, shuffle=True, video_sample_frames=8):
        self.index = PairIndex(root_dir)
        self.frames_root = self.index.frames_root
        self.video_sample_frames = video_sample_frames

        ids = list(self.index.audio_ids)
        if shuffle:
            random.shuffle(ids)
        self.ids = ids[:num_samples] if num_samples > 0 else ids

    def __len__(self): return len(self.ids)

    def __getitem__(self, idx):
        yid = self.ids[idx]
        lab = self.index.id_to_label[yid]

        audio_path = self.index.id_to_audio[yid]
        pos_dir = self.index.frames_dir(yid)
        if not (pos_dir.exists() and any(pos_dir.glob("*.jpg"))):
            # 退化：同标签其他 id
            pos_id, _ = self.index.pick_same_label_other(lab, yid)
            if pos_id is not None:
                pos_dir = self.index.frames_dir(pos_id)

        # 负样本：不同标签 id
        _, neg_id, _ = self.index.pick_diff_label_and_id(lab)
        neg_dir = self.index.frames_dir(neg_id) if neg_id is not None else pos_dir

        return {
            "audio_path": audio_path,
            "v_pos_dir":  str(pos_dir),
            "v_neg_dir":  str(neg_dir),
        }

# def collate_av_frames(batch, device, video_sample_frames=8):
#     audio_paths = [b["audio_path"] for b in batch]
#     audio = imagebind_data.load_and_transform_audio_data(audio_paths, device).to(device)
#     v_pos_list = []
#     v_neg_list = []
#     for b in batch:
#         # print("b[v_pos_dir]", b["v_pos_dir"])
#         # print("b[v_neg_dir]", b["v_neg_dir"])
#         v_pos_list.append(imagebind_data.load_and_transform_video_data(b["v_pos_dir"].replace("frames", "video") + ".mp4", device))
#         v_neg_list.append(imagebind_data.load_and_transform_video_data(b["v_neg_dir"].replace("frames", "video") + ".mp4", device))
#     v_pos = torch.stack(v_pos_list, dim=0).to(device)  # [B, 3, F, 224, 224]
#     v_neg = torch.stack(v_neg_list, dim=0).to(device)
#     return {"audio": audio, "v_pos": v_pos, "v_neg": v_neg}

# 统一从帧目录挑选 video_sample_frames 张图片（均匀采样，不足则循环补齐）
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

def collate_av_frames(batch, device, video_sample_frames: int = 8):
    # 1) 音频：仍使用库函数按路径批量处理
    audio_paths = [b["audio_path"] for b in batch]
    audio = imagebind_data.load_and_transform_audio_data(audio_paths, "cpu")

    # 2) 逐样本：从 frames 目录采样若干 jpg，分别送入 vision transform
    v_pos_clips, v_neg_clips = [], []
    for b in batch:
        # ---- 正样本帧 ----
        pos_paths = _gather_frame_paths(b["v_pos_dir"], video_sample_frames)
        if len(pos_paths) == 0:
            pos_clip = torch.zeros(video_sample_frames, 3, 224, 224, dtype=torch.float32, device=device)
        else:
            # 期望返回形状 [F, 3, 224, 224]
            pos_imgs = imagebind_data.load_and_transform_vision_data(pos_paths, "cpu")
            # 有些实现可能返回 list[tensor]，做个兜底
            if isinstance(pos_imgs, (list, tuple)):
                pos_imgs = torch.stack(pos_imgs, dim=0)
            # 转成 [3, F, 224, 224]
            # pos_clip = pos_imgs.permute(1, 0, 2, 3).contiguous().to(device)
            pos_clip = pos_imgs.contiguous().to(device)

        # ---- 负样本帧 ----
        neg_paths = _gather_frame_paths(b["v_neg_dir"], video_sample_frames)
        if len(neg_paths) == 0:
            neg_clip = torch.zeros(video_sample_frames, 3, 224, 224, dtype=torch.float32, device=device)
        else:
            neg_imgs = imagebind_data.load_and_transform_vision_data(neg_paths, "cpu")
            if isinstance(neg_imgs, (list, tuple)):
                neg_imgs = torch.stack(neg_imgs, dim=0)
            # neg_clip = neg_imgs.permute(1, 0, 2, 3).contiguous().to(device)
            neg_clip = neg_imgs.contiguous().to(device)

        v_pos_clips.append(pos_clip)
        v_neg_clips.append(neg_clip)

    # 3) 堆叠成 batch: [B, 3, F, 224, 224]
    v_pos = torch.stack(v_pos_clips, dim=0)
    v_neg = torch.stack(v_neg_clips, dim=0)

    return {"audio": audio, "v_pos": v_pos, "v_neg": v_neg}


# -----------------------------
# Stage training routines
# -----------------------------

@dataclass
class TrainConfig:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    lr: float = 3e-4
    epochs: int = 3
    batch_size: int = 256
    grad_clip: float = 1.0
    w_a_t: float = 1.0
    w_a_a: float = 1.0
    w_a_v: float = 1.0

def optimizer_for(model: ImageBindFineTune, lr=3e-4):  # CHANGED
    m = unwrap_ddp(model) 
    params = []
    for head in [m.audio_proj, m.text_proj, m.vid_proj]:
        params += list(head.parameters())
    if hasattr(m, "logit_scale"):
        params += [m.logit_scale]
    return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=1e-4)

# put near other utils
def ddp_encode(ddp_model, modality_key, tensor):
    """
    Call the DDP-wrapped model forward so DDP hooks run.
    Returns the normalized/postprocessed embedding for that modality.
    """
    with torch.set_grad_enabled(True):
        outs = ddp_model({modality_key: tensor})
    return outs[modality_key]

def ddp_encode_with_frozen_backbone_head_train(model_ddp, modality_key, x):
    """
    Run preprocessor+trunk (frozen) under no_grad, then run head (trainable) with grad,
    then postprocessor (frozen). Preserves DDP forward on head/post.
    """
    # unwrap for module access, but keep ddp for the head call
    m = unwrap_ddp(model_ddp)

    # 1) reduce-list handling (same as your _maybe_reduce_list)
    reduce_list = (x.ndim >= 5)
    if reduce_list:
        B, S = x.shape[:2]
        x = x.reshape(B * S, *x.shape[2:])

    # 2) preprocessor (no grad)
    with torch.no_grad():
        prep_out = m.modality_preprocessors[modality_key](**{modality_key: x})
        trunk_in  = prep_out["trunk"]
        head_in   = prep_out["head"]
        tokens    = m.modality_trunks[modality_key](**trunk_in)

    # 3) head (trainable) – we need DDP hooks, so call THROUGH the DDP module
    # Build a tiny dict mimicking what forward(head) expects:
    # We'll patch the model to expose a "head-only" callable.
    emb = model_ddp.module.modality_heads[modality_key](tokens, **head_in)

    # 4) postprocessor (frozen) – no need for grads
    with torch.no_grad():
        emb = m.modality_postprocessors[modality_key](emb)

    if reduce_list:
        emb = emb.reshape(B, S, -1).mean(dim=1)
    return emb


def train_stage1_audio_text(model, loader, cfg: TrainConfig, local_device: torch.device, saver_s1):
    if isinstance(loader.sampler, DistributedSampler):
        loader.sampler.set_epoch(0)
        
    m = unwrap_ddp(model)

    m.freeze_audio_encoder(True)
    m.freeze_text_encoder(True)
    m.freeze_vision_encoder(True)
    m.freeze_all_postprocessors(True)

    # 只放开要训练的 head / post / 温度
    ImageBindFineTune.set_freeze(m.audio_proj, False)
    ImageBindFineTune.set_freeze(m.text_proj,  False)
    # 若要训练共享温度
    if hasattr(m, "logit_scale"):
        m.logit_scale.requires_grad = True

    opt = optimizer_for(m, cfg.lr)
    model.train()
    if is_main_process(): 
        print("start stage1 training!")
    for ep in range(cfg.epochs):
        if isinstance(loader.sampler, DistributedSampler):
            loader.sampler.set_epoch(ep)
        running, n_batches = 0.0, 0
        for inputs in loader:
            audio = inputs["audio"].to(local_device, non_blocking=True)
            text  = inputs["text"].to(local_device, non_blocking=True)
            za = ddp_encode(model, ModalityType.AUDIO, audio)
            zt = ddp_encode(model, ModalityType.TEXT, text)
            loss_at = info_nce(za, zt, m.logit_scale) * cfg.w_a_t

            opt.zero_grad(set_to_none=True)
            loss_at.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            running += float(loss_at.detach().item()); n_batches += 1
            del audio, text, za, zt
        epoch_loss = running / max(n_batches, 1)
        if is_main_process():
            print(f"[Stage1] epoch {ep+1}/{cfg.epochs} mean_loss={epoch_loss:.4f}")
        saver_s1.update(model, epoch_loss, tag=f"S1-epoch{ep+1}")
    release_cuda_cache("after_stage1", local_device)

def train_stage2_audio_audio(model, loader, cfg: TrainConfig, local_device: torch.device, saver_s2, \
                            keep_stage1_mix_loader: Optional[DataLoader]=None):
    if isinstance(loader.sampler, DistributedSampler):
        loader.sampler.set_epoch(0)
        
    m = unwrap_ddp(model)
        
    # unfreeze small part if desired (here: keep encoders frozen, train proj; you can add LoRA/Adapters)
    m.freeze_audio_encoder(True)
    m.freeze_text_encoder(True)
    m.freeze_vision_encoder(True)
    m.freeze_all_postprocessors(True)

    # Optionally unfreeze tiny top of audio_enc:
    # unfreeze(model.audio_enc.backbone[-2:])  # example if using real nets
    ImageBindFineTune.set_freeze(m.audio_proj, False)
    ImageBindFineTune.set_freeze(m.text_proj,  False)
    ImageBindFineTune.set_freeze(m.vid_proj,   False)
    if hasattr(m, "logit_scale"):
        m.logit_scale.requires_grad = True
    
    keep_iter = iter(keep_stage1_mix_loader) if keep_stage1_mix_loader is not None else None

    opt = optimizer_for(m, cfg.lr)
    model.train()
    if is_main_process(): print("start stage2 training!")
    for ep in range(cfg.epochs):
        if isinstance(loader.sampler, DistributedSampler):
            loader.sampler.set_epoch(ep)
        running, n_batches = 0.0, 0
        # for a1, a2_same, a_neg in loader:
        for inputs in loader:
            # a1, a2_same, a_neg = a1.to(cfg.device), a2_same.to(cfg.device), a_neg.to(cfg.device)
            a1 = inputs['a1'].to(local_device, non_blocking=True)
            a2 = inputs['a2_pos'].to(local_device, non_blocking=True)
            an = inputs['a_neg'].to(local_device, non_blocking=True)
            z1 = ddp_encode(model, ModalityType.AUDIO, a1)
            z2 = ddp_encode(model, ModalityType.AUDIO, a2)
            zn = ddp_encode(model, ModalityType.AUDIO, an)

            # Contrastive (positive is z1<->z2)
            loss_con = info_nce(z1, z2, m.logit_scale)
            # Triplet for extra margin
            loss_tri = triplet_loss(z1, z2, zn, margin=0.2)
            # Consistency (aug-invariance)
            loss_consi = consistency_loss(z1, z2)

            loss_a_a = (loss_con + 0.5 * loss_tri + 0.1 * loss_consi) * cfg.w_a_a

            loss_a_t = torch.tensor(0.0, device=local_device)
            # Optional: mix in Stage-1 mini-batch to reduce forgetting
            if keep_iter is not None:
                try:
                    s1_input = next(keep_iter)
                except StopIteration:
                    keep_iter = iter(keep_stage1_mix_loader)
                    s1_input = next(keep_iter)
                a_keep = s1_input["audio"].to(local_device, non_blocking=True)
                t_keep = s1_input["text"].to(local_device, non_blocking=True)
                loss_a_t = info_nce(ddp_encode(model, ModalityType.AUDIO, a_keep), 
                                   ddp_encode(model, ModalityType.TEXT, t_keep),
                                   m.logit_scale) * (0.5 * cfg.w_a_t)
                del a_keep, t_keep

            loss = loss_a_a + loss_a_t

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            running += float(loss.detach().item()); n_batches += 1
            del a1, a2, an, z1, z2, zn, loss_con, loss_tri, loss_consi, loss
        epoch_loss = running / max(n_batches, 1)
        if is_main_process():
            print(f"[Stage2] epoch {ep+1}/{cfg.epochs} mean_loss={epoch_loss:.4f}") 
        saver_s2.update(model, epoch_loss, tag=f"S2-epoch{ep+1}")
    release_cuda_cache("after_stage2", local_device)

def train_stage3_audio_video(model, loader, cfg: TrainConfig, local_device: torch.device,
                             saver_s3,
                             keep_stage1: Optional[DataLoader]=None,
                             keep_stage2: Optional[DataLoader]=None):
    if isinstance(loader.sampler, DistributedSampler):
        loader.sampler.set_epoch(0)
    
    m = unwrap_ddp(model)
    
    # train audio+video projection heads; keep backbones mostly frozen
    m.freeze_audio_encoder(True)
    m.freeze_vision_encoder(True)
    m.freeze_text_encoder(True)
    m.freeze_all_postprocessors(True)

    # 只放开要训练的 head / post / 温度
    ImageBindFineTune.set_freeze(m.audio_proj, False)
    ImageBindFineTune.set_freeze(m.vid_proj,   False)

    keep1_iter = iter(keep_stage1) if keep_stage1 is not None else None
    keep2_iter = iter(keep_stage2) if keep_stage2 is not None else None

    opt = optimizer_for(m, cfg.lr)

    model.train()
    if is_main_process():
        print("start stage3 training!")
    for ep in range(cfg.epochs):
        # for audio, v_pos, v_neg in loader:
        if isinstance(loader.sampler, DistributedSampler):
            loader.sampler.set_epoch(ep)
        running, n_batches = 0.0, 0
        for inputs in loader:
            audio = inputs['audio'].to(local_device, non_blocking=True)
            v_pos = inputs['v_pos'].to(local_device, non_blocking=True)
            v_neg = inputs['v_neg'].to(local_device, non_blocking=True)
            # audio, v_pos, v_neg = audio.to(cfg.device), v_pos.to(cfg.device), v_neg.to(cfg.device)
            za = ddp_encode(model, ModalityType.AUDIO, audio)
            zv_pos = ddp_encode(model, ModalityType.VISION, v_pos)
            zv_neg = ddp_encode(model, ModalityType.VISION, v_neg)

            # A-V InfoNCE with positives; create negatives via batch or explicit zv_neg
            loss_a_v = info_nce(za, zv_pos, m.logit_scale) * cfg.w_a_v

            # Temporal misalignment as hard negatives (optional extra margin)
            loss_av_tri = triplet_loss(za, zv_pos, zv_neg, margin=0.2) * 0.5

            # Optional: keep earlier tasks in the mix
            loss_keep = torch.tensor(0.0, device=local_device)
            if keep1_iter is not None:
                try: kb1 = next(keep1_iter)
                except StopIteration:
                    keep1_iter = iter(keep_stage1); kb1 = next(keep1_iter)
                a1 = kb1['audio'].to(local_device, non_blocking=True)
                t1 = kb1['text'].to(local_device, non_blocking=True)
                loss_keep += 0.5 * cfg.w_a_t * info_nce(ddp_encode(model, ModalityType.AUDIO, a1),
                                                        ddp_encode(model, ModalityType.TEXT, t1),
                                                        m.logit_scale)
                del a1, t1
            if keep2_iter is not None:
                try: kb2 = next(keep2_iter)
                except StopIteration:
                    keep2_iter = iter(keep_stage2); kb2 = next(keep2_iter)
                a1 = kb2['a1'].to(local_device, non_blocking=True)
                a2 = kb2['a2_pos'].to(local_device, non_blocking=True)
                an = kb2['a_neg'].to(local_device, non_blocking=True)
                z1, z2, zn = ddp_encode(model, ModalityType.AUDIO, a1), \
                               ddp_encode(model, ModalityType.AUDIO, a2), \
                               ddp_encode(model, ModalityType.AUDIO, an)
                loss_keep += 0.5 * cfg.w_a_a * (info_nce(z1, z2, m.logit_scale) + 0.5 * triplet_loss(z1, z2, zn))
                del a1, a2, an, z1, z2, zn


            loss = loss_a_v + loss_av_tri + loss_keep

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            
            running += float(loss.detach().item()); n_batches += 1
            del audio, v_pos, v_neg, za, zv_pos, zv_neg, loss_av_tri, loss
        
        epoch_loss = running / max(n_batches, 1)
        if is_main_process():
            print(f"[Stage3] epoch {ep+1}/{cfg.epochs} mean_loss={epoch_loss:.4f}") 
        saver_s3.update(model, epoch_loss, tag=f"S3-epoch{ep+1}")

# root_dir = '/data/home/jzn/workspace/zzh/datasets/VGGSOUND'
# model_path = '/data/home/jzn/workspace/zzh/models/Imagebind/imagebind_huge.pth'
# save_path = '/data/home/jzn/workspace/zzh/models/Imagebind/3_stages/best_model.pt'

def main(args):
    torch.manual_seed(0)
    rank, world_size, local_rank = setup_ddp()
    local_device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    
    model = ImageBindFineTune(
        use_shared_temperature=True,
        vision_embed_dim=1280,
        vision_num_blocks=32,
        vision_num_heads=16,
        text_embed_dim=1024,
        text_num_blocks=24,
        text_num_heads=16,
        out_embed_dim=1024,
        audio_drop_path=0.1,
        imu_drop_path=0.7,
    ).to(local_device)

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    root_dir = args.root_dir
    ds_s1 = ATDataset(root_dir=root_dir, num_samples=10000, shuffle=True)
    ds_s2 = AADataset(root_dir=root_dir, num_samples=10000, shuffle=True)
    ds_s3 = AVDataset(root_dir=root_dir, num_samples=10000, shuffle=True, video_sample_frames=8)

    sam_s1 = DistributedSampler(ds_s1, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    sam_s2 = DistributedSampler(ds_s2, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    sam_s3 = DistributedSampler(ds_s3, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None

    # 注意：collate 产出 CPU 张量；开启 pin_memory + non_blocking 更高效
    loader_s1 = DataLoader(ds_s1, batch_size=128, shuffle=(sam_s1 is None), drop_last=True,
                           sampler=sam_s1, num_workers=4, pin_memory=True,
                           collate_fn=lambda b: collate_at(b, "cpu"))
    loader_s2 = DataLoader(ds_s2, batch_size=128, shuffle=(sam_s2 is None), drop_last=True,
                           sampler=sam_s2, num_workers=4, pin_memory=True,
                           collate_fn=lambda b: collate_aa(b, "cpu"))
    loader_s3 = DataLoader(ds_s3, batch_size=96, shuffle=(sam_s3 is None), drop_last=True,
                           sampler=sam_s3, num_workers=4, pin_memory=True,
                           collate_fn=lambda b: collate_av_frames(b, "cpu", video_sample_frames=8))

    if is_main_process(): print("dataloaders ready.")

    # save_path = args.save_path
    # save_dir = str(Path(save_path).parent)
    save_dir = args.save_dir
    saver_s1 = BestSaver(save_dir=save_dir, filename_best="best_s1.pt")
    saver_s2 = BestSaver(save_dir=save_dir, filename_best="best_s2.pt")
    saver_s3 = BestSaver(save_dir=save_dir, filename_best="best_s3.pt")

    cfg1 = TrainConfig(lr=3e-4, epochs=100, batch_size=8, w_a_t=1.0, w_a_a=1.0, w_a_v=1.0)
    cfg2 = TrainConfig(lr=3e-4, epochs=10, batch_size=8, w_a_t=0.5, w_a_a=1.0, w_a_v=1.0)
    cfg3 = TrainConfig(lr=3e-4, epochs=10, batch_size=8, w_a_t=0.5, w_a_a=0.5, w_a_v=1.2)

    # 训练（注意传入 local_device）
    train_stage1_audio_text(model, loader_s1, cfg1, local_device, saver_s1)
    load_best_checkpoint_all_ranks(model, saver_s1.best_path, map_location="cpu", strict=True)
    if is_main_process():
        saver_s1.save_final(filename="final_best_s1.pt")
    del saver_s1
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    train_stage2_audio_audio(model, loader_s2, cfg2, local_device, saver_s2)#, keep_stage1_mix_loader=loader_s1)
    load_best_checkpoint_all_ranks(model, saver_s2.best_path, map_location="cpu", strict=True)
    if is_main_process():
        saver_s2.save_final(filename="final_best_s2.pt")
    del saver_s2
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    train_stage3_audio_video(model, loader_s3, cfg3, local_device, saver_s3)#, keep_stage1=loader_s1, keep_stage2=loader_s2)
    if is_main_process():
        saver_s3.save_final(filename="final_best_s3.pt")
    del saver_s3

    cleanup_ddp()


if __name__ == "__main__":
    args = parse_args()
    main(args)
