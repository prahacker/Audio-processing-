#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, argparse, json, random, warnings, math, csv
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_curve, roc_auc_score
from transformers import AutoModel, AutoFeatureExtractor

LAB_BONA, LAB_SPOOF = 0, 1
TARGET_SR = 16000
CUT_SAMPLES = 64600
ATTN_DROPOUT = 0.10
DROPOUT = 0.15

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def pad_repeat(x: np.ndarray, max_len: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.shape[0] >= max_len: return x[:max_len].copy()
    reps = int(max_len / x.shape[0]) + 1
    return np.ascontiguousarray(np.tile(x, reps)[:max_len], dtype=np.float32)

def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# ---------------- Cached dataset (flexible headers) ----------------
class CachedWaveNPY(Dataset):
    """
    CSV columns (case-insensitive):
      - id:  'utt_id' OR 'utt'
      - path: 'path'
      - label (required if expect_label=True): 'label' (0/1 or 'bonafide'/'spoof')
    Extra columns (e.g., 'variant','aug','error') are ignored.
    """
    def __init__(self, manifest_csv: str, cut_len: int = CUT_SAMPLES, expect_label: bool = True):
        self.rows = []
        self.expect_label = expect_label
        self.cut_len = cut_len

        def _lower(s): return s.strip().lower()

        with open(manifest_csv, "r") as f:
            rdr = csv.reader(f)
            header = next(rdr)
            hdr = [_lower(h) for h in header]

            # Locate required columns (flexible)
            id_idx = -1
            if "utt_id" in hdr: id_idx = hdr.index("utt_id")
            elif "utt" in hdr:  id_idx = hdr.index("utt")
            path_idx = hdr.index("path") if "path" in hdr else -1
            lab_idx = hdr.index("label") if ("label" in hdr and expect_label) else -1

            if id_idx < 0 or path_idx < 0 or (expect_label and lab_idx < 0):
                raise RuntimeError(
                    f"Manifest must include id('utt_id' or 'utt'), 'path', "
                    f"and 'label' when supervised. Found: {list(header)}"
                )

            for r in rdr:
                if not r or len(r) <= max(id_idx, path_idx, lab_idx if lab_idx>=0 else 0): 
                    continue
                utt = r[id_idx].strip()
                pth = r[path_idx].strip()
                if expect_label:
                    raw = r[lab_idx].strip().lower()
                    if raw in ("0", "bonafide"):
                        lab = LAB_BONA
                    elif raw in ("1", "spoof"):
                        lab = LAB_SPOOF
                    else:
                        # try int fallback
                        try:
                            lab = int(raw)
                            if lab not in (0,1):
                                raise ValueError
                        except Exception:
                            raise RuntimeError(f"Bad label '{r[lab_idx]}' for row id={utt}")
                else:
                    lab = -1
                self.rows.append((utt, pth, lab))

        if len(self.rows) == 0:
            raise RuntimeError(f"Empty manifest: {manifest_csv}")

        self.labels = [r[2] for r in self.rows] if self.expect_label else None
        self.utts   = [r[0] for r in self.rows]
        self.paths  = [r[1] for r in self.rows]

    def __len__(self): return len(self.rows)

    def _load_and_scale(self, npy_path: str) -> np.ndarray:
        if not os.path.exists(npy_path):
            raise FileNotFoundError(f"Cached file missing: {npy_path}")
        x = np.load(npy_path, mmap_mode="r")
        x = np.asarray(x)
        if x.ndim > 1:
            x = np.squeeze(x, axis=-1) if x.shape[-1] == 1 else x.reshape(-1)

        if x.dtype == np.int16:
            x = x.astype(np.float32) / 32768.0
        else:
            x = x.astype(np.float32)
            amax = float(np.max(np.abs(x))) if x.size else 0.0
            if amax > 200.0:
                x = x / 32768.0
            elif amax > 1.0:
                x = x / (amax + 1e-9)
        np.clip(x, -1.0, 1.0, out=x)
        return x

    def __getitem__(self, idx):
        utt, pth, lab = self.rows[idx]
        x = self._load_and_scale(pth)
        x = pad_repeat(x, self.cut_len)
        if self.expect_label:
            return x, int(lab)
        return x, utt

class CollatorFE:
    def __init__(self, feature_extractor): self.fe = feature_extractor
    def __call__(self, batch):
        waves = [b[0] for b in batch]
        if isinstance(batch[0][1], (int, np.integer)):
            labels = [b[1] for b in batch]
            inputs = self.fe(waves, sampling_rate=TARGET_SR, padding=True, return_tensors="pt")
            inputs["labels"] = torch.tensor(labels, dtype=torch.long)
            return inputs
        utts = [b[1] for b in batch]
        inputs = self.fe(waves, sampling_rate=TARGET_SR, padding=True, return_tensors="pt")
        inputs["utts"] = utts
        return inputs

# ---------------- Building blocks ----------------
class Swish(nn.Module):
    def forward(self, x): return x * torch.sigmoid(x)

class ConvModule(nn.Module):
    def __init__(self, dim, kernel_size=15):
        super().__init__()
        self.pw1 = nn.Conv1d(dim, 2*dim, 1)
        self.glu = nn.GLU(dim=1)
        self.dw  = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size//2, groups=dim)
        self.bn  = nn.BatchNorm1d(dim)
        self.sw  = Swish()
        self.pw2 = nn.Conv1d(dim, dim, 1)
    def forward(self, x):
        x = x.transpose(1,2)
        x = self.pw1(x); x = self.glu(x)
        x = self.dw(x);  x = self.bn(x); x = self.sw(x)
        x = self.pw2(x)
        return x.transpose(1,2)

class FFModule(nn.Module):
    def __init__(self, dim, ff_mult=4, pdrop=DROPOUT):
        super().__init__()
        hid = dim*ff_mult
        self.l1 = nn.Linear(dim, hid)
        self.sw = Swish()
        self.do = nn.Dropout(pdrop)
        self.l2 = nn.Linear(hid, dim)
    def forward(self, x): return self.l2(self.do(self.sw(self.l1(x))))

class MHAModule(nn.Module):
    def __init__(self, dim, heads=4, pdrop=ATTN_DROPOUT, tcm=True):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, dropout=pdrop, batch_first=True)
        self.do  = nn.Dropout(pdrop)
        self.ln  = nn.LayerNorm(dim)
        self.tcm = tcm
        self.qscale = nn.Parameter(torch.ones(dim)) if tcm else None
        self.kscale = nn.Parameter(torch.ones(dim)) if tcm else None
    def forward(self, x, key_padding_mask=None):
        q, k, v = x, x, x
        if self.tcm:
            q = q * self.qscale; k = k * self.kscale
        out, _ = self.mha(q, k, v, key_padding_mask=key_padding_mask, need_weights=False)
        out = self.do(out)
        return self.ln(out + x)

class ConformerBlock(nn.Module):
    def __init__(self, dim, heads=4, kernel_size=15, ff_mult=4, pdrop=DROPOUT, tcm=True):
        super().__init__()
        self.ff1 = FFModule(dim, ff_mult, pdrop)
        self.mha = MHAModule(dim, heads, pdrop=ATTN_DROPOUT, tcm=tcm)
        self.conv= ConvModule(dim, kernel_size)
        self.ff2 = FFModule(dim, ff_mult, pdrop)
        self.ln  = nn.LayerNorm(dim)
    def forward(self, x, key_padding_mask=None):
        x = x + 0.5*self.ff1(x)
        x = self.mha(x, key_padding_mask=key_padding_mask)
        x = x + self.conv(x)
        x = x + 0.5*self.ff2(x)
        return self.ln(x)

class ConformerStack(nn.Module):
    def __init__(self, layers=2, dim=256, heads=4, kernel=15, pdrop=DROPOUT, tcm=True):
        super().__init__()
        self.proj_in = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList([
            ConformerBlock(dim, heads=heads, kernel_size=kernel, pdrop=pdrop, tcm=tcm)
            for _ in range(layers)
        ])
    def forward(self, x, key_padding_mask=None):
        z = self.proj_in(x)
        for b in self.blocks:
            z = b(z, key_padding_mask=key_padding_mask)
        return z

class AttentiveStatsPooling(nn.Module):
    def __init__(self, dim, attn_hidden=128):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(dim, attn_hidden), nn.Tanh(), nn.Linear(attn_hidden, 1))
    def forward(self, x, mask=None):
        e = self.att(x).squeeze(-1)
        if mask is not None:
            neg_inf = torch.finfo(e.dtype).min
            e = e.masked_fill(mask, neg_inf)
            e = e - e.amax(dim=1, keepdim=True)
        a = torch.softmax(e, dim=1).unsqueeze(-1)
        mu = torch.sum(a * x, dim=1)
        var = torch.sum(a * (x - mu.unsqueeze(1))**2, dim=1)
        std = torch.sqrt(var + 1e-6)
        return torch.cat([mu, std], dim=1)

# -------- GR-KAN + AAM heads --------
class GRActivation(nn.Module):
    def __init__(self, dim: int, groups: int = 4, p: int = 2, q: int = 2, eps: float = 1e-6):
        super().__init__()
        assert dim % groups == 0
        self.dim, self.groups, self.gdim = dim, groups, dim // groups
        self.p, self.q, self.eps = p, q, eps
        self.num = nn.Parameter(torch.zeros(groups, p + 1))
        self.den = nn.Parameter(torch.zeros(groups, q))
        self.bias = nn.Parameter(torch.zeros(groups))
        self.reset_parameters()
    def reset_parameters(self):
        with torch.no_grad():
            self.num.zero_()
            if self.p >= 1: self.num[:,1] = 1.0
            if self.p >= 2: self.num[:,2] = 0.01
            self.den.zero_(); self.bias.zero_()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H = x.shape; z = x.view(B, self.groups, self.gdim)
        xp = [torch.ones_like(z)]
        for i in range(1, self.p + 1): xp.append(xp[-1] * z)
        num_poly = 0.0
        for i in range(self.p + 1):
            coef = self.num[:, i].view(1, self.groups, 1)
            num_poly = num_poly + coef * xp[i]
        abs_z = z.abs(); den_poly = 1.0
        for j in range(1, self.q + 1):
            coef = F.softplus(self.den[:, j - 1]).view(1, self.groups, 1)
            den_poly = den_poly + coef * abs_z.pow(j)
        out = num_poly / (den_poly + self.eps) + self.bias.view(1, self.groups, 1)
        return out.view(B, H)

class GRKANHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, groups=4, p=2, q=2):
        super().__init__()
        self.gr = GRActivation(in_dim, groups=groups, p=p, q=q)
        self.lin = nn.Linear(in_dim, out_dim)
        nn.init.kaiming_uniform_(self.lin.weight, a=math.sqrt(5))
    def forward(self, x): return self.lin(self.gr(x))

class AAMSoftmax(nn.Module):
    def __init__(self, feat_dim, n_classes=2, s=30.0, m=0.25):
        super().__init__()
        self.W = nn.Parameter(torch.randn(feat_dim, n_classes))
        nn.init.xavier_uniform_(self.W)
        self.s = float(s); self.m = float(m)
    def forward(self, x, y=None):
        W = F.normalize(self.W, dim=0)
        x_norm = F.normalize(x, dim=1)
        cos = x_norm @ W
        if y is None:
            return self.s * cos
        y = y.long()
        target_cos = cos.gather(1, y.view(-1,1)).squeeze(1)
        target_cos = torch.clamp(target_cos, -1.0, 1.0)
        with torch.no_grad():
            phi = torch.cos(torch.acos(target_cos) + self.m)
        phi = phi.to(cos.dtype)
        out = cos.clone()
        out.scatter_(1, y.view(-1,1), phi.view(-1,1))
        return self.s * out

def _downsample_padmask(attention_mask: torch.Tensor, target_len: int) -> torch.Tensor:
    pad = (attention_mask == 0).float().unsqueeze(1)
    pad_ds = torch.nn.functional.interpolate(pad, size=target_len, mode="nearest").squeeze(1)
    return (pad_ds >= 0.5)

@dataclass
class CustomOut:
    logits: torch.Tensor

class WavLM_Model(nn.Module):
    def __init__(self, base_model, base_hidden: int,
                 use_conformer: bool = True, conf_layers: int = 2, conf_dim: int = 256,
                 conf_heads: int = 4, conf_kernel: int = 15, tcm_bias: bool = True,
                 asp_hidden: int = 128, head_type: str = "grkan",
                 gr_groups: int = 4, gr_p: int = 2, gr_q: int = 2,
                 aam_s: float = 30.0, aam_m: float = 0.25):
        super().__init__()
        self.base = base_model
        self.proj = nn.Linear(base_hidden, conf_dim) if use_conformer else nn.Identity()
        self.use_conformer = use_conformer
        if use_conformer:
            self.conf = ConformerStack(layers=conf_layers, dim=conf_dim, heads=conf_heads,
                                       kernel=conf_kernel, tcm=True)
            asp_in = conf_dim
        else:
            asp_in = base_hidden
        self.asp = AttentiveStatsPooling(asp_in, attn_hidden=asp_hidden)
        self.head_type = head_type
        if head_type == "grkan":
            self.head = GRKANHead(2*asp_in, 2, groups=gr_groups, p=gr_p, q=gr_q)
        else:
            self.head = AAMSoftmax(2*asp_in, n_classes=2, s=aam_s, m=aam_m)
        self._shape_logged = False

    def forward(self, input_values, attention_mask=None, labels=None):
        out = self.base(input_values, attention_mask=attention_mask, return_dict=True)
        hs = out.last_hidden_state
        B, Th, _ = hs.shape
        padmask = None
        if attention_mask is not None:
            padmask = _downsample_padmask(attention_mask, Th).to(hs.device)
        z = self.proj(hs) if self.use_conformer else hs
        if self.use_conformer:
            z = self.conf(z, key_padding_mask=padmask)
        asp = self.asp(z, mask=padmask)
        logits = self.head(asp, y=labels) if self.head_type != "grkan" else self.head(asp)
        if attention_mask is not None and not self._shape_logged:
            print(f"[mask] FE len={attention_mask.shape[1]} → HS len={Th}")
            self._shape_logged = True
        return CustomOut(logits=logits)

def _metrics_from_scores(y_true, y_score, pos_label):
    y_score = np.asarray(y_score, dtype=np.float64)
    if not np.all(np.isfinite(y_score)):
        y_score = np.nan_to_num(y_score, nan=0.0, posinf=0.0, neginf=0.0)
    fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=pos_label)
    fnr = 1.0 - tpr
    i = int(np.argmin(np.abs(fpr - fnr)))
    eer = 0.5 * (fpr[i] + fnr[i])
    auc = roc_auc_score(y_true, y_score)
    return float(eer), float(auc), float(fpr[i]), float(fnr[i])

@torch.no_grad()
def eval_metrics(model, loader, device, positive_class="auto", log_every=0):
    model.eval()
    y_true, s0, s1, total, correct = [], [], [], 0, 0
    for step, batch in enumerate(loader):
        for k in ("input_values","attention_mask","labels"):
            batch[k] = batch[k].to(device)
        out = model(input_values=batch["input_values"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"]).logits
        preds = out.argmax(dim=-1)
        correct += (preds == batch["labels"]).sum().item()
        total   += batch["labels"].size(0)
        y_true.extend(batch["labels"].detach().cpu().numpy().tolist())
        s0.extend(out[:,0].detach().float().cpu().numpy().tolist())
        s1.extend(out[:,1].detach().float().cpu().numpy().tolist())
        if log_every and step % log_every == 0:
            print(f"\r  [dev] {step}/{len(loader)}", end="", flush=True)
    if log_every: print()
    y_true = np.array(y_true, dtype=np.int64)
    s0 = np.array(s0, dtype=np.float64)
    s1 = np.array(s1, dtype=np.float64)
    acc = 100.0 * correct / max(1,total)
    if positive_class == "bonafide":
        eer, auc, _, _ = _metrics_from_scores(y_true, s0, pos_label=LAB_BONA)
    elif positive_class == "spoof":
        eer, auc, _, _ = _metrics_from_scores(y_true, s1, pos_label=LAB_SPOOF)
    else:
        eer0, auc0, _, _ = _metrics_from_scores(y_true, s0, pos_label=LAB_BONA)
        eer1, auc1, _, _ = _metrics_from_scores(y_true, s1, pos_label=LAB_SPOOF)
        if auc1 >= auc0:
            eer, auc = eer1, auc1
            print(f"[info] AUTO positive=spoof (AUC {auc:.4f})")
        else:
            eer, auc = eer0, auc0
            print(f"[info] AUTO positive=bonafide (AUC {auc:.4f})")
    return acc, eer, auc

class WarmupCosine:
    def __init__(self, optimizer, total_steps, warmup_steps, min_lr):
        self.opt = optimizer
        self.t_total = total_steps
        self.warm = warmup_steps
        self.min_lr = min_lr
        self.step_idx = 0
        self.base_lrs = [g["lr"] for g in self.opt.param_groups]
    def step(self):
        self.step_idx += 1
        for i, g in enumerate(self.opt.param_groups):
            base_lr = self.base_lrs[i]
            if self.step_idx <= self.warm:
                lr = base_lr * self.step_idx / max(1, self.warm)
            else:
                progress = (self.step_idx - self.warm) / max(1, self.t_total - self.warm)
                lr = self.min_lr + 0.5 * (base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
            g["lr"] = lr
        return [g["lr"] for g in self.opt.param_groups]

def save_checkpoint(save_dir, epoch, model, optimizer, scaler, best_eer, tag="last", save_weights=True):
    os.makedirs(save_dir, exist_ok=True)
    chk = {
        "epoch": epoch,
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "best_eer": float(best_eer),
    }
    tmp = os.path.join(save_dir, f"{tag}.chkpt.tmp")
    final = os.path.join(save_dir, f"{tag}.chkpt")
    torch.save(chk, tmp)
    os.replace(tmp, final)
    if save_weights:
        wtmp = os.path.join(save_dir, f"{tag}.pt.tmp")
        wfin = os.path.join(save_dir, f"{tag}.pt")
        torch.save(model.state_dict(), wtmp)
        os.replace(wtmp, wfin)

def try_resume(save_dir, model, optimizer, scaler):
    last = os.path.join(save_dir, "last.chkpt")
    if not os.path.exists(last): return -1, 1.0
    chk = torch.load(last, map_location="cpu")
    model.load_state_dict(chk["state_dict"], strict=False)
    if optimizer is not None and "optimizer" in chk and chk["optimizer"] is not None:
        optimizer.load_state_dict(chk["optimizer"])
    if scaler is not None and "scaler" in chk and chk["scaler"] is not None:
        scaler.load_state_dict(chk["scaler"])
    print(f"[resume] loaded {last} (epoch={chk['epoch']})")
    return int(chk["epoch"]), float(chk.get("best_eer", 1.0))

class LabelSmoothingCE(nn.Module):
    def __init__(self, smoothing=0.05):
        super().__init__()
        self.smoothing = float(smoothing)
    def forward(self, logits, target):
        n_classes = logits.size(-1)
        logp = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(logits)
            true_dist.fill_(self.smoothing / (n_classes - 1))
            true_dist.scatter_(1, target.view(-1,1), 1.0 - self.smoothing)
        return torch.mean(torch.sum(-true_dist * logp, dim=-1))

def train_one_epoch(model, loader, optimizer, device, loss_fn, scaler=None,
                    log_every=0, debug_first_batches=0, grad_clip=0.5, scheduler=None):
    model.train()
    total, correct, total_loss = 0, 0, 0.0
    steps_total = len(loader)
    max_steps = debug_first_batches or steps_total
    for step, batch in enumerate(loader):
        if step >= max_steps: break
        for k in ("input_values","attention_mask","labels"):
            batch[k] = batch[k].to(device, non_blocking=True)

        if scaler is None:
            out = model(input_values=batch["input_values"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"]).logits
            loss = loss_fn(out, batch["labels"])
            if not torch.isfinite(loss):
                print(f"[warn] non-finite loss @step {step}: {loss.item()}")
                optimizer.zero_grad(set_to_none=True); continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        else:
            with torch.cuda.amp.autocast(dtype=torch.bfloat16 if scaler._enabled else torch.float16):
                out = model(input_values=batch["input_values"],
                            attention_mask=batch["attention_mask"],
                            labels=batch["labels"]).logits
                loss = loss_fn(out, batch["labels"])
            if not torch.isfinite(loss):
                print(f"[warn] non-finite loss @step {step}: {loss.item()}")
                optimizer.zero_grad(set_to_none=True); continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer); scaler.update()
            optimizer.zero_grad(set_to_none=True)

        if scheduler is not None:
            lrs = scheduler.step()
            cur_lr = lrs[-1]
        else:
            cur_lr = optimizer.param_groups[-1]["lr"]

        total_loss += float(loss.item()) * batch["labels"].size(0)
        preds = out.argmax(dim=-1)
        correct += (preds == batch["labels"]).sum().item()
        total   += batch["labels"].size(0)

        if log_every and step % log_every == 0:
            print(f"\r  [train] {step}/{steps_total} | loss {loss.item():.4f} | lr {cur_lr:.2e}", end="", flush=True)
    if log_every: print()
    return total_loss / max(1,total), 100.0 * correct / max(1,total)

def main():
    ap = argparse.ArgumentParser("Baseline+ (cached) WavLM(+Conformer) → ASP → {GR-KAN|AAM}")
    ap.add_argument("--train_manifest", type=str, required=True)
    ap.add_argument("--dev_manifest",   type=str, required=True)
    ap.add_argument("--base_model", type=str, default="microsoft/wavlm-large")
    ap.add_argument("--use_grkan", action="store_true")
    ap.add_argument("--use_aam",   action="store_true")
    ap.add_argument("--aam_s", type=float, default=30.0)
    ap.add_argument("--aam_m", type=float, default=0.25)
    ap.add_argument("--use_conformer", action="store_true")
    ap.add_argument("--conf_layers", type=int, default=2)
    ap.add_argument("--conf_dim",    type=int, default=256)
    ap.add_argument("--conf_heads",  type=int, default=4)
    ap.add_argument("--conf_kernel", type=int, default=15)
    ap.add_argument("--asp_hidden",  type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=28)
    ap.add_argument("--epochs",     type=int, default=10)
    ap.add_argument("--wavlm_lr",   type=float, default=5e-6)
    ap.add_argument("--head_lr",    type=float, default=2e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--freeze_encoder_epochs", type=int, default=2)
    ap.add_argument("--unfreeze_top_layers",   type=int, default=12)
    ap.add_argument("--label_smoothing", type=float, default=0.05)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--run_tag", type=str, default="")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--grad_clip", type=float, default=0.5)
    ap.add_argument("--save_each_epoch", action="store_true")
    ap.add_argument("--positive_class", type=str, default="auto", choices=["auto","bonafide","spoof"])
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--debug_first_batches", type=int, default=0)
    ap.add_argument("--save_dir", type=str, default="runs/baseline_plus_cached")
    args = ap.parse_args()

    if not (args.use_grkan ^ args.use_aam):
        print("[warn] pick exactly one head: --use_grkan OR --use_aam; defaulting to GR-KAN")
        args.use_grkan = True
        args.use_aam = False

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    feature_extractor = AutoFeatureExtractor.from_pretrained(args.base_model)
    base = AutoModel.from_pretrained(args.base_model)
    base_hidden = base.config.hidden_size

    if hasattr(base.config, "hidden_dropout"): base.config.hidden_dropout = DROPOUT
    if hasattr(base.config, "attention_probs_dropout_prob"): base.config.attention_probs_dropout_prob = ATTN_DROPOUT

    train_ds = CachedWaveNPY(args.train_manifest, CUT_SAMPLES, expect_label=True)
    dev_ds   = CachedWaveNPY(args.dev_manifest,   CUT_SAMPLES, expect_label=True)

    import collections
    ctr_tr = collections.Counter(train_ds.labels)
    ctr_dv = collections.Counter(dev_ds.labels)
    print("[labels] train", dict(ctr_tr), "| dev", dict(ctr_dv))

    collate = CollatorFE(feature_extractor)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, persistent_workers=(args.num_workers>0),
        prefetch_factor=(2 if args.num_workers>0 else None),
        pin_memory=True, collate_fn=collate
    )
    dev_loader   = DataLoader(
        dev_ds,   batch_size=args.batch_size, shuffle=False,
        num_workers=max(0, args.num_workers//2), persistent_workers=(args.num_workers//2>0),
        prefetch_factor=(2 if args.num_workers//2>0 else None),
        pin_memory=True, collate_fn=collate
    )

    # One-time sanity
    b = next(iter(train_loader))
    w = b["input_values"]
    print("[sanity] wave:", w.shape, w.dtype,
          "min", float(w.min()), "max", float(w.max()),
          "mean", float(w.mean()), "std", float(w.std()))

    head_type = "grkan" if args.use_grkan else "aam"
    model = WavLM_Model(
        base_model=base, base_hidden=base_hidden,
        use_conformer=args.use_conformer, conf_layers=args.conf_layers, conf_dim=args.conf_dim,
        conf_heads=args.conf_heads, conf_kernel=args.conf_kernel,
        asp_hidden=args.asp_hidden, head_type=head_type,
        gr_groups=4, gr_p=2, gr_q=2, aam_s=args.aam_s, aam_m=args.aam_m
    ).to(device)

    def set_freeze(epoch):
        for p in model.parameters(): p.requires_grad = True
        if epoch < args.freeze_encoder_epochs:
            for p in model.base.parameters(): p.requires_grad = False
            print(f"[freeze] Epoch {epoch}: base frozen")
        else:
            if hasattr(model.base, "encoder") and hasattr(model.base.encoder, "layer"):
                layers = model.base.encoder.layer
                K = max(0, args.unfreeze_top_layers)
                n = len(layers)
                for lyr in layers:
                    for p in lyr.parameters(): p.requires_grad = False
                for lyr in layers[n-K:]:
                    for p in lyr.parameters(): p.requires_grad = True
                if hasattr(model.base, "layer_norm"):
                    for p in model.base.layer_norm.parameters(): p.requires_grad = True
                print(f"[freeze] Epoch {epoch}: unfreeze top {K} encoder layers")
            else:
                for p in model.base.parameters(): p.requires_grad = True
                print(f"[freeze] Epoch {epoch}: base fully trainable (fallback)")
        print(f"[freeze] trainable params: {count_trainable(model):,}")

    optimizer = torch.optim.AdamW(
        [{"params": model.base.parameters(), "lr": args.wavlm_lr},
         {"params": [p for n,p in model.named_parameters() if not n.startswith("base.")], "lr": args.head_lr}],
        weight_decay=args.weight_decay
    )

    ce = LabelSmoothingCE(smoothing=args.label_smoothing) if args.label_smoothing > 1e-9 else nn.CrossEntropyLoss()
    def loss_obj(logits, labels): return ce(logits, labels)

    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and (device=="cuda"))

    save_dir = args.save_dir if not args.run_tag else os.path.join(args.save_dir, args.run_tag)
    os.makedirs(save_dir, exist_ok=True)
    start_epoch, best_eer = try_resume(save_dir, model, optimizer, scaler)

    total_steps = args.epochs * len(train_loader)
    warmup_steps = int(0.05 * total_steps)
    scheduler = WarmupCosine(optimizer, total_steps=total_steps, warmup_steps=warmup_steps,
                             min_lr=min(args.wavlm_lr, args.head_lr) * 0.05)

    print(f"[init] trainable {count_trainable(model):,}")
    print(f"Starting training for {args.epochs} epoch(s)… [bs={args.batch_size}, amp={args.amp}, bf16={args.bf16}, workers={args.num_workers}]")

    for epoch in range(max(0, start_epoch+1), args.epochs):
        set_freeze(epoch)
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, optimizer, device, loss_obj,
            scaler=scaler if args.amp else None,
            log_every=args.log_every, debug_first_batches=args.debug_first_batches,
            grad_clip=args.grad_clip, scheduler=scheduler
        )
        dv_acc, dv_eer, dv_auc = eval_metrics(
            model, dev_loader, device, positive_class=args.positive_class, log_every=args.log_every
        )
        print(f"Epoch {epoch:02d} | loss {tr_loss:.4f} | tr_acc {tr_acc:.2f}% | "
              f"dev_acc {dv_acc:.2f}% | dev_EER {dv_eer*100:.2f}% | AUC {dv_auc:.4f} | trainable {count_trainable(model):,}")

        save_checkpoint(save_dir, epoch, model, optimizer, scaler, best_eer, tag="last", save_weights=True)
        if args.save_each_epoch:
            save_checkpoint(save_dir, epoch, model, optimizer, scaler, best_eer, tag=f"epoch{epoch}", save_weights=True)
        if dv_eer < best_eer:
            best_eer = dv_eer
            save_checkpoint(save_dir, epoch, model, optimizer, scaler, best_eer, tag="best", save_weights=True)

if __name__ == "__main__":
    main()
