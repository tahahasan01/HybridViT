"""
Lightweight HybridViT training script for CIFAR-10/100 to produce real metrics and confusion matrices.

Outputs
- logs/metrics.csv with columns: epoch,train_acc,val_acc,train_loss,val_loss
- logs/confusion_matrix_<dataset>.npy saved after final epoch

Usage examples (PowerShell):
  python train_hybridvit.py --dataset cifar10 --epochs 5 --batch-size 128
  python train_hybridvit.py --dataset cifar100 --epochs 5 --batch-size 128

Note: This is a compact approximation of the paper architecture for quick runs.
It includes:
- CNN branch (four stages)
- ViT-style branch (patch embedding + Transformer encoder)
- Cross-attention fusion (ViT queries over CNN keys/values)
- Multi-scale pooling and fusion

Keep epochs small for smoke tests; increase for stronger accuracy if resources allow.
"""

from __future__ import annotations

import argparse
import pathlib
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from sklearn.metrics import confusion_matrix

# -------------------------
# Model components
# -------------------------

class BasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.down = None
        if in_ch != out_ch or stride != 1:
            self.down = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.down is not None:
            identity = self.down(identity)
        out = F.relu(out + identity)
        return out


class CNNBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.stage1 = BasicBlock(64, 96, stride=1)   # 32x32
        self.stage2 = BasicBlock(96, 128, stride=2)  # 16x16
        self.stage3 = BasicBlock(128, 160, stride=2) # 8x8
        self.stage4 = BasicBlock(160, 192, stride=2) # 4x4

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        x = self.stem(x)
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return f1, f2, f3, f4


class PatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 4, in_chans: int = 3, embed_dim: int = 192):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)  # (B, C, H/ps, W/ps)
        x = x.flatten(2).transpose(1, 2)  # (B, N, C)
        return x


class ViTBranch(nn.Module):
    def __init__(self, embed_dim: int = 192, depth: int = 4, num_heads: int = 3, mlp_ratio: float = 2.0):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=0.1,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.pos_embed = None  # learned positional encoding could be added if desired

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, C)
        return self.encoder(x)


class CrossAttention(nn.Module):
    def __init__(self, dim: int = 192, num_heads: int = 3):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.ln = nn.LayerNorm(dim)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(q, kv, kv)
        out = self.ln(attn_out + q)
        return out


class HybridViTLight(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.cnn = CNNBranch()
        self.patch = PatchEmbed(patch_size=4, in_chans=3, embed_dim=192)
        self.vit = ViTBranch(embed_dim=192, depth=4, num_heads=3, mlp_ratio=2.0)
        self.cross = CrossAttention(dim=192, num_heads=3)
        # Project multi-scale CNN features to common channel dim before fusion
        self.cnn_projs = nn.ModuleList([
            nn.Conv2d(96, 192, 1),
            nn.Conv2d(128, 192, 1),
            nn.Conv2d(160, 192, 1),
            nn.Conv2d(192, 192, 1),
        ])
        self.head = nn.Linear(192 * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # CNN multi-scale features
        f1, f2, f3, f4 = self.cnn(x)
        # Project each stage to common dim then global-mean-pool -> (B, 4, 192)
        pooled = []
        for feat, proj in zip((f1, f2, f3, f4), self.cnn_projs):
            pooled.append(proj(feat).mean(dim=[2, 3]))
        cnn_tokens = torch.stack(pooled, dim=1)
        # ViT tokens
        vit_tokens = self.patch(x)  # (B, N, 192)
        vit_tokens = self.vit(vit_tokens)  # (B, N, 192)
        # Cross-attention: ViT queries over CNN tokens (keys/values)
        fused = self.cross(vit_tokens, cnn_tokens)  # (B, N, 192)
        # Pool fused ViT tokens and pooled CNN tokens, then concatenate
        fused_token = fused.mean(dim=1)
        cnn_token = cnn_tokens.mean(dim=1)
        out = torch.cat([fused_token, cnn_token], dim=-1)
        return self.head(out)


# -------------------------
# Training / evaluation
# -------------------------

def get_data(dataset: str, batch_size: int, num_workers: int = 2):
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        normalize,
    ])
    test_tf = T.Compose([T.ToTensor(), normalize])

    if dataset == "cifar10":
        ds_train = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=train_tf)
        ds_test = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=test_tf)
        num_classes = 10
    elif dataset == "cifar100":
        ds_train = torchvision.datasets.CIFAR100(root="./data", train=True, download=True, transform=train_tf)
        ds_test = torchvision.datasets.CIFAR100(root="./data", train=False, download=True, transform=test_tf)
        num_classes = 100
    else:
        raise ValueError("dataset must be cifar10 or cifar100")

    train_loader = torch.utils.data.DataLoader(ds_train, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(ds_test, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader, num_classes


def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        total_acc += accuracy(logits, targets) * images.size(0)
    total_samples = len(loader.dataset)
    return total_loss / total_samples, total_acc / total_samples


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            loss = F.cross_entropy(logits, targets)
            total_loss += loss.item() * images.size(0)
            total_acc += accuracy(logits, targets) * images.size(0)
            all_preds.append(logits.argmax(dim=1).cpu())
            all_targets.append(targets.cpu())
    total_samples = len(loader.dataset)
    val_loss = total_loss / total_samples
    val_acc = total_acc / total_samples
    preds = torch.cat(all_preds).numpy()
    targets = torch.cat(all_targets).numpy()
    return val_loss, val_acc, preds, targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cifar10", "cifar100"], default="cifar10")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader, num_classes = get_data(args.dataset, args.batch_size, args.num_workers)
    model = HybridViTLight(num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    logs_dir = pathlib.Path("./logs")
    logs_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = logs_dir / "metrics.csv"

    # write header
    with metrics_path.open("w") as f:
        f.write("epoch,train_acc,val_acc,train_loss,val_loss\n")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_acc, preds, targets = evaluate(model, test_loader, device)
        scheduler.step()
        with metrics_path.open("a") as f:
            f.write(f"{epoch},{train_acc:.4f},{val_acc:.4f},{train_loss:.4f},{val_loss:.4f}\n")
        print(f"Epoch {epoch}/{args.epochs} | train_acc={train_acc:.4f} val_acc={val_acc:.4f} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")

    # Confusion matrix on test set
    cm = confusion_matrix(targets, preds)
    cm_path = logs_dir / f"confusion_matrix_{args.dataset}.npy"
    np.save(cm_path, cm)
    print(f"Saved metrics to {metrics_path} and confusion matrix to {cm_path}")


if __name__ == "__main__":
    main()
