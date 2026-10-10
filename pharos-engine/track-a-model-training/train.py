"""
train.py
--------
Full training loop, parameterized so you can sweep frontend / architecture /
loss from the command line (feeds compare_experiments.py).

Example:
    python train.py \
        --train_protocol ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt \
        --train_audio_dir ASVspoof2019_LA_train/flac \
        --dev_protocol   ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt \
        --dev_audio_dir  ASVspoof2019_LA_dev/flac \
        --frontend lfcc --arch resnet34 --loss oc \
        --epochs 30 --batch_size 32 --lr 3e-4 \
        --out resnet34_lfcc_vishing.pth
"""

import argparse
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from data_utils import parse_protocol
from dataset import RollingWindowSpoofDataset, collate_batch
from features import build_frontend
from model import build_model
from losses import build_loss
from metrics import compute_eer


def build_class_balanced_sampler(dataset: RollingWindowSpoofDataset) -> WeightedRandomSampler:
    """ASVspoof train sets are heavily spoof-skewed (many more spoof trials
    than bonafide). Without reweighting, the model learns to just predict
    'spoof' and looks falsely good on accuracy. Weight inversely to class
    frequency so each minibatch sees a roughly even mix."""
    labels = [dataset.utterances[u_idx].label for u_idx, _ in dataset._index]
    if not labels:
        raise ValueError(
            "Dataset produced 0 windows — check protocol/audio_dir paths and "
            "file extension (parse_protocol defaults to .flac)."
        )
    labels = np.array(labels, dtype=np.int64)
    class_counts = np.bincount(labels, minlength=2)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


def evaluate(model, frontend, loss_fn, loader, device, loss_name: str):
    model.eval()
    frontend.eval()
    loss_fn.eval()
    bonafide_scores, spoof_scores = [], []
    with torch.no_grad():
        for wavs, labels in loader:
            wavs, labels = wavs.to(device), labels.to(device)
            feats = frontend(wavs)
            emb = model(feats)
            _, out = loss_fn(emb, labels)

            if loss_name == "am":
                # bonafide-class logit as the detection score
                scores = out[:, 1]
            else:
                scores = out  # oc-softmax already returns a scalar cosine score

            scores = scores.cpu().numpy()
            labels_np = labels.cpu().numpy()
            bonafide_scores.append(scores[labels_np == 1])
            spoof_scores.append(scores[labels_np == 0])

    bonafide_scores = np.concatenate(bonafide_scores) if bonafide_scores else np.array([])
    spoof_scores = np.concatenate(spoof_scores) if spoof_scores else np.array([])
    if len(bonafide_scores) == 0 or len(spoof_scores) == 0:
        return float("nan")
    return compute_eer(bonafide_scores, spoof_scores) * 100  # as %


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_protocol", required=True)
    p.add_argument("--train_audio_dir", required=True)
    p.add_argument("--dev_protocol", required=True)
    p.add_argument("--dev_audio_dir", required=True)
    p.add_argument("--frontend", default="lfcc", choices=["lfcc", "cqt"])
    p.add_argument("--arch", default="resnet34", choices=["resnet18", "resnet34"])
    p.add_argument("--loss", default="am", choices=["am", "oc"])
    p.add_argument("--embed_dim", type=int, default=128)
    p.add_argument("--window_sec", type=float, default=1.0)
    p.add_argument("--hop_sec", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--out", default="resnet34_lfcc_vishing.pth")
    p.add_argument("--amp", action="store_true", help="use mixed precision")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_utts = parse_protocol(args.train_protocol, args.train_audio_dir)
    dev_utts = parse_protocol(args.dev_protocol, args.dev_audio_dir)
    print(f"train utterances: {len(train_utts)} | dev utterances: {len(dev_utts)}")

    train_ds = RollingWindowSpoofDataset(train_utts, window_sec=args.window_sec, hop_sec=args.hop_sec)
    dev_ds = RollingWindowSpoofDataset(dev_utts, window_sec=args.window_sec, hop_sec=args.hop_sec)
    print(f"train windows: {len(train_ds)} | dev windows: {len(dev_ds)}")

    sampler = build_class_balanced_sampler(train_ds)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, collate_fn=collate_batch, drop_last=True,
    )
    dev_loader = DataLoader(
        dev_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_batch,
    )

    frontend = build_frontend(args.frontend).to(device)
    model = build_model(args.arch, embed_dim=args.embed_dim).to(device)
    loss_fn = build_loss(args.loss, embed_dim=args.embed_dim).to(device)

    params = list(model.parameters()) + list(loss_fn.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)

    best_eer = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_fn.train()
        t0 = time.time()
        running_loss = 0.0

        for wavs, labels in train_loader:
            wavs, labels = wavs.to(device), labels.to(device)
            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=args.amp):
                feats = frontend(wavs)
                emb = model(feats)
                loss, _ = loss_fn(emb, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()

        scheduler.step()
        avg_loss = running_loss / max(len(train_loader), 1)
        eer = evaluate(model, frontend, loss_fn, dev_loader, device, args.loss)
        dt = time.time() - t0
        print(f"epoch {epoch:03d} | loss {avg_loss:.4f} | dev EER {eer:.2f}% | {dt:.1f}s")

        if eer < best_eer:
            best_eer = eer
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "loss_state_dict": loss_fn.state_dict(),
                    "config": vars(args),
                    "dev_eer": eer,
                },
                args.out,
            )
            print(f"  -> new best (EER {eer:.2f}%), saved to {args.out}")

    print(f"training done. best dev EER: {best_eer:.2f}%. weights: {args.out}")


if __name__ == "__main__":
    main()
