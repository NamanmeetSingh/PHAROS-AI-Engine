"""
compare_experiments.py
-----------------------
Runs the full grid of {frontend} x {architecture} x {loss} as separate short
training runs and tabulates dev EER, so you can pick the best combo before
committing to a long final training run.

This calls train.main()-equivalent logic directly (not via subprocess) so
all runs share one Python process / one cached dataset index.

Usage:
    python compare_experiments.py \
        --train_protocol ... --train_audio_dir ... \
        --dev_protocol ... --dev_audio_dir ... \
        --epochs 5   # short sweep; re-run best combo with more epochs after
"""

import argparse
import csv
import itertools
import time

import torch
from torch.utils.data import DataLoader

from data_utils import parse_protocol
from dataset import RollingWindowSpoofDataset, collate_batch
from features import build_frontend
from model import build_model
from losses import build_loss
from train import build_class_balanced_sampler, evaluate


def run_one(frontend_name, arch, loss_name, train_ds, dev_ds, args, device):
    sampler = build_class_balanced_sampler(train_ds)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, collate_fn=collate_batch, drop_last=True,
    )
    dev_loader = DataLoader(
        dev_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_batch,
    )

    frontend = build_frontend(frontend_name).to(device)
    model = build_model(arch, embed_dim=args.embed_dim).to(device)
    loss_fn = build_loss(loss_name, embed_dim=args.embed_dim).to(device)

    params = list(model.parameters()) + list(loss_fn.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)

    for epoch in range(1, args.epochs + 1):
        model.train(); loss_fn.train()
        for wavs, labels in train_loader:
            wavs, labels = wavs.to(device), labels.to(device)
            optimizer.zero_grad()
            feats = frontend(wavs)
            emb = model(feats)
            loss, _ = loss_fn(emb, labels)
            loss.backward()
            optimizer.step()

    eer = evaluate(model, frontend, loss_fn, dev_loader, device, loss_name)
    return eer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_protocol", required=True)
    p.add_argument("--train_audio_dir", required=True)
    p.add_argument("--dev_protocol", required=True)
    p.add_argument("--dev_audio_dir", required=True)
    p.add_argument("--frontends", nargs="+", default=["lfcc", "cqt"])
    p.add_argument("--archs", nargs="+", default=["resnet18", "resnet34"])
    p.add_argument("--losses", nargs="+", default=["am", "oc"])
    p.add_argument("--embed_dim", type=int, default=128)
    p.add_argument("--epochs", type=int, default=5, help="short sweep epochs")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--out_csv", default="comparison_results.csv")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_utts = parse_protocol(args.train_protocol, args.train_audio_dir)
    dev_utts = parse_protocol(args.dev_protocol, args.dev_audio_dir)
    train_ds = RollingWindowSpoofDataset(train_utts)
    dev_ds = RollingWindowSpoofDataset(dev_utts)

    results = []
    for frontend_name, arch, loss_name in itertools.product(args.frontends, args.archs, args.losses):
        if frontend_name == "cqt":
            try:
                import nnAudio  # noqa
            except ImportError:
                print(f"skipping {frontend_name}: nnAudio not installed (pip install nnAudio)")
                continue
        print(f"=== running frontend={frontend_name} arch={arch} loss={loss_name} ===")
        t0 = time.time()
        eer = run_one(frontend_name, arch, loss_name, train_ds, dev_ds, args, device)
        dt = time.time() - t0
        print(f"    dev EER = {eer:.2f}%  ({dt:.1f}s)")
        results.append({"frontend": frontend_name, "arch": arch, "loss": loss_name,
                         "dev_eer_pct": eer, "seconds": dt})

    results.sort(key=lambda r: r["dev_eer_pct"])
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frontend", "arch", "loss", "dev_eer_pct", "seconds"])
        writer.writeheader()
        writer.writerows(results)

    print("\nranked results (best first):")
    for r in results:
        print(f"  {r['frontend']:6s} {r['arch']:9s} {r['loss']:3s} -> EER {r['dev_eer_pct']:.2f}%")
    print(f"\nfull results written to {args.out_csv}")


if __name__ == "__main__":
    main()
