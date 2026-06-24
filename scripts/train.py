from pathlib import Path
import argparse
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.metrics import auc, precision_recall_curve, precision_score, recall_score, roc_auc_score

from mgkdti import MGKDTI
from mgkdti.data import canonical_dataset, load_dataset, pack_batch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def iter_batches(samples, batch_size, shuffle=False):
    indices = np.arange(len(samples))
    if shuffle:
        np.random.shuffle(indices)
    for start in range(0, len(indices), batch_size):
        batch_ids = indices[start : start + batch_size]
        yield [samples[i] for i in batch_ids]


def train_epoch(model, samples, optimizer, batch_size, device):
    model.train()
    total_loss = 0.0

    for batch_samples in iter_batches(samples, batch_size, shuffle=True):
        batch = pack_batch(batch_samples, device)
        loss = model.training_loss(batch)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10)
        optimizer.step()

        total_loss += float(loss.item())

    return total_loss


@torch.no_grad()
def test_epoch(model, samples, batch_size, device):
    model.eval()
    true_labels = []
    pred_labels = []
    pred_scores = []

    for batch_samples in iter_batches(samples, batch_size, shuffle=False):
        batch = pack_batch(batch_samples, device)
        labels, scores = model.predict_proba(batch)
        scores = scores.cpu().numpy()
        labels = labels.cpu().numpy()

        true_labels.extend(labels.tolist())
        pred_labels.extend(np.argmax(scores, axis=1).tolist())
        pred_scores.extend(scores[:, 1].tolist())

    precision = precision_score(true_labels, pred_labels)
    recall = recall_score(true_labels, pred_labels)
    pr_x, pr_y, _ = precision_recall_curve(true_labels, pred_scores)
    return {
        "auc_roc": roc_auc_score(true_labels, pred_scores),
        "auc_pr": auc(pr_y, pr_x),
        "precision": precision,
        "recall": recall,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="Human")
    parser.add_argument("--data-root", default=str(ROOT / "data" / "processed"))
    parser.add_argument("--output-dir", default=str(ROOT / "outputs"))
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.07)
    parser.add_argument("--lr-decay", type=float, default=0.5)
    parser.add_argument("--decay-interval", type=int, default=5)
    parser.add_argument("--gnn-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    dataset = canonical_dataset(args.dataset)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = torch.device(args.device)
    train_set, test_set = load_dataset(args.data_root, dataset)

    model = MGKDTI(
        device=device,
        gnn_layers=args.gnn_layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    log_path = output_dir / f"{dataset}_metrics.tsv"
    model_path = output_dir / f"{dataset}_best.pt"
    best_auc = 0.0

    header = "epoch\ttime_sec\ttrain_loss\tauc_roc\tauc_pr\tprecision\trecall"
    log_path.write_text(header + "\n", encoding="utf-8")
    print(header)

    start_time = time.perf_counter()
    for epoch in range(1, args.epochs):
        if epoch % args.decay_interval == 0:
            optimizer.param_groups[0]["lr"] *= args.lr_decay

        loss = train_epoch(model, train_set, optimizer, args.batch_size, device)
        metrics = test_epoch(model, test_set, args.batch_size, device)
        elapsed = time.perf_counter() - start_time

        row = (
            f"{epoch}\t{elapsed:.2f}\t{loss:.6f}\t"
            f"{metrics['auc_roc']:.6f}\t{metrics['auc_pr']:.6f}\t"
            f"{metrics['precision']:.6f}\t{metrics['recall']:.6f}"
        )
        print(row)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(row + "\n")

        if metrics["auc_roc"] > best_auc:
            best_auc = metrics["auc_roc"]
            torch.save(model.state_dict(), model_path)


if __name__ == "__main__":
    main()
