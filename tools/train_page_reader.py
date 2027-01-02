#!/usr/bin/env python3
"""Train hush_engine/detectors/page_reader.py on what tools/prepare_page_reader.py wrote.

    python tools/train_page_reader.py PAGES [MORE PAGES ...] OUT.npz [--check FOLDER] [--rounds 6] [--seed 1] [--start NET.npz]

Needs PyTorch, which the engine itself does not. Nothing is downloaded or sent.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

KINDS = 10
SLOTS, ROWS, FLAGS = 17, 1 << 17, 10
HALF = np.array([1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0], np.int64) << 16
SELF = [0, 3, 4, 5, 6, 7]       # the word itself and its letters


class Block(nn.Module):
    """Neighbours, then the whole page, then the word on its own."""

    def __init__(self, width, heads, apart, drop):
        super().__init__()
        self.n1, self.n2, self.n3 = (nn.LayerNorm(width) for _ in range(3))
        self.near = nn.Conv1d(width, width, 3, padding=apart, dilation=apart)
        self.ask, self.join = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width, bias=False)
        self.up, self.down = nn.Linear(width, 2 * width), nn.Linear(2 * width, width)
        self.heads, self.drop = heads, nn.Dropout(drop)

    def forward(self, x, there, turn):
        b, n, w = x.shape
        gone = ~there[..., None]
        x = x + self.drop(F.relu(self.near(self.n1(x).masked_fill(gone, 0).transpose(1, 2))).transpose(1, 2))
        q, k, v = self.ask(self.n2(x)).view(b, n, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, turn), rotate(k, turn)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=there[:, None, None, :])
        x = x + self.drop(self.join(a.transpose(1, 2).reshape(b, n, w)))
        return x + self.drop(self.down(F.relu(self.up(self.n3(x)))))


def rotate(x, turn):
    c, s = turn
    a, b = x.chunk(2, -1)
    return torch.cat([a * c - b * s, a * s + b * c], -1)


class Reader(nn.Module):
    def __init__(self, table=96, width=192, heads=6, blocks=4, drop=0.1):
        super().__init__()
        self.rows = nn.Embedding(ROWS + 1, table, padding_idx=ROWS)
        nn.init.normal_(self.rows.weight, 0, 0.1)
        self.flags = nn.Linear(FLAGS, width)
        self.into = nn.Linear(table, width)
        self.blocks = nn.ModuleList(Block(width, heads, 1 + i % 3, drop) for i in range(blocks))
        self.last, self.out = nn.LayerNorm(width), nn.Linear(width, KINDS)
        self.drop, self.half = nn.Dropout(drop), width // heads // 2

    def forward(self, rows, flags, there):
        x = self.drop(F.relu(self.into(self.rows(rows).sum(2))) + self.flags(flags))
        at = torch.arange(x.shape[1], device=x.device)[:, None] * torch.exp(-math.log(1000) * torch.arange(self.half, device=x.device) / self.half)
        turn = at.cos(), at.sin()
        for block in self.blocks:
            x = block(x, there, turn)
        return self.out(self.last(x))


class Pages:
    def __init__(self, *folders):
        self.lengths = np.concatenate([np.load(f / "lengths.npy") for f in folders])
        self.first = np.concatenate([[0], np.cumsum(self.lengths)])
        def read(name, kind):
            parts = [np.memmap(f / name, kind, "r") for f in folders]
            return parts[0] if len(parts) == 1 else np.concatenate(parts)
        self.words = read("words", np.uint16).reshape(-1, SLOTS)
        self.flags = read("flags", np.uint8).reshape(len(self.words), -1)
        self.kinds = read("kinds", np.int8)

    def batches(self, r, size=512, words=24576):
        """Pages of about one length together, so that little is padding."""
        cuts = []
        for d in np.flatnonzero(self.lengths):
            a, n = self.first[d], self.lengths[d]
            if n <= size:
                cuts.append((a, n))
            else:
                at = -int(r.integers(0, size // 2)) if r is not None else 0
                while at < n:
                    cuts.append((a + max(at, 0), min(n, at + size) - max(at, 0)))
                    at += size
        order = sorted(range(len(cuts)), key=lambda i: cuts[i][1] + (r.random() * 40 if r is not None else 0))
        groups, now = [], []
        for i in order:
            if now and (len(now) + 1) * max(cuts[i][1], cuts[now[-1]][1]) > words:
                groups.append(now)
                now = []
            now.append(i)
        groups.append(now)
        if r is not None:
            r.shuffle(groups)
        for g in groups:
            yield [cuts[i] for i in g]

    def load(self, cuts, r=None, drop_word=0.25, drop=0.1, no_rules=0.15):
        n = max(c[1] for c in cuts)
        rows, flags = np.full((len(cuts), n, SLOTS), ROWS, np.int64), np.zeros((len(cuts), n, FLAGS), np.float32)
        kinds = np.full((len(cuts), n), -1, np.int64)
        for i, (a, m) in enumerate(cuts):
            x = self.words[a:a + m].astype(np.int64) + HALF
            f = self.flags[a:a + m].astype(np.float32)
            if r is not None:
                away = r.random(m) < drop_word
                x[np.ix_(away, SELF)] = ROWS
                x[r.random(x.shape) < drop] = ROWS
                if r.random() < no_rules:       # so that it learns to read for itself
                    f[:] = 0
                elif r.random() < 0.5:
                    f[r.random(m) < 0.15] = 0
            rows[i, :m], flags[i, :m, :f.shape[1]], kinds[i, :m] = x, f, self.kinds[a:a + m]
            flags[i, :m, -1] = 1
        return rows, flags, kinds


def check(model, pages, device):
    """Loss, private words missed, and ordinary words taken, by words that the rules do not hide."""
    model.eval()
    loss = total = missed = private = taken = plain = 0
    with torch.no_grad():
        for cuts in pages.batches(None):
            rows, flags, kinds = pages.load(cuts)
            z = model(torch.from_numpy(rows).to(device), torch.from_numpy(flags).to(device), torch.from_numpy(kinds != -2).to(device)).float().cpu()
            y = torch.from_numpy(kinds)
            loss += F.cross_entropy(z.view(-1, KINDS), y.view(-1), ignore_index=-1, reduction="sum").item()
            z, seen = z.numpy(), flags[..., :8].max(-1) > 0
            hit = z[..., 1:].max(-1) - z[..., 0] > -2
            total += (kinds >= 0).sum()
            private += ((kinds > 0) & ~seen).sum()
            missed += ((kinds > 0) & ~seen & ~hit).sum()
            plain += ((kinds == 0) & ~seen).sum()
            taken += ((kinds == 0) & ~seen & hit).sum()
    model.train()
    return f"loss {loss / total:.5f}, missed {missed}/{private}, taken {taken}/{plain}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pages", type=Path, nargs="+")
    ap.add_argument("out", type=Path)
    ap.add_argument("--check", type=Path, nargs="*", default=[])
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--table", type=int, default=96)
    ap.add_argument("--rate", type=float, default=1.5e-3)
    ap.add_argument("--start", type=Path, help="go on from this net, as saved by this tool, and not from nothing")
    ap.add_argument("--steps", type=int, default=0, help="stop early, to see how fast it is")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    r = np.random.default_rng(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    pages, tests = Pages(*args.pages), [(f.name, Pages(f)) for f in args.check]
    model = Reader(args.table, args.width, args.width // 32, args.blocks).to(device)
    if args.start:
        with np.load(args.start) as f:
            model.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} million numbers, {len(pages.words) / 1e6:.1f} million words", flush=True)
    per_round = sum(1 for _ in pages.batches(np.random.default_rng(0)))
    steps = args.rounds * per_round
    table = [model.rows.weight]
    rest = [p for p in model.parameters() if p is not model.rows.weight]
    opt = torch.optim.AdamW([{"params": table, "weight_decay": 0}, {"params": rest, "weight_decay": 0.02}], lr=args.rate, betas=(0.9, 0.98))
    slow = {k: v.detach().clone() for k, v in model.state_dict().items()}
    step, began = 0, time.time()
    from concurrent.futures import ThreadPoolExecutor
    for n in range(args.rounds):
        seeds = np.random.default_rng(args.seed * 100 + n)
        groups, heavy, words = list(pages.batches(r)), 0.0, 0
        with ThreadPoolExecutor(3) as pool:
            waiting = []
            todo = iter(groups)

            def more():
                g = next(todo, None)
                if g is not None:
                    waiting.append(pool.submit(pages.load, g, np.random.default_rng(int(seeds.integers(1 << 40)))))
            for _ in range(6):
                more()
            while waiting:
                rows, flags, kinds = waiting.pop(0).result()
                more()
                step += 1
                speed = min(1, step / 400) * (1 + math.cos(math.pi * min(1, step / steps))) / 2
                for group in opt.param_groups:
                    group["lr"] = args.rate * speed
                there = torch.from_numpy(flags[..., -1] > 0).to(device)
                with torch.autocast(device, torch.float16, enabled=False):
                    z = model(torch.from_numpy(rows).to(device), torch.from_numpy(flags).to(device), there)
                    loss = F.cross_entropy(z.view(-1, KINDS), torch.from_numpy(kinds).to(device).view(-1), ignore_index=-1, label_smoothing=0.01)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if step % 10 == 0:
                    with torch.no_grad():
                        keep = min(0.99, step / (step + 100))
                        for k, v in model.state_dict().items():
                            slow[k].mul_(keep).add_(v, alpha=1 - keep)
                words += int((kinds >= 0).sum())
                if step % 100 == 0:
                    heavy += loss.item()
                    print(f"{step}/{steps} loss {loss.item():.4f}, {words / (time.time() - began + 1e-9) / 1000 if n == 0 else 0:.0f} thousand words a second", flush=True)
                if args.steps and step >= args.steps:
                    return
        now = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(slow)
        for name, t in tests:
            print(f"round {n + 1} {name}: {check(model, t, device)}", flush=True)
        np.savez(args.out, **{k: v.cpu().numpy() for k, v in slow.items()})
        model.load_state_dict(now)
    print(f"{(time.time() - began) / 60:.0f} minutes")


if __name__ == "__main__":
    sys.exit(main())
