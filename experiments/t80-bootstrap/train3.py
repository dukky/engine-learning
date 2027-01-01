"""Policy nets with parts on top of train2.py's (MCNET4 files; the engine's `More` in gumbel-search/src/mcnet.rs has the same parts).

  l2c     second layers: 1, or 4 by number of men (up to 12, 18, 25, more)
  heads   policy heads: 1, 4 (by men as well) or 6 (by kind of the piece that moves)
  rel     relation rows (chesscore::relation, 75,040) added to the second layer's outputs before their activation
  third   a third layer h2 -> h2
  moves   bits: which of the four rows of chesscore::moverow a move has besides its own (1 what it takes, 2 where it lands, 4 what it hits, 8 what it leaves);
          they see the first `mcols` of the h2 hidden units

This file holds the reference in PyTorch: the net, its loss, evaluation and export. `cuda/policy/train_policy.py` trains it with its kernels
and is checked against this one (`cuda/policy/check4.py`); it runs on a CPU too. Records: `convert unpack .. full` (768 bytes); 384 are enough without `rel` and `moves`.
"""
import struct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from train import NPOL
from train2 import Net, decode

SIDE, RELS, REL_MAX = 37520, 75040, 126
PARTS = ((0, 6), (2304, 8), (5376, 7), (8064, 8))  # first row and number of states of each part
MOVE_ROWS = 11136


def classes(raw):
    """Class of each record by its number of men."""
    nib = raw[:, :32]
    men = ((nib & 15) > 0).sum(1) + ((nib >> 4) > 0).sum(1)
    return (men > 12).long() + (men > 18).long() + (men > 25).long()


def relation_rows(raw):
    """[batch, 126] rows, RELS where there is none."""
    w = raw[:, 384:640].contiguous().view(torch.int16).long() & 0xFFFF
    k = torch.arange(REL_MAX, device=raw.device)
    return torch.where(k < w[:, 0:1], w[:, 2:] + (k >= w[:, 1:2]) * SIDE, RELS)


def move_kinds(raw):
    """Kind (0 pawn .. 5 king) of the piece of each move slot; 0 for an empty slot."""
    nib = raw[:, :32].long()
    pc = torch.stack([nib & 15, nib >> 4], 2).reshape(len(raw), 64)
    code = raw[:, 64:192].contiguous().view(torch.int16).long() & 0xFFFF
    return torch.where(code == 0xFFFF, 0, torch.gather(pc, 1, code & 63) - 1)


def move_rows(raw, mask):
    """[batch, 64, parts] rows; 0 for an empty slot."""
    code = raw[:, 64:192].contiguous().view(torch.int16).long() & 0xFFFF
    fact = raw[:, 640:768].contiguous().view(torch.int16).long() & 0xFFFF
    kind, ok, out = move_kinds(raw), code != 0xFFFF, []
    for i, (first, n) in enumerate(PARTS):
        if mask >> i & 1:
            sq = code & 63 if i == 3 else code >> 6 & 63
            out.append(torch.where(ok, first + (kind * n + (fact >> 3 * i & 7)) * 64 + sq, 0))
    return torch.stack(out, 2)


class Net4(Net):
    def __init__(self, h1, h2, l2c=1, heads_n=1, rel=False, third=False, moves=0, mcols=64):
        super().__init__("fine", 1, h1, h2)
        assert l2c in (1, 4) and heads_n in (1, 4, 6)
        self.l2c, self.heads_n, self.rel_on, self.third, self.moves, self.mcols = l2c, heads_n, rel, third, moves, mcols if moves else 0
        # the classes and kinds start alike
        self.l2.weight = nn.Parameter(self.l2.weight.data.repeat(l2c, 1))      # [l2c * h2, h1]
        self.l2.bias = nn.Parameter(self.l2.bias.data.repeat(l2c))
        self.pol.weight = nn.Parameter(self.pol.weight.data.repeat(heads_n, 1))  # [heads * NPOL, h2]
        self.pol.bias = nn.Parameter(self.pol.bias.data.repeat(heads_n))
        if rel:
            self.rel = nn.Parameter(torch.zeros(RELS, h2))
        if moves:
            self.mv = nn.Parameter(torch.zeros(MOVE_ROWS, mcols))
        if third:
            self.l3 = nn.Linear(h2, h2)
            nn.init.eye_(self.l3.weight); nn.init.zeros_(self.l3.bias)
        self.sum_rows = True

    def hidden(self, raw, base, thr):
        a, cl, h2 = F.relu(self.sums(base, thr)), classes(raw), self.h2
        if self.l2c == 1:
            z = self.l2(a)
        else:
            z = torch.zeros(len(raw), h2, device=raw.device)
            for c in range(self.l2c):
                i = (cl == c).nonzero()[:, 0]
                z = z.index_put((i,), F.linear(a[i], self.l2.weight[c * h2:(c + 1) * h2], self.l2.bias[c * h2:(c + 1) * h2]))
        if self.rel_on:
            z = z + F.embedding_bag(relation_rows(raw), torch.cat([self.rel, self.rel.new_zeros(1, h2)]), mode="sum")
        h = F.relu(z)
        return F.relu(self.l3(h)) if self.third else h

    def loss(self, raw):
        """Loss of each position, and the logits of its move slots."""
        base, thr, head, probs, _ = decode(raw[:, :384], raw.device, 1.0)
        h, ok = self.hidden(raw, base, thr), head >= 0
        off = classes(raw)[:, None] if self.heads_n == 4 else move_kinds(raw) if self.heads_n == 6 else 0
        j = head.clamp(min=0) + off * NPOL
        w = F.embedding(j, self.pol.weight)
        g = torch.einsum("bmk,bk->bm", w, h) + self.pol.bias[j]
        if self.moves:
            g = g + torch.einsum("bmk,bk->bm", F.embedding(move_rows(raw, self.moves), self.mv).sum(2), h[:, :self.mcols])
        g = g.masked_fill(~ok, -1e9)
        t = probs * ok
        t = t / t.sum(1, keepdim=True).clamp(min=1e-9)
        return -(t * F.log_softmax(g, 1)).sum(1), g


@torch.no_grad()
def evaluate4(net, val, device, batch=2048):
    ls, top = [], []
    for i in range(0, len(val), batch):
        l, g = net.loss(torch.from_numpy(np.array(val[i:i + batch])).to(device))
        ls.append(l.cpu().numpy()); top.append((g.argmax(1) == 0).cpu().numpy())
    ply = np.array(val[:, 58:60]).copy().view(np.uint16)[:, 0]
    t, l = np.concatenate(top), np.concatenate(ls)
    return {"top1": round(float(t.mean()), 4), "top1_20_80": round(float(t[(ply >= 20) & (ply < 80)].mean()), 4), "ploss": round(float(l.mean()), 4)}


def export4(net, path):
    import os
    n = lambda t: t.detach().cpu().float().numpy().astype("<f4").tobytes()
    with open(path + ".tmp", "wb") as f:
        f.write(b"MCNET4\0\0" + struct.pack("<10I", 2, 1, net.h1, net.h2, net.l2c, net.heads_n, int(net.rel_on), int(net.third), net.moves, net.mcols))
        w = net.base[:768].repeat(net.nthr // 768, 1) + net.thr + net.mid[net.mid_of[:-1]]
        f.write(n(torch.cat([w, net.base[768:]]))); f.write(n(net.b1))
        for c in range(net.l2c):
            f.write(n(net.l2.weight[c * net.h2:(c + 1) * net.h2].T.contiguous()))
        f.write(n(net.l2.bias))
        if net.rel_on:
            f.write(n(net.rel))
        if net.third:
            f.write(n(net.l3.weight.T.contiguous())); f.write(n(net.l3.bias))
        f.write(n(net.pol.weight.T.contiguous())); f.write(n(net.pol.bias))
        if net.moves:
            f.write(n(net.mv))
    os.replace(path + ".tmp", path)
