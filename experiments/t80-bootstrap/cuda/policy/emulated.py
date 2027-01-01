"""The arithmetic of kernels.cu in single precision on the processor, for the shape that is trained (heads by kind, four further rows of 64 columns):
one summed table of input rows, logits of the legal moves, sums by lists, the same AdamW formula. For floor4.py and test4.py."""
import math
import torch
from train import NPOL
from train2 import decode
from train3 import move_kinds, move_rows


class Emulated:
    def __init__(s, n):
        s.n, s.t, s.p = n, 0, {k: v.data for k, v in n.named_parameters()}
        s.m = {k: (torch.zeros_like(v), torch.zeros_like(v)) for k, v in s.p.items()}; s.merge()
    def merge(s):
        n = s.n; s.M = torch.cat([n.base.data[:768].repeat(18, 1) + n.mid.data[n.mid_of[:-1]] + n.thr.data, n.base.data[768:], torch.zeros(1, n.h1)])
    def grads(s, r):
        p, n = s.p, s.n
        base, thr, head, probs, _ = decode(r[:, :384], "cpu", 1.0)
        pad = base[:, :32] == 772
        rows = torch.cat([(thr // 768 % 18 * 768 + thr % 768).masked_fill(pad, 13828), torch.where(base[:, 32:] < 772, base[:, 32:] - 768 + 13824, 13828)], 1)
        a = (torch.nn.functional.embedding_bag(rows, s.M, mode="sum") + p["b1"]).clamp(min=0)
        z = torch.addmm(p["l2.bias"], a, p["l2.weight"].T); h = z.clamp(min=0)
        ok = head >= 0; b = ok.nonzero()[:, 0]; j = (head.clamp(min=0) + move_kinds(r) * NPOL)[ok]; mr = move_rows(r, 15)[ok]
        t = probs * ok; t = (t / t.sum(1, keepdim=True).clamp(min=1e-9))[ok]
        w = p["pol.weight"][j]; w = torch.cat([w[:, :64] + p["mv"][mr].sum(1), w[:, 64:]], 1)
        l = (w * h[b]).sum(1) + p["pol.bias"][j]
        m = torch.full((len(r),), -1e30).scatter_reduce(0, b, l, "amax"); e = (l - m[b]).exp(); S = torch.zeros(len(r)).index_add(0, b, e)
        g = (e / S[b] - t) / len(r)
        dz = torch.zeros(len(r), 256).index_add(0, b, w * g[:, None]) * (z > 0); da = (dz @ p["l2.weight"]) * (a > 0)
        G = torch.zeros(13829, n.h1).index_add(0, rows.reshape(-1), da.repeat_interleave(36, 0))[:-1]
        gh = h[b] * g[:, None]
        return {"b1": da.sum(0), "l2.weight": dz.T @ a, "l2.bias": dz.sum(0), "thr": G[:13824], "mid": torch.zeros_like(p["mid"]).index_add(0, n.mid_of[:-1], G[:13824]),
                "base": torch.cat([G[:13824].view(18, 768, -1).sum(0), G[13824:]]), "pol.weight": torch.zeros_like(p["pol.weight"]).index_add(0, j, gh),
                "pol.bias": torch.zeros_like(p["pol.bias"]).index_add(0, j, g), "mv": torch.zeros_like(p["mv"]).index_add(0, mr.reshape(-1), gh[:, :64].repeat_interleave(4, 0))}
    def step(s, g, lr=1e-3):
        s.t += 1
        for k, w in s.p.items():
            m, v = s.m[k]; m += (g[k] - m) * (1 - 0.9); v.mul_(0.999).add_((1 - 0.999) * g[k] * g[k])
            w.mul_(1 - lr * 1e-5).sub_(lr / (1 - 0.9 ** s.t) * m / (v.sqrt() * (1 / math.sqrt(1 - 0.999 ** s.t)) + 1e-8))
        s.merge()
