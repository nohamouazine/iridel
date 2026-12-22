import math

import torch
import torch.utils.checkpoint
import torch.nn as nn
import torch.nn.functional as F

CONFIGS = {
    "nano": (384, 6, 6),
    "nano-profond": (256, 14, 4),
    "nano-large": (480, 4, 6),
    "small": (640, 10, 10),
    "base": (768, 12, 12),
    "medium": (1024, 24, 16),
}


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope_tables(context, head_dim, device, base=10000.0):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    angles = torch.outer(torch.arange(context, device=device).float(), inv)
    return angles.cos(), angles.sin()


def rotate(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, heads, qk_norm=False, parallel=False, dropout=0.0, kv_heads=0):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads or heads
        assert heads % self.kv_heads == 0, "le nombre de têtes doit être un multiple du nombre de groupes"
        self.drop = nn.Dropout(dropout) if dropout else nn.Identity()
        self.parallel = parallel
        self.qn = RMSNorm(d // heads) if qk_norm else None
        self.kn = RMSNorm(d // heads) if qk_norm else None
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.hd = d // heads
        self.qkv = nn.Linear(d, d + 2 * self.kv_heads * self.hd, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        hidden = 64 * math.ceil(8 * d / 3 / 64)
        self.gate_up = nn.Linear(d, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def attend(self, h, cos, sin):
        b, t, d = h.shape
        kvd = self.kv_heads * self.hd
        q, k, v = self.qkv(h).split((d, kvd, kvd), dim=-1)
        q = q.view(b, t, self.heads, self.hd).transpose(1, 2)
        k = k.view(b, t, self.kv_heads, self.hd).transpose(1, 2)
        v = v.view(b, t, self.kv_heads, self.hd).transpose(1, 2)
        if self.qn is not None:
            q, k = self.qn(q), self.kn(k)
        q, k = rotate(q, cos[:t], sin[:t]), rotate(k, cos[:t], sin[:t])
        if self.kv_heads != self.heads:
            k = k.repeat_interleave(self.heads // self.kv_heads, dim=1)
            v = v.repeat_interleave(self.heads // self.kv_heads, dim=1)
        q, k = q.to(v.dtype), k.to(v.dtype)
        a = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous(), is_causal=True)
        return self.out(a.transpose(1, 2).reshape(b, t, d))

    def forward(self, x, cos, sin):
        if self.parallel:
            h = self.norm1(x)
            gate, up = self.gate_up(h).chunk(2, dim=-1)
            return x + self.drop(self.attend(h, cos, sin)) + self.drop(self.down(F.silu(gate) * up))
        x = x + self.drop(self.attend(self.norm1(x), cos, sin))
        gate, up = self.gate_up(self.norm2(x)).chunk(2, dim=-1)
        return x + self.drop(self.down(F.silu(gate) * up))


class Vertigo2(nn.Module):
    def __init__(self, vocab, d=768, layers=12, heads=12, context=1024, qk_norm=False, mtp=False, repeat=1,
                 untied=False, ngram=0, parallel=False, rope_base=10000.0, dropout=0.0, kv_heads=0):
        super().__init__()
        self.kv_heads = kv_heads or heads
        self.checkpoint = False
        self.vocab, self.context, self.heads, self.rope_base = vocab, context, heads, rope_base
        self.head = nn.Linear(d, vocab, bias=False) if untied else None
        self.ngram = nn.Embedding(ngram, d) if ngram else None
        self.ngram_size = ngram
        self.repeat = repeat
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, heads, qk_norm, parallel, dropout, kv_heads) for _ in range(layers))
        self.norm = RMSNorm(d)
        self.mtp = None
        if mtp:
            self.mtp = nn.ModuleDict({"h": RMSNorm(d), "e": RMSNorm(d), "mix": nn.Linear(2 * d, d, bias=False),
                                      "block": Block(d, heads, qk_norm), "norm": RMSNorm(d)})
        self.apply(self._init)
        for block in self.blocks:
            nn.init.normal_(block.out.weight, std=0.02 / math.sqrt(2 * layers))
            nn.init.normal_(block.down.weight, std=0.02 / math.sqrt(2 * layers))
        self.register_buffer("cos", None, persistent=False)
        self.register_buffer("sin", None, persistent=False)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, ids, hidden=False, ahead=False):
        if self.cos is None or self.cos.device != ids.device:
            self.cos, self.sin = rope_tables(self.context, self.tok.embedding_dim // self.heads, ids.device, self.rope_base)
        x = self.tok(ids)
        if self.ngram is not None:
            prev = torch.cat((torch.zeros_like(ids[:, :1]), ids[:, :-1]), dim=1)
            x = x + self.ngram((prev * 1_000_003 + ids) % self.ngram_size)
        for block in self.blocks:
            for _ in range(self.repeat):
                if self.checkpoint and self.training and torch.is_grad_enabled():
                    x = torch.utils.checkpoint.checkpoint(block, x, self.cos, self.sin, use_reentrant=False)
                else:
                    x = block(x, self.cos, self.sin)
        if hidden:
            return self.norm(x)
        logits = self.head(self.norm(x)) if self.head is not None else self.norm(x) @ self.tok.weight.T
        if not ahead or self.mtp is None:
            return logits
        p = self.mtp
        y = p["mix"](torch.cat((p["h"](x[:, :-1]), p["e"](self.tok(ids[:, 1:]))), dim=-1))
        y = p["block"](y, self.cos, self.sin)
        return logits, p["norm"](y) @ self.tok.weight.T

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, ids, max_new=200, temperature=0.7, top_p=0.9, stop=(), repeat_penalty=1.0, repeat_window=64):
        out = list(ids)
        device = self.tok.weight.device
        for _ in range(max_new):
            window = torch.tensor([out[-self.context:]], device=device)
            logits = self(window)[0, -1].float()
            if repeat_penalty != 1.0 and len(out) > len(ids):
                recent = torch.tensor(sorted(set(out[len(ids):][-repeat_window:])), device=device)
                seen_logits = logits[recent]
                logits[recent] = torch.where(seen_logits > 0, seen_logits / repeat_penalty, seen_logits * repeat_penalty)
            if temperature <= 0:
                nxt = int(logits.argmax())
            else:
                probs = torch.softmax(logits / temperature, -1)
                sorted_p, order = probs.sort(descending=True)
                keep = sorted_p.cumsum(0) - sorted_p < top_p
                sorted_p = sorted_p * keep
                nxt = int(order[torch.multinomial(sorted_p / sorted_p.sum(), 1)])
            if nxt in stop:
                break
            out.append(nxt)
        return out[len(ids):]


def build(name, vocab, context=1024, qk_norm=False, mtp=False, repeat=1, untied=False, ngram=0, parallel=False, rope_base=10000.0, dropout=0.0, kv_heads=0):
    d, layers, heads = CONFIGS[name]
    return Vertigo2(vocab, d, layers, heads, context, qk_norm, mtp, repeat, untied, ngram, parallel, rope_base, dropout, kv_heads)


def from_flags(flags, vocab, config="base", context=None):
    return build(flags.get("config", config), vocab, context or int(flags.get("context", 1024)),
                 qk_norm=bool(flags.get("qk_norm")), repeat=int(flags.get("repeat", 1)), untied=bool(flags.get("untied")),
                 ngram=int(flags.get("ngram", 0)), parallel=bool(flags.get("parallel")),
                 rope_base=float(flags.get("rope_base", 10000.0)), kv_heads=int(flags.get("kv_heads", 0)))
