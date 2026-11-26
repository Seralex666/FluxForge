"""Referenzrechnung für einen winzigen Z-Image-Transformer (nur numpy).

Bildet `diffusers/models/transformers/transformer_z_image.py` (Basis-Modus, ein Bild)
Schritt für Schritt nach – inklusive Auffüllen auf Vielfache von 32 und der
Positions-IDs – und schreibt Gewichte (Comfy-Namen), Eingaben und Ausgabe nach
crates/engine/tests/data/zimage_tiny.safetensors. Der Rust-Test `zimage_matches_reference`
vergleicht damit.

Aufruf: python3 -I tools/zimage_reference.py
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

rng = np.random.default_rng(1234)
DIM, HEADS, LAYERS, REFINER, CAP = 64, 2, 2, 2, 48
HD = DIM // HEADS
AXES = [8, 12, 12]
THETA = 256.0
EPS = 1e-5
ADA = min(DIM, 256)
HID = int(DIM / 3 * 8)
SEQ = 32
W = {}


def p(name, *shape, scale=0.2):
    W[name] = (rng.standard_normal(shape) * scale).astype(np.float32)
    return W[name]


def ones_ish(name, n):
    W[name] = (1.0 + rng.standard_normal(n) * 0.1).astype(np.float32)
    return W[name]


def block(prefix, modulated):
    ones_ish(f"{prefix}.attention_norm1.weight", DIM)
    ones_ish(f"{prefix}.attention_norm2.weight", DIM)
    ones_ish(f"{prefix}.ffn_norm1.weight", DIM)
    ones_ish(f"{prefix}.ffn_norm2.weight", DIM)
    p(f"{prefix}.attention.qkv.weight", 3 * DIM, DIM)
    ones_ish(f"{prefix}.attention.q_norm.weight", HD)
    ones_ish(f"{prefix}.attention.k_norm.weight", HD)
    p(f"{prefix}.attention.out.weight", DIM, DIM)
    p(f"{prefix}.feed_forward.w1.weight", HID, DIM)
    p(f"{prefix}.feed_forward.w2.weight", DIM, HID)
    p(f"{prefix}.feed_forward.w3.weight", HID, DIM)
    if modulated:
        p(f"{prefix}.adaLN_modulation.0.weight", 4 * DIM, ADA, scale=0.05)
        p(f"{prefix}.adaLN_modulation.0.bias", 4 * DIM, scale=0.05)


p("x_embedder.weight", DIM, 64)
p("x_embedder.bias", DIM)
p("t_embedder.mlp.0.weight", 1024, 256, scale=0.05)
p("t_embedder.mlp.0.bias", 1024, scale=0.05)
p("t_embedder.mlp.2.weight", ADA, 1024, scale=0.05)
p("t_embedder.mlp.2.bias", ADA, scale=0.05)
ones_ish("cap_embedder.0.weight", CAP)
p("cap_embedder.1.weight", DIM, CAP)
p("cap_embedder.1.bias", DIM)
p("x_pad_token", 1, DIM)
p("cap_pad_token", 1, DIM)
for i in range(REFINER):
    block(f"noise_refiner.{i}", True)
    block(f"context_refiner.{i}", False)
for i in range(LAYERS):
    block(f"layers.{i}", True)
p("final_layer.linear.weight", 64, DIM)
p("final_layer.linear.bias", 64)
p("final_layer.adaLN_modulation.1.weight", DIM, ADA, scale=0.05)
p("final_layer.adaLN_modulation.1.bias", DIM, scale=0.05)


def linear(x, name, bias=True):
    y = x @ W[f"{name}.weight"].T
    if bias and f"{name}.bias" in W:
        y = y + W[f"{name}.bias"]
    return y


def rmsnorm(x, w, eps=EPS):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


def rope_table():
    tabs = []
    for d, e in zip(AXES, [1024, 512, 512]):
        freqs = 1.0 / (THETA ** (np.arange(0, d, 2, dtype=np.float64) / d))
        t = np.arange(e, dtype=np.float64)
        ang = np.outer(t, freqs).astype(np.float32)
        tabs.append(np.exp(1j * ang.astype(np.float64)).astype(np.complex64))
    return tabs


TABS = rope_table()


def freqs_for(ids):
    return np.concatenate([TABS[i][ids[:, i]] for i in range(3)], axis=-1)


def apply_rope(x, f):
    # x: (L, H, D) – Paare (2j, 2j+1) als komplexe Zahl
    xc = x.astype(np.float32).reshape(*x.shape[:-1], -1, 2)
    xc = xc[..., 0] + 1j * xc[..., 1]
    out = xc * f[:, None, :]
    return np.stack([out.real, out.imag], axis=-1).reshape(x.shape).astype(np.float32)


def attention(x, prefix, f):
    L = x.shape[0]
    qkv = linear(x, f"{prefix}.attention.qkv", bias=False)
    q, k, v = qkv[:, :DIM], qkv[:, DIM:2 * DIM], qkv[:, 2 * DIM:]
    q = q.reshape(L, HEADS, HD)
    k = k.reshape(L, HEADS, HD)
    v = v.reshape(L, HEADS, HD)
    q = rmsnorm(q, W[f"{prefix}.attention.q_norm.weight"])
    k = rmsnorm(k, W[f"{prefix}.attention.k_norm.weight"])
    q = apply_rope(q, f)
    k = apply_rope(k, f)
    s = np.einsum("lhd,mhd->hlm", q, k) / np.sqrt(HD)
    s = s - s.max(-1, keepdims=True)
    a = np.exp(s)
    a = a / a.sum(-1, keepdims=True)
    o = np.einsum("hlm,mhd->lhd", a, v).reshape(L, DIM)
    return linear(o, f"{prefix}.attention.out", bias=False)


def ffn(x, prefix):
    a = linear(x, f"{prefix}.feed_forward.w1", bias=False)
    b = linear(x, f"{prefix}.feed_forward.w3", bias=False)
    return linear(silu(a) * b, f"{prefix}.feed_forward.w2", bias=False)


def block_fwd(x, prefix, f, c):
    n = lambda k, v: rmsnorm(v, W[f"{prefix}.{k}.weight"])
    if c is not None:
        mod = linear(c, f"{prefix}.adaLN_modulation.0")
        sm, gm, sf, gf = np.split(mod, 4)
        gm, gf = np.tanh(gm), np.tanh(gf)
        sm, sf = 1 + sm, 1 + sf
        x = x + gm * n("attention_norm2", attention(n("attention_norm1", x) * sm, prefix, f))
        x = x + gf * n("ffn_norm2", ffn(n("ffn_norm1", x) * sf, prefix))
    else:
        x = x + n("attention_norm2", attention(n("attention_norm1", x), prefix, f))
        x = x + n("ffn_norm2", ffn(n("ffn_norm1", x), prefix))
    return x


def grid(size, start):
    axes = [np.arange(s0, s0 + n) for s0, n in zip(start, size)]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    return g.reshape(-1, 3)


def pad_with_ids(feat, size, start):
    ori = len(feat)
    pad = (-ori) % SEQ
    ids = grid(size, start)
    if pad:
        ids = np.concatenate([ids, np.zeros((pad, 3), dtype=ids.dtype)])
        feat = np.concatenate([feat, np.repeat(feat[-1:], pad, 0)])
    mask = np.concatenate([np.zeros(ori, bool), np.ones(pad, bool)])
    return feat, ids, mask, ori + pad


def forward(x, t, cap):
    C, H, Wd = x.shape
    tf = t * 1000.0
    half = 128
    fr = np.exp(-np.log(10000.0) * np.arange(half, dtype=np.float32) / half)
    args = tf * fr
    emb = np.concatenate([np.cos(args), np.sin(args)]).astype(np.float32)
    c = linear(silu(linear(emb, "t_embedder.mlp.0")), "t_embedder.mlp.2")

    # Text (zuerst, wie patchify_and_embed): Positionen (1 + i, 0, 0)
    clen = len(cap) + (-len(cap)) % SEQ
    cap_f, cap_ids, cap_mask, cap_len = pad_with_ids(cap, (clen, 1, 1), (1, 0, 0))
    cap_ids = cap_ids[:cap_len]  # diffusers schneidet über pad_sequence(...)[:, :L]
    # Bild: 2x2-Patches, Reihenfolge (ph, pw, c)
    ht, wt = H // 2, Wd // 2
    img = x.reshape(C, 1, 1, ht, 2, wt, 2).transpose(1, 3, 5, 2, 4, 6, 0).reshape(ht * wt, 4 * C)
    img_f, img_ids, img_mask, _ = pad_with_ids(img, (1, ht, wt), (cap_len + 1, 0, 0))
    n_img = ht * wt

    xe = linear(img_f, "x_embedder")
    xe = np.where(img_mask[:, None], W["x_pad_token"], xe)
    fx = freqs_for(img_ids)
    for i in range(REFINER):
        xe = block_fwd(xe, f"noise_refiner.{i}", fx, c)

    ce = linear(rmsnorm(cap_f, W["cap_embedder.0.weight"]), "cap_embedder.1")
    ce = np.where(cap_mask[:, None], W["cap_pad_token"], ce)
    fc = freqs_for(cap_ids)
    for i in range(REFINER):
        ce = block_fwd(ce, f"context_refiner.{i}", fc, None)

    u = np.concatenate([xe, ce])
    fu = np.concatenate([fx, fc])
    for i in range(LAYERS):
        u = block_fwd(u, f"layers.{i}", fu, c)

    scale = 1 + linear(silu(c), "final_layer.adaLN_modulation.1")
    mu = u.mean(-1, keepdims=True)
    var = ((u - mu) ** 2).mean(-1, keepdims=True)
    u = (u - mu) / np.sqrt(var + 1e-6) * scale
    u = linear(u, "final_layer.linear")
    out = u[:n_img].reshape(1, ht, wt, 1, 2, 2, C).transpose(6, 0, 3, 1, 4, 2, 5).reshape(C, 1, H, Wd)
    return out[:, 0]


def write_safetensors(path, tensors):
    header, blobs, off = {}, [], 0
    for k in sorted(tensors):
        a = np.ascontiguousarray(tensors[k], dtype=np.float32)
        b = a.tobytes()
        header[k] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


x = rng.standard_normal((16, 8, 6)).astype(np.float32)
cap = rng.standard_normal((5, CAP)).astype(np.float32)
t = np.float32(0.3)
out = forward(x, t, cap)
data = dict(W)
data["test.x"] = x[None]
data["test.cap"] = cap[None]
data["test.t"] = np.array([t], np.float32)
data["test.out"] = out[None]
dst = Path(__file__).resolve().parent.parent / "crates/engine/tests/data/zimage_tiny.safetensors"
write_safetensors(dst, data)
print("geschrieben:", dst, "Ausgabe-Norm", float(np.linalg.norm(out)), file=sys.stderr)
