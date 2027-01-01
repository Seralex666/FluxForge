"""Referenzrechnung für einen winzigen FLUX.2-Transformer (nur numpy).

Bildet `black-forest-labs/flux2/src/flux2/model.py` (`Flux2.forward`) und die
Eingabevorbereitung aus `sampling.py` (`prc_img`, `prc_txt`: 4D-Positionen,
Patches "c h w -> (h w) c" nach dem 2×2-Patchen "(c pi pj)") Schritt für Schritt
nach. Schreibt Gewichte (BFL-Namen), Eingaben und Ausgabe nach
crates/engine/tests/data/flux2_tiny.safetensors; der Rust-Test
`flux2_matches_reference` vergleicht damit.

Aufruf: python3 -I tools/flux2_reference.py
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

rng = np.random.default_rng(4321)
HIDDEN, HEADS, DEPTH, SINGLE, CTX, MLP = 128, 1, 2, 2, 40, 192
HD = HIDDEN // HEADS  # 128 → echte Achsen 32/32/32/32
AXES = [32, 32, 32, 32]
THETA = 2000.0
IN = 128
W = {}


def p(name, *shape, scale=0.08):
    W[name] = (rng.standard_normal(shape) * scale).astype(np.float32)
    return W[name]


def ones_ish(name, n):
    W[name] = (1.0 + rng.standard_normal(n) * 0.1).astype(np.float32)


p("img_in.weight", HIDDEN, IN)
p("txt_in.weight", HIDDEN, CTX)
p("time_in.in_layer.weight", HIDDEN, 256)
p("time_in.out_layer.weight", HIDDEN, HIDDEN)
p("double_stream_modulation_img.lin.weight", 6 * HIDDEN, HIDDEN)
p("double_stream_modulation_txt.lin.weight", 6 * HIDDEN, HIDDEN)
p("single_stream_modulation.lin.weight", 3 * HIDDEN, HIDDEN)
p("final_layer.linear.weight", IN, HIDDEN)
p("final_layer.adaLN_modulation.1.weight", 2 * HIDDEN, HIDDEN)
for i in range(DEPTH):
    for s in ("img", "txt"):
        pre = f"double_blocks.{i}.{s}"
        p(f"{pre}_attn.qkv.weight", 3 * HIDDEN, HIDDEN)
        p(f"{pre}_attn.proj.weight", HIDDEN, HIDDEN)
        ones_ish(f"{pre}_attn.norm.query_norm.scale", HD)
        ones_ish(f"{pre}_attn.norm.key_norm.scale", HD)
        p(f"{pre}_mlp.0.weight", 2 * MLP, HIDDEN)
        p(f"{pre}_mlp.2.weight", HIDDEN, MLP)
for i in range(SINGLE):
    pre = f"single_blocks.{i}"
    p(f"{pre}.linear1.weight", 3 * HIDDEN + 2 * MLP, HIDDEN)
    p(f"{pre}.linear2.weight", HIDDEN, HIDDEN + MLP)
    ones_ish(f"{pre}.norm.query_norm.scale", HD)
    ones_ish(f"{pre}.norm.key_norm.scale", HD)


def lin(x, name):
    return x @ W[name].T


def silu(x):
    return x / (1.0 + np.exp(-x))


def layer_norm(x, eps=1e-6):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps)


def rms(x, w):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6) * w


def timestep_embedding(t, dim=256, max_period=10000, time_factor=1000.0):
    t = time_factor * t
    half = dim // 2
    freqs = np.exp(-np.log(max_period) * np.arange(half, dtype=np.float32) / half)
    args = t[:, None] * freqs[None]
    return np.concatenate([np.cos(args), np.sin(args)], -1)


def rope(pos, dim):
    scale = np.arange(0, dim, 2, dtype=np.float64) / dim
    omega = 1.0 / THETA ** scale
    out = pos[:, None].astype(np.float64) * omega[None]  # (L, dim/2)
    return np.stack([np.cos(out), -np.sin(out), np.sin(out), np.cos(out)], -1).reshape(
        len(pos), dim // 2, 2, 2
    )


def embed_nd(ids):  # ids (L, 4) → (L, 64, 2, 2)
    return np.concatenate([rope(ids[:, i], AXES[i]) for i in range(4)], axis=1)


def apply_rope(x, f):  # x (H, L, D), f (L, D/2, 2, 2)
    x_ = x.reshape(*x.shape[:-1], -1, 1, 2)
    out = f[None, ..., 0] * x_[..., 0] + f[None, ..., 1] * x_[..., 1]
    return out.reshape(x.shape)


def attention(q, k, v):  # (H, L, D)
    s = q @ k.transpose(0, 2, 1) / np.sqrt(q.shape[-1])
    s = s - s.max(-1, keepdims=True)
    a = np.exp(s)
    a /= a.sum(-1, keepdims=True)
    o = a @ v  # (H, L, D)
    return o.transpose(1, 0, 2).reshape(o.shape[1], -1)


def split_heads(qkv):  # (L, 3·H·D) → 3 × (H, L, D)
    L = qkv.shape[0]
    x = qkv.reshape(L, 3, HEADS, HD).transpose(1, 2, 0, 3)
    return x[0], x[1], x[2]


def mod(vec, name, n):
    out = lin(silu(vec), name)
    ch = np.split(out, 3 * n, -1)
    return [ch[3 * i : 3 * i + 3] for i in range(n)]


def swiglu(x):
    a, b = np.split(x, 2, -1)
    return silu(a) * b


def forward(x_tokens, x_ids, t, ctx, ctx_ids):
    n_txt = ctx.shape[0]
    vec = lin(silu(lin(timestep_embedding(np.array([t], np.float32)), "time_in.in_layer.weight")), "time_in.out_layer.weight")[0]
    mi = mod(vec, "double_stream_modulation_img.lin.weight", 2)
    mt = mod(vec, "double_stream_modulation_txt.lin.weight", 2)
    ms = mod(vec, "single_stream_modulation.lin.weight", 1)[0]
    img = lin(x_tokens, "img_in.weight")
    txt = lin(ctx, "txt_in.weight")
    pe_x = embed_nd(x_ids)
    pe_c = embed_nd(ctx_ids)
    pe = np.concatenate([pe_c, pe_x], 0)
    for i in range(DEPTH):
        pre = f"double_blocks.{i}"
        (s1, c1, g1), (s2, c2, g2) = mi
        (ts1, tc1, tg1), (ts2, tc2, tg2) = mt
        im = (1 + c1) * layer_norm(img) + s1
        iq, ik, iv = split_heads(lin(im, f"{pre}.img_attn.qkv.weight"))
        iq = rms(iq, W[f"{pre}.img_attn.norm.query_norm.scale"])
        ik = rms(ik, W[f"{pre}.img_attn.norm.key_norm.scale"])
        tm = (1 + tc1) * layer_norm(txt) + ts1
        tq, tk, tv = split_heads(lin(tm, f"{pre}.txt_attn.qkv.weight"))
        tq = rms(tq, W[f"{pre}.txt_attn.norm.query_norm.scale"])
        tk = rms(tk, W[f"{pre}.txt_attn.norm.key_norm.scale"])
        q = np.concatenate([tq, iq], 1)
        k = np.concatenate([tk, ik], 1)
        v = np.concatenate([tv, iv], 1)
        q, k = apply_rope(q, pe), apply_rope(k, pe)
        a = attention(q, k, v)
        ta, ia = a[:n_txt], a[n_txt:]
        img = img + g1 * lin(ia, f"{pre}.img_attn.proj.weight")
        img = img + g2 * lin(swiglu(lin((1 + c2) * layer_norm(img) + s2, f"{pre}.img_mlp.0.weight")), f"{pre}.img_mlp.2.weight")
        txt = txt + tg1 * lin(ta, f"{pre}.txt_attn.proj.weight")
        txt = txt + tg2 * lin(swiglu(lin((1 + tc2) * layer_norm(txt) + ts2, f"{pre}.txt_mlp.0.weight")), f"{pre}.txt_mlp.2.weight")
    u = np.concatenate([txt, img], 0)
    for i in range(SINGLE):
        pre = f"single_blocks.{i}"
        sh, sc, g = ms
        xm = (1 + sc) * layer_norm(u) + sh
        h = lin(xm, f"{pre}.linear1.weight")
        qkv, mlp = h[:, : 3 * HIDDEN], h[:, 3 * HIDDEN :]
        q, k, v = split_heads(qkv)
        q = rms(q, W[f"{pre}.norm.query_norm.scale"])
        k = rms(k, W[f"{pre}.norm.key_norm.scale"])
        q, k = apply_rope(q, pe), apply_rope(k, pe)
        a = attention(q, k, v)
        u = u + g * lin(np.concatenate([a, swiglu(mlp)], -1), f"{pre}.linear2.weight")
    img = u[n_txt:]
    shift, scale = np.split(lin(silu(vec), "final_layer.adaLN_modulation.1.weight"), 2, -1)
    img = (1 + scale) * layer_norm(img) + shift
    return lin(img, "final_layer.linear.weight")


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


# Latent im Sampler-Format (32, H/8, W/8); BFL-Format = 2×2-Patches (128, H/16, W/16)
# mit Kanälen (c pi pj), dann prc_img: "c h w -> (h w) c" mit ids (0, h, w, 0).
lat = rng.standard_normal((32, 4, 6)).astype(np.float32)
hp, wp = 2, 3
z128 = lat.reshape(32, hp, 2, wp, 2).transpose(0, 2, 4, 1, 3).reshape(128, hp, wp)
tokens = z128.reshape(128, hp * wp).T
x_ids = np.array([[0, h, w, 0] for h in range(hp) for w in range(wp)], np.float32)
ctx = rng.standard_normal((5, CTX)).astype(np.float32)
ctx_ids = np.array([[0, 0, 0, l] for l in range(5)], np.float32)
t = np.float32(0.7)
out_tok = forward(tokens, x_ids, t, ctx, ctx_ids)  # (6, 128)
# zurück: (h w) c → c h w → (c pi pj) h w → c (h pi) (w pj)
out128 = out_tok.T.reshape(128, hp, wp)
out = out128.reshape(32, 2, 2, hp, wp).transpose(0, 3, 1, 4, 2).reshape(32, 4, 6)

# Mit Referenzbild (sampling.py `encode_image_refs` + `denoise`): Referenz-Tokens
# (128, 2, 2) → "(h w) c" mit ids (10, h, w, 0) hinter die Bild-Tokens, Ausgabe nur
# für die ersten hp·wp Tokens.
ref128 = rng.standard_normal((128, 2, 2)).astype(np.float32)
ref_tokens = ref128.reshape(128, 4).T
ref_ids = np.array([[10, h, w, 0] for h in range(2) for w in range(2)], np.float32)
out_ref_tok = forward(
    np.concatenate([tokens, ref_tokens], 0), np.concatenate([x_ids, ref_ids], 0), t, ctx, ctx_ids
)[: hp * wp]
out_ref = out_ref_tok.T.reshape(128, hp, wp).reshape(32, 2, 2, hp, wp).transpose(0, 3, 1, 4, 2).reshape(32, 4, 6)

data = dict(W)
data["test.ref"] = ref128[None]
data["test.out_ref"] = out_ref[None]
data["test.x"] = lat[None]
data["test.ctx"] = ctx[None]
data["test.t"] = np.array([t], np.float32)
data["test.out"] = out[None]
dst = Path(__file__).resolve().parent.parent / "crates/engine/tests/data/flux2_tiny.safetensors"
write_safetensors(dst, data)
print("geschrieben:", dst, "Ausgabe-Norm", float(np.linalg.norm(out)), file=sys.stderr)
