use super::model::{mrope_freqs, rope_positions, Config, LoadOpts, Qwen3Vl};
use super::*;
use candle_core::{DType, Device, Tensor};
use candle_transformers::models::qwen3_vl as cq;
use std::collections::HashMap;

/// Winzige Qwen3-VL-Konfiguration (für candle und uns dieselbe JSON).
fn tiny_json(layers: usize) -> String {
    format!(
        r#"{{
  "image_token_id": 60, "video_token_id": 63,
  "vision_start_token_id": 61, "vision_end_token_id": 62,
  "text_config": {{
    "head_dim": 16, "hidden_size": 32, "intermediate_size": 48,
    "num_hidden_layers": {layers}, "num_attention_heads": 4, "num_key_value_heads": 2,
    "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "vocab_size": 64,
    "tie_word_embeddings": true, "hidden_act": "silu", "max_position_embeddings": 128,
    "rope_scaling": {{ "mrope_section": [4, 2, 2], "mrope_interleaved": true }}
  }},
  "vision_config": {{
    "depth": 2, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2,
    "out_hidden_size": 32, "patch_size": 4, "spatial_merge_size": 2,
    "temporal_patch_size": 2, "num_position_embeddings": 16,
    "deepstack_visual_indexes": [0, 1], "in_channels": 3,
    "hidden_act": "gelu_pytorch_tanh"
  }}
}}"#
    )
}

type Add<'a> = dyn FnMut(String, &[usize], f32, f32) + 'a;

/// Zufällige Gewichte in HF-Benennung.
fn tiny_weights(layers: usize) -> HashMap<String, Tensor> {
    use rand::SeedableRng;
    use rand_distr::{Distribution, Normal};
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
    let normal = Normal::new(0f32, 1.0).unwrap_or_else(|_| unreachable!());
    let mut w = HashMap::new();
    let mut add = |name: String, shape: &[usize], scale: f32, offset: f32| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n)
            .map(|_| offset + scale * normal.sample(&mut rng))
            .collect();
        w.insert(
            name,
            Tensor::from_vec(v, shape, &Device::Cpu).unwrap_or_else(|e| panic!("{e}")),
        );
    };
    let v = "model.visual";
    add(
        format!("{v}.patch_embed.proj.weight"),
        &[32, 3, 2, 4, 4],
        0.1,
        0.0,
    );
    add(format!("{v}.patch_embed.proj.bias"), &[32], 0.1, 0.0);
    add(format!("{v}.pos_embed.weight"), &[16, 32], 0.5, 0.0);
    let ln = |add: &mut Add, n: String, d: usize| {
        add(format!("{n}.weight"), &[d], 0.1, 1.0);
        add(format!("{n}.bias"), &[d], 0.1, 0.0);
    };
    let lin = |add: &mut Add, n: String, o: usize, i: usize| {
        add(format!("{n}.weight"), &[o, i], 1.0 / (i as f32).sqrt(), 0.0);
        add(format!("{n}.bias"), &[o], 0.1, 0.0);
    };
    for i in 0..2 {
        let b = format!("{v}.blocks.{i}");
        ln(&mut add, format!("{b}.norm1"), 32);
        ln(&mut add, format!("{b}.norm2"), 32);
        lin(&mut add, format!("{b}.attn.qkv"), 96, 32);
        lin(&mut add, format!("{b}.attn.proj"), 32, 32);
        lin(&mut add, format!("{b}.mlp.linear_fc1"), 64, 32);
        lin(&mut add, format!("{b}.mlp.linear_fc2"), 32, 64);
    }
    ln(&mut add, format!("{v}.merger.norm"), 32);
    lin(&mut add, format!("{v}.merger.linear_fc1"), 128, 128);
    lin(&mut add, format!("{v}.merger.linear_fc2"), 32, 128);
    for j in 0..2 {
        let m = format!("{v}.deepstack_merger_list.{j}");
        ln(&mut add, format!("{m}.norm"), 128);
        lin(&mut add, format!("{m}.linear_fc1"), 128, 128);
        lin(&mut add, format!("{m}.linear_fc2"), 32, 128);
    }
    let t = "model.language_model";
    add(format!("{t}.embed_tokens.weight"), &[64, 32], 1.0, 0.0);
    add(format!("{t}.norm.weight"), &[32], 0.1, 1.0);
    for i in 0..layers {
        let l = format!("{t}.layers.{i}");
        add(format!("{l}.input_layernorm.weight"), &[32], 0.1, 1.0);
        add(
            format!("{l}.post_attention_layernorm.weight"),
            &[32],
            0.1,
            1.0,
        );
        let s = 1.0 / 32f32.sqrt();
        add(format!("{l}.self_attn.q_proj.weight"), &[64, 32], s, 0.0);
        add(format!("{l}.self_attn.k_proj.weight"), &[32, 32], s, 0.0);
        add(format!("{l}.self_attn.v_proj.weight"), &[32, 32], s, 0.0);
        add(
            format!("{l}.self_attn.o_proj.weight"),
            &[32, 64],
            1.0 / 8.0,
            0.0,
        );
        add(format!("{l}.self_attn.q_norm.weight"), &[16], 0.1, 1.0);
        add(format!("{l}.self_attn.k_norm.weight"), &[16], 0.1, 1.0);
        add(format!("{l}.mlp.gate_proj.weight"), &[48, 32], s, 0.0);
        add(format!("{l}.mlp.up_proj.weight"), &[48, 32], s, 0.0);
        add(
            format!("{l}.mlp.down_proj.weight"),
            &[32, 48],
            1.0 / 48f32.sqrt(),
            0.0,
        );
    }
    w
}

fn ours(layers: usize) -> Qwen3Vl {
    let cfg: Config = serde_json::from_str(&tiny_json(layers)).unwrap_or_else(|e| panic!("{e}"));
    let w = tiny_weights(layers);
    let opts = LoadOpts {
        dtype: DType::F32,
        quant: None,
    };
    let mut m = Qwen3Vl::load(&w, cfg, opts).unwrap_or_else(|e| panic!("{e:#}"));
    m.vision.merger_tanh = true; // candle rechnet dort tanh-GELU
    m
}

fn candle_model(layers: usize) -> cq::Qwen3VLModel {
    let cfg: cq::Config =
        serde_json::from_str(&tiny_json(layers)).unwrap_or_else(|e| panic!("{e}"));
    let vb = candle_nn::VarBuilder::from_tensors(tiny_weights(layers), DType::F32, &Device::Cpu);
    cq::Qwen3VLModel::new(&cfg, vb).unwrap_or_else(|e| panic!("{e}"))
}

fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
    let a: Vec<f32> = a
        .flatten_all()
        .and_then(|t| t.to_vec1())
        .unwrap_or_default();
    let b: Vec<f32> = b
        .flatten_all()
        .and_then(|t| t.to_vec1())
        .unwrap_or_default();
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// Bildpatches in candle-/HF-Form: (N, C·T·P·P) mit dupliziertem Zeitschritt.
fn hf_patches(p: &Patches, patch: usize) -> Tensor {
    let rows: Vec<Vec<f32>> = p.data.to_vec2().unwrap_or_default();
    let pp = patch * patch;
    let mut out = Vec::new();
    for r in &rows {
        for c in 0..3 {
            for _t in 0..2 {
                out.extend_from_slice(&r[c * pp..(c + 1) * pp]);
            }
        }
    }
    Tensor::from_vec(out, (rows.len(), 6 * pp), &Device::Cpu).unwrap_or_else(|e| panic!("{e}"))
}

fn test_image(w: u32, h: u32) -> RgbImage {
    RgbImage::from_fn(w, h, |x, y| {
        image::Rgb([
            (x * 37 + y * 11) as u8,
            (x * 5 + y * 53 + 7) as u8,
            ((x ^ y) * 29) as u8,
        ])
    })
}

#[test]
fn text_matches_candle_token_by_token() {
    let ids = [1u32, 5, 9, 3, 7, 2, 11];
    // candle: ein Token nach dem anderen (dort nur so mit kausaler Maske korrekt)
    let cm = candle_model(2);
    let mut want = None;
    for (i, &id) in ids.iter().enumerate() {
        let x = Tensor::new(&[[id]], &Device::Cpu).unwrap_or_else(|e| panic!("{e}"));
        want = Some(
            cm.forward(
                &x,
                None,
                None,
                None,
                None,
                vec![1],
                vec![vec![]],
                vec![vec![]],
                &[i],
            )
            .unwrap_or_else(|e| panic!("{e}")),
        );
    }
    let want = want.unwrap_or_else(|| unreachable!());

    // wir: alles auf einmal (Prefill mit kausaler Maske)
    let mut m = ours(2);
    let dev = Device::Cpu;
    m.text
        .reset(16, &dev, DType::F32)
        .unwrap_or_else(|e| panic!("{e}"));
    let x = m.text.embed(&ids, &dev).unwrap_or_else(|e| panic!("{e}"));
    let pos: Vec<[u32; 3]> = (0..ids.len() as u32).map(|i| [i; 3]).collect();
    let got = m
        .text
        .forward(x, &pos, None)
        .unwrap_or_else(|e| panic!("{e}"));
    let d = max_diff(&got, &want.squeeze(0).unwrap_or_else(|e| panic!("{e}")));
    assert!(d < 1e-4, "Abweichung {d}");

    // und Prefill + Einzeltokens = Prefill über alles
    m.text
        .reset(16, &dev, DType::F32)
        .unwrap_or_else(|e| panic!("{e}"));
    let x = m
        .text
        .embed(&ids[..4], &dev)
        .unwrap_or_else(|e| panic!("{e}"));
    m.text
        .forward(x, &pos[..4], None)
        .unwrap_or_else(|e| panic!("{e}"));
    let mut last = None;
    for i in 4..ids.len() {
        let x = m
            .text
            .embed(&ids[i..i + 1], &dev)
            .unwrap_or_else(|e| panic!("{e}"));
        last = Some(
            m.text
                .forward(x, &pos[i..i + 1], None)
                .unwrap_or_else(|e| panic!("{e}")),
        );
    }
    let d = max_diff(&got, &last.unwrap_or_else(|| unreachable!()));
    assert!(d < 1e-4, "Cache-Abweichung {d}");
}

/// Bildteil gegen candle: ohne Textschichten hängt das letzte Logit nur vom
/// letzten Bild-Token ab – das prüft Patch-Embedding, Positionen, Attention, Merger.
#[test]
fn vision_matches_candle() {
    for (w, h) in [(24u32, 16u32), (16, 24), (8, 8)] {
        let img = test_image(w, h);
        let patches = preprocess(&img, 4, 2, (w * h) as usize).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            (patches.grid_w, patches.grid_h),
            (w as usize / 4, h as usize / 4)
        );
        let n = patches.tokens(2);

        let cm = candle_model(0);
        let ids = Tensor::new(vec![60u32; n].as_slice(), &Device::Cpu)
            .and_then(|t| t.unsqueeze(0))
            .unwrap_or_else(|e| panic!("{e}"));
        let thw = Tensor::new(
            &[[1u32, patches.grid_h as u32, patches.grid_w as u32]],
            &Device::Cpu,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let want = cm
            .forward(
                &ids,
                Some(hf_patches(&patches, 4)),
                None,
                Some(thw),
                None,
                vec![n],
                vec![vec![(0, n)]],
                vec![vec![]],
                &[0],
            )
            .unwrap_or_else(|e| panic!("{e}"));

        let mut m = ours(0);
        let dev = Device::Cpu;
        let (emb, _) = m
            .vision
            .forward(&patches, &dev, DType::F32)
            .unwrap_or_else(|e| panic!("{e}"));
        m.text
            .reset(n, &dev, DType::F32)
            .unwrap_or_else(|e| panic!("{e}"));
        let pos: Vec<[u32; 3]> = vec![[0; 3]; n];
        let got = m
            .text
            .forward(
                emb.unsqueeze(0).unwrap_or_else(|e| panic!("{e}")),
                &pos,
                None,
            )
            .unwrap_or_else(|e| panic!("{e}"));
        let d = max_diff(&got, &want.squeeze(0).unwrap_or_else(|e| panic!("{e}")));
        assert!(d < 1e-4, "{w}×{h}: Abweichung {d}");
    }
}

/// DeepStack: Bild mit genau einem Token (dann rechnet candle korrekt) durch zwei
/// Textschichten – prüft die Einspeisung der Zwischen-Features.
#[test]
fn deepstack_matches_candle() {
    let img = test_image(8, 8);
    let patches = preprocess(&img, 4, 2, 64).unwrap_or_else(|e| panic!("{e}"));
    let cm = candle_model(2);
    let ids = Tensor::new(&[[60u32]], &Device::Cpu).unwrap_or_else(|e| panic!("{e}"));
    let thw = Tensor::new(&[[1u32, 2, 2]], &Device::Cpu).unwrap_or_else(|e| panic!("{e}"));
    let want = cm
        .forward(
            &ids,
            Some(hf_patches(&patches, 4)),
            None,
            Some(thw),
            None,
            vec![1],
            vec![vec![(0, 1)]],
            vec![vec![]],
            &[0],
        )
        .unwrap_or_else(|e| panic!("{e}"));
    let mut m = ours(2);
    let dev = Device::Cpu;
    let (emb, deep) = m
        .vision
        .forward(&patches, &dev, DType::F32)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(deep.len(), 2);
    m.text
        .reset(4, &dev, DType::F32)
        .unwrap_or_else(|e| panic!("{e}"));
    let got = m
        .text
        .forward(
            emb.unsqueeze(0).unwrap_or_else(|e| panic!("{e}")),
            &[[0; 3]],
            Some((0, &deep)),
        )
        .unwrap_or_else(|e| panic!("{e}"));
    let d = max_diff(&got, &want.squeeze(0).unwrap_or_else(|e| panic!("{e}")));
    assert!(d < 1e-4, "Abweichung {d}");
}

/// Prompt mit Bild: Prefill in einem Stück = Prefill bis zum Bildende + Einzeltokens,
/// und Q8_0 bleibt nah an f32.
#[test]
fn image_prompt_cache_and_q8() {
    let img = test_image(24, 16);
    let patches = preprocess(&img, 4, 2, 384).unwrap_or_else(|e| panic!("{e}"));
    let n = patches.tokens(2);
    let mut ids = vec![1u32, 2, 61];
    ids.extend(std::iter::repeat_n(60u32, n));
    ids.extend([62u32, 5, 6, 7]);
    let start = 3;
    let (pos, _) = rope_positions(&ids, 60, (patches.grid_h / 2, patches.grid_w / 2));
    let dev = Device::Cpu;

    let run = |m: &mut Qwen3Vl, split: usize| -> Tensor {
        let (emb, deep) = m
            .vision
            .forward(&patches, &dev, DType::F32)
            .unwrap_or_else(|e| panic!("{e}"));
        let x = Tensor::cat(
            &[
                m.text
                    .embed(&ids[..start], &dev)
                    .unwrap_or_else(|e| panic!("{e}")),
                emb.unsqueeze(0).unwrap_or_else(|e| panic!("{e}")),
                m.text
                    .embed(&ids[start + n..], &dev)
                    .unwrap_or_else(|e| panic!("{e}")),
            ],
            1,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        m.text
            .reset(ids.len(), &dev, DType::F32)
            .unwrap_or_else(|e| panic!("{e}"));
        let mut out = m
            .text
            .forward(
                x.narrow(1, 0, split).unwrap_or_else(|e| panic!("{e}")),
                &pos[..split],
                Some((start, &deep)),
            )
            .unwrap_or_else(|e| panic!("{e}"));
        for i in split..ids.len() {
            out = m
                .text
                .forward(
                    x.narrow(1, i, 1).unwrap_or_else(|e| panic!("{e}")),
                    &pos[i..i + 1],
                    None,
                )
                .unwrap_or_else(|e| panic!("{e}"));
        }
        out
    };
    let mut m = ours(2);
    m.vision.merger_tanh = false;
    let full = run(&mut m, ids.len());
    let split = run(&mut m, start + n + 1);
    let d = max_diff(&full, &split);
    assert!(d < 1e-4, "Cache-Abweichung {d}");

    // Q8_0 gegen f32: nur Rundungsfehler
    let cfg: Config = serde_json::from_str(&tiny_json(2)).unwrap_or_else(|e| panic!("{e}"));
    let w = tiny_weights(2);
    let mut q = Qwen3Vl::load(
        &w,
        cfg,
        LoadOpts {
            dtype: DType::F32,
            quant: Some(candle_core::quantized::GgmlDType::Q8_0),
        },
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let qd = run(&mut q, ids.len());
    let scale = full
        .abs()
        .and_then(|t| t.max(0))
        .and_then(|t| t.to_scalar::<f32>())
        .unwrap_or(1.0);
    let d = max_diff(&full, &qd) / scale;
    assert!(d < 0.05, "Q8_0 relativ {d}");
}

#[test]
fn rope_positions_like_hf() {
    // <s> a b <vs> [2×3 Bild] <ve> c d
    let mut ids = vec![1u32, 2, 3, 61];
    ids.extend([60u32; 6]);
    ids.extend([62u32, 4, 5]);
    let (pos, next) = rope_positions(&ids, 60, (2, 3));
    let want: Vec<[u32; 3]> = vec![
        [0, 0, 0],
        [1, 1, 1],
        [2, 2, 2],
        [3, 3, 3],
        [4, 4, 4],
        [4, 4, 5],
        [4, 4, 6],
        [4, 5, 4],
        [4, 5, 5],
        [4, 5, 6],
        [7, 7, 7],
        [8, 8, 8],
        [9, 9, 9],
    ];
    assert_eq!(pos, want);
    assert_eq!(next, 10);
}

#[test]
fn mrope_axes_interleaved() {
    let f = mrope_freqs(128, 5_000_000.0, &[24, 20, 20]);
    assert_eq!(f.len(), 64);
    let count = |a| f.iter().filter(|x| x.1 == a).count();
    assert_eq!((count(0), count(1), count(2)), (24, 20, 20));
    let axes: Vec<usize> = f.iter().map(|x| x.1).collect();
    assert_eq!(&axes[..6], &[0, 1, 2, 0, 1, 2]);
    assert_eq!(&axes[57..], &[0, 1, 2, 0, 0, 0, 0]);
    assert!((f[0].0 - 1.0).abs() < 1e-7);
}

#[test]
fn smart_resize_like_qwen() {
    // Werte aus der Python-Referenz (factor 32, min 4096)
    let cases = [
        ((1920, 1080, 1_048_576), (1344, 768)),
        ((896, 1152, 1_048_576), (896, 1152)),
        ((100, 50, 1_048_576), (96, 64)),
        ((1024, 1024, 1_048_576), (1024, 1024)),
        ((4000, 3000, 786_432), (1024, 768)),
        ((333, 777, 1_048_576), (320, 768)),
    ];
    for ((w, h, max), want) in cases {
        let got = smart_resize(w, h, 32, 4096, max).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(got, want, "{w}×{h}");
    }
}

#[test]
fn patches_in_merge_order() {
    let img = test_image(16, 16);
    let p = preprocess(&img, 4, 2, 256).unwrap_or_else(|e| panic!("{e}"));
    let rows: Vec<Vec<f32>> = p.data.to_vec2().unwrap_or_default();
    let px = |x: u32, y: u32, c: usize| img.get_pixel(x, y)[c] as f32 / 127.5 - 1.0;
    // Zeile 0: Patch (0,0); 1: (0,4); 2: (4,0); 3: (4,4); 4: nächster Block (0,8)
    for (row, (x0, y0)) in [
        (0, (0, 0)),
        (1, (4, 0)),
        (2, (0, 4)),
        (3, (4, 4)),
        (4, (8, 0)),
        (8, (0, 8)),
    ] {
        assert_eq!(rows[row][0], px(x0, y0, 0), "Zeile {row}");
        assert_eq!(
            rows[row][16 + 5],
            px(x0 + 1, y0 + 1, 1),
            "Zeile {row}, Kanal 1"
        );
    }
}

#[test]
fn sampling_greedy_and_topk() {
    let logits =
        Tensor::new(&[0.1f32, 3.0, -1.0, 2.9], &Device::Cpu).unwrap_or_else(|e| panic!("{e}"));
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1);
    let greedy = CaptionParams {
        temperature: 0.0,
        ..Default::default()
    };
    assert_eq!(sample(&logits, &greedy, &mut rng).unwrap_or(9), 1);
    let top1 = CaptionParams {
        top_k: 1,
        ..Default::default()
    };
    for _ in 0..20 {
        assert_eq!(sample(&logits, &top1, &mut rng).unwrap_or(9), 1);
    }
    let top2 = CaptionParams::default();
    for _ in 0..50 {
        let t = sample(&logits, &top2, &mut rng).unwrap_or(9);
        assert!(t == 1 || t == 3, "{t}");
    }
}

#[test]
fn clean_strips_prefix_and_quotes() {
    assert_eq!(clean("  \"Prompt: a cat\n on  a mat\" "), "a cat on a mat");
}

/// Text-Encoder für Z-Image: verborgener Zustand nach den ersten Schichten (ohne Cache,
/// Präfix `model.`) gegen candles Qwen3 mit entsprechend weniger Schichten (+ Schluss-Norm).
#[test]
fn encoder_hidden_matches_candle_qwen3() {
    use candle_transformers::models::qwen3 as q3;
    let all = tiny_weights(3);
    // Plain-Qwen3-Namen: model.language_model.* → model.*
    let w: HashMap<String, Tensor> = all
        .into_iter()
        .filter_map(|(k, v)| {
            k.strip_prefix("model.language_model.")
                .map(|r| (format!("model.{r}"), v))
        })
        .collect();
    let tc = model::TextConfig {
        hidden_size: 32,
        intermediate_size: 48,
        num_hidden_layers: 3,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        vocab_size: 64,
        tie_word_embeddings: true,
        rope_scaling: None,
    };
    let opts = LoadOpts {
        dtype: DType::F32,
        quant: None,
    };
    let dev = Device::Cpu;
    let mut enc =
        model::Text::load_encoder(&w, &tc, "model.", 2, opts).unwrap_or_else(|e| panic!("{e:#}"));
    enc.norms_to(&dev).unwrap_or_else(|e| panic!("{e:#}"));
    let ids = [1u32, 5, 9, 3, 7, 2, 11];
    let x = enc.embed(&ids, &dev).unwrap_or_else(|e| panic!("{e}"));
    let h = enc.hidden(x).unwrap_or_else(|e| panic!("{e:#}"));
    let norm = candle_nn::RmsNorm::new(w["model.norm.weight"].clone(), 1e-6);
    let got = candle_core::Module::forward(&norm, &h).unwrap_or_else(|e| panic!("{e}"));

    let cfg = q3::Config {
        vocab_size: 64,
        hidden_size: 32,
        intermediate_size: 48,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        head_dim: 16,
        attention_bias: false,
        num_key_value_heads: 2,
        max_position_embeddings: 128,
        sliding_window: None,
        max_window_layers: 2,
        tie_word_embeddings: true,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-6,
        use_sliding_window: false,
        hidden_act: candle_nn::Activation::Silu,
    };
    let vb = candle_nn::VarBuilder::from_tensors(w, DType::F32, &dev);
    let mut cm = q3::Model::new(&cfg, vb).unwrap_or_else(|e| panic!("{e}"));
    let input = Tensor::new(&[ids], &dev).unwrap_or_else(|e| panic!("{e}"));
    let want = cm.forward(&input, 0).unwrap_or_else(|e| panic!("{e}"));
    let d = max_diff(&got, &want);
    assert!(d < 1e-4, "Abweichung {d}");
}

/// FLUX.2-Abgriffe: ohne Auffüllung = `hidden` nach k Schichten; mit Auffüllung bleiben die
/// echten Tokens unverändert (Maske wie transformers mit attention_mask).
#[test]
fn hidden_taps_match_hidden_and_ignore_padding() {
    let all = tiny_weights(3);
    let w: HashMap<String, Tensor> = all
        .into_iter()
        .filter_map(|(k, v)| {
            k.strip_prefix("model.language_model.")
                .map(|r| (format!("model.{r}"), v))
        })
        .collect();
    let tc = model::TextConfig {
        hidden_size: 32,
        intermediate_size: 48,
        num_hidden_layers: 3,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        vocab_size: 64,
        tie_word_embeddings: true,
        rope_scaling: None,
    };
    let opts = LoadOpts {
        dtype: DType::F32,
        quant: None,
    };
    let dev = Device::Cpu;
    let load = |n: usize| {
        let mut e = model::Text::load_encoder(&w, &tc, "model.", n, opts)
            .unwrap_or_else(|e| panic!("{e:#}"));
        e.norms_to(&dev).unwrap_or_else(|e| panic!("{e:#}"));
        e
    };
    let (e1, e3) = (load(1), load(3));
    let ids = [1u32, 5, 9, 3, 7];
    let x = e3.embed(&ids, &dev).unwrap();
    let taps = e3.hidden_taps(x.clone(), ids.len(), &[1, 3]).unwrap();
    assert_eq!(taps.dims(), &[1, 5, 64]);
    let h1 = e1.hidden(x.clone()).unwrap();
    let h3 = e3.hidden(x).unwrap();
    assert!(max_diff(&taps.narrow(2, 0, 32).unwrap(), &h1) < 1e-5);
    assert!(max_diff(&taps.narrow(2, 32, 32).unwrap(), &h3) < 1e-5);
    // Aufgefüllt auf 8 Tokens (Füll-Id 0): die ersten 5 bleiben gleich.
    let padded = [1u32, 5, 9, 3, 7, 0, 0, 0];
    let xp = e3.embed(&padded, &dev).unwrap();
    let tp = e3.hidden_taps(xp, 5, &[1, 3]).unwrap();
    assert_eq!(tp.dims(), &[1, 8, 64]);
    assert!(max_diff(&tp.narrow(1, 0, 5).unwrap(), &taps) < 1e-5);
}

/// Übersetzen: Text-Encoder mit allen Schichten + nachgerüstetem Kopf erzeugt gierig
/// dieselben Tokens wie candles Qwen3 (ganzer Vorwärtslauf je Schritt), und
/// `hidden_upto` entspricht einem Encoder mit weniger Schichten.
#[test]
fn encoder_with_head_generates_like_candle_qwen3() {
    use candle_transformers::models::qwen3 as q3;
    let w: HashMap<String, Tensor> = tiny_weights(3)
        .into_iter()
        .filter_map(|(k, v)| {
            k.strip_prefix("model.language_model.")
                .map(|r| (format!("model.{r}"), v))
        })
        .collect();
    let tc = model::TextConfig {
        hidden_size: 32,
        intermediate_size: 48,
        num_hidden_layers: 3,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 16,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        vocab_size: 64,
        tie_word_embeddings: true,
        rope_scaling: None,
    };
    let opts = LoadOpts {
        dtype: DType::F32,
        quant: None,
    };
    let dev = Device::Cpu;
    let mut enc =
        model::Text::load_encoder(&w, &tc, "model.", 3, opts).unwrap_or_else(|e| panic!("{e:#}"));
    enc.norms_to(&dev).unwrap();
    let ids = [1u32, 5, 9, 3, 7, 2];

    let two = model::Text::load_encoder(&w, &tc, "model.", 2, opts).unwrap();
    let mut two = two;
    two.norms_to(&dev).unwrap();
    let x = enc.embed(&ids, &dev).unwrap();
    let d = max_diff(
        &enc.hidden_upto(x.clone(), 2).unwrap(),
        &two.hidden(x).unwrap(),
    );
    assert!(d < 1e-6, "hidden_upto weicht ab: {d}");

    enc.ensure_head(None).unwrap();
    let (got, finished) =
        crate::translate::generate_ids(&mut enc, &ids, 6, &dev, DType::F32, &mut |_| true)
            .unwrap_or_else(|e| panic!("{e:#}"));
    assert!(finished);

    let cfg = q3::Config {
        vocab_size: 64,
        hidden_size: 32,
        intermediate_size: 48,
        num_hidden_layers: 3,
        num_attention_heads: 4,
        head_dim: 16,
        attention_bias: false,
        num_key_value_heads: 2,
        max_position_embeddings: 128,
        sliding_window: None,
        max_window_layers: 3,
        tie_word_embeddings: true,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-6,
        use_sliding_window: false,
        hidden_act: candle_nn::Activation::Silu,
    };
    let vb = candle_nn::VarBuilder::from_tensors(w, DType::F32, &dev);
    let mut cm = q3::ModelForCausalLM::new(&cfg, vb).unwrap_or_else(|e| panic!("{e}"));
    let mut seq = ids.to_vec();
    let mut want = Vec::new();
    for _ in 0..6 {
        cm.clear_kv_cache();
        let input = Tensor::new(seq.as_slice(), &dev)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let logits = cm.forward(&input, 0).unwrap();
        let l: Vec<f32> = logits.flatten_all().unwrap().to_vec1().unwrap();
        let tok = l
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap();
        want.push(tok);
        seq.push(tok);
    }
    // Stopp-Tokens liegen außerhalb des winzigen Vokabulars: immer volle Länge.
    assert_eq!(got, want);
    // Abbruch nach zwei Tokens: gemeldet, nicht als fertig.
    let (part, finished) =
        crate::translate::generate_ids(&mut enc, &ids, 6, &dev, DType::F32, &mut |o| o.len() < 2)
            .unwrap();
    assert!(!finished);
    assert_eq!(part, want[..2]);
}
