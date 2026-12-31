//! Live-Vorschau: Latent → RGB per linearer Projektion (wie Forge „Approx cheap“).

use candle_core::{DType, Device, Result, Tensor};
use fluxforge_core::flux::{LATENT_RGB_BIAS, LATENT_RGB_FACTORS};
use image::RgbImage;

/// `latent`: (B, 16, H/8, W/8) im skalierten Latent-Raum. Liefert ein Bild je Batch-Element
/// in Latent-Auflösung (1/8 der Endgröße).
pub fn approx_rgb(latent: &Tensor) -> Result<Vec<RgbImage>> {
    let latent = latent.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
    let (b, c, h, w) = latent.dims4()?;
    // 16 Kanäle: FLUX.1/Z-Image; 32 Kanäle: FLUX.2 (normiertes Latent, ComfyUI-Faktoren).
    let (factors, bias): (Vec<f32>, &[f32; 3]) = if c == crate::flux2::LATENT_CHANNELS {
        (
            crate::flux2::RGB_FACTORS
                .iter()
                .flatten()
                .copied()
                .collect(),
            &crate::flux2::RGB_BIAS,
        )
    } else {
        (
            LATENT_RGB_FACTORS.iter().flatten().copied().collect(),
            &LATENT_RGB_BIAS,
        )
    };
    let f = Tensor::from_vec(factors, (c, 3), &Device::Cpu)?;
    let bias = Tensor::new(bias, &Device::Cpu)?;
    let mut out = Vec::with_capacity(b);
    for i in 0..b {
        let x = latent.get(i)?.reshape((c, h * w))?.t()?; // (HW, 16)
        let rgb = x.matmul(&f)?.broadcast_add(&bias)?; // (HW, 3), etwa [-1, 1]
        let rgb = ((rgb.clamp(-1f32, 1f32)? + 1.0)? * 127.5)?.to_dtype(DType::U8)?;
        let data = rgb.flatten_all()?.to_vec1::<u8>()?;
        out.push(RgbImage::from_raw(w as u32, h as u32, data).expect("Größe passt"));
    }
    Ok(out)
}

/// VAE-Ausgabe (B, 3, H, W) in [-1, 1] → Bilder.
pub fn decoded_to_images(img: &Tensor) -> Result<Vec<RgbImage>> {
    let img = img.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
    let (b, _, h, w) = img.dims4()?;
    let img = ((img.clamp(-1f32, 1f32)? + 1.0)? * 127.5)?
        .round()?
        .to_dtype(DType::U8)?;
    let mut out = Vec::with_capacity(b);
    for i in 0..b {
        let data = img
            .get(i)?
            .permute((1, 2, 0))?
            .flatten_all()?
            .to_vec1::<u8>()?;
        out.push(RgbImage::from_raw(w as u32, h as u32, data).expect("Größe passt"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes() -> Result<()> {
        let l = Tensor::zeros((2, 16, 4, 6), DType::F32, &Device::Cpu)?;
        let v = approx_rgb(&l)?;
        assert_eq!(v.len(), 2);
        assert_eq!(v[0].dimensions(), (6, 4));
        let d = Tensor::ones((1, 3, 8, 8), DType::F32, &Device::Cpu)?;
        assert_eq!(decoded_to_images(&d)?[0].get_pixel(0, 0).0, [255, 255, 255]);
        Ok(())
    }
}

/// Startpositionen der Kacheln entlang einer Achse der Länge `n` (Latent-Pixel):
/// Schrittweite `tile - overlap`, die letzte Kachel endet bündig am Rand.
pub fn tile_starts(n: usize, tile: usize, overlap: usize) -> Vec<usize> {
    if n <= tile {
        return vec![0];
    }
    let step = tile.saturating_sub(overlap).max(1);
    let mut v: Vec<usize> = (0..)
        .map(|i| i * step)
        .take_while(|&s| s + tile < n)
        .collect();
    v.push(n - tile);
    v
}

/// VAE-Dekodierung in überlappenden Kacheln mit weicher Überblendung.
/// Braucht nur einen Bruchteil des VRAM (bei 1 MP ~0,8 statt ~6 GB) – für Karten,
/// auf denen FLUX den Speicher fast füllt. Ergebnis: f32 auf der CPU, Wertebereich wie `decode`.
/// `tile` = (Höhe, Breite) und `overlap` in Latent-Pixeln (×8 = Bildpixel).
pub fn decode_tiled(
    decode: &dyn Fn(&Tensor) -> Result<Tensor>,
    latent: &Tensor,
    tile: (usize, usize),
    overlap: usize,
) -> Result<Tensor> {
    let (b, _, h, w) = latent.dims4()?;
    let (tile_h, tile_w) = tile;
    if h <= tile_h && w <= tile_w {
        return decode(latent)?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32);
    }
    let (oh, ow) = (h * 8, w * 8);
    let mut acc = vec![0f32; b * 3 * oh * ow];
    let mut wsum = vec![0f32; oh * ow];
    let ramp = (overlap * 8) as f32;
    // 1D-Gewicht: 1 in der Mitte, linear auf ~0 zu Kanten, die an eine Nachbarkachel grenzen.
    let weights = |len: usize, at_start: bool, at_end: bool| -> Vec<f32> {
        (0..len)
            .map(|i| {
                let mut v = 1f32;
                if !at_start {
                    v = v.min((i as f32 + 0.5) / ramp);
                }
                if !at_end {
                    v = v.min((len as f32 - i as f32 - 0.5) / ramp);
                }
                v.clamp(1e-3, 1.0)
            })
            .collect()
    };
    let (ys, xs) = (
        tile_starts(h, tile_h, overlap),
        tile_starts(w, tile_w, overlap),
    );
    for &y in &ys {
        for &x in &xs {
            let (th, tw) = (tile_h.min(h), tile_w.min(w));
            let part = latent.narrow(2, y, th)?.narrow(3, x, tw)?.contiguous()?;
            let img = decode(&part)?
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let (ph, pw) = (th * 8, tw * 8);
            let wy = weights(ph, y == 0, y + th >= h);
            let wx = weights(pw, x == 0, x + tw >= w);
            for py in 0..ph {
                let gy = y * 8 + py;
                for px in 0..pw {
                    let gx = x * 8 + px;
                    let wt = wy[py] * wx[px];
                    wsum[gy * ow + gx] += wt;
                    for bc in 0..b * 3 {
                        acc[(bc * oh + gy) * ow + gx] += wt * img[(bc * ph + py) * pw + px];
                    }
                }
            }
        }
    }
    for bc in 0..b * 3 {
        for i in 0..oh * ow {
            acc[bc * oh * ow + i] /= wsum[i];
        }
    }
    Tensor::from_vec(acc, (b, 3, oh, ow), &Device::Cpu)
}

#[cfg(test)]
mod tiled_tests {
    use super::*;

    /// Eine „VAE“, die jedes Latent-Pixel auf 8×8 hochskaliert, muss gekachelt
    /// exakt dasselbe liefern wie am Stück.
    #[test]
    fn tiled_matches_full_for_local_decoder() -> Result<()> {
        let dec = |l: &Tensor| -> Result<Tensor> {
            let l = l.narrow(1, 0, 3)?;
            l.upsample_nearest2d(l.dim(2)? * 8, l.dim(3)? * 8)
        };
        let lat = Tensor::randn(0f32, 1.0, (1, 16, 40, 56), &Device::Cpu)?;
        let full = dec(&lat)?;
        for tile in [(24, 24), (40, 30), (17, 56)] {
            let tiled = decode_tiled(&dec, &lat, tile, 8)?;
            let diff = (&full - tiled)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(diff < 1e-4, "Abweichung {diff} bei {tile:?}");
        }
        Ok(())
    }
}
