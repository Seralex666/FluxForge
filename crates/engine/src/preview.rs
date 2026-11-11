//! Live-Vorschau: Latent → RGB per linearer Projektion (wie Forge „Approx cheap“).

use candle_core::{DType, Device, Result, Tensor};
use fluxforge_core::flux::{LATENT_RGB_BIAS, LATENT_RGB_FACTORS};
use image::RgbImage;

/// `latent`: (B, 16, H/8, W/8) im skalierten Latent-Raum. Liefert ein Bild je Batch-Element
/// in Latent-Auflösung (1/8 der Endgröße).
pub fn approx_rgb(latent: &Tensor) -> Result<Vec<RgbImage>> {
    let latent = latent.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
    let (b, c, h, w) = latent.dims4()?;
    let factors: Vec<f32> = LATENT_RGB_FACTORS.iter().flatten().copied().collect();
    let f = Tensor::from_vec(factors, (16, 3), &Device::Cpu)?;
    let bias = Tensor::new(&LATENT_RGB_BIAS, &Device::Cpu)?;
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
