//! Bilder speichern/laden inkl. Generierungsinfos.

use crate::config::{ImageFormat, OutputSettings};
use image::RgbImage;
use std::io::BufWriter;
use std::path::Path;

/// Speichert ein Bild. PNG bekommt den Infotext als `parameters`-Textchunk
/// (genau wie Forge). Bei JPEG/WebP wird der Infotext in eine `.txt` geschrieben.
pub fn save_image(
    img: &RgbImage,
    path: &Path,
    infotext: &str,
    out: &OutputSettings,
) -> anyhow::Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    match out.format {
        ImageFormat::Png => save_png(img, path, infotext)?,
        ImageFormat::Jpeg => {
            let f = BufWriter::new(std::fs::File::create(path)?);
            let enc =
                image::codecs::jpeg::JpegEncoder::new_with_quality(f, out.quality.clamp(1, 100));
            img.write_with_encoder(enc)?;
        }
        ImageFormat::Webp => {
            // Der reine Rust-Encoder kann nur verlustfrei.
            let f = BufWriter::new(std::fs::File::create(path)?);
            img.write_with_encoder(image::codecs::webp::WebPEncoder::new_lossless(f))?;
        }
    }
    if out.save_txt || out.format != ImageFormat::Png {
        std::fs::write(path.with_extension("txt"), infotext)?;
    }
    Ok(())
}

pub fn save_png(img: &RgbImage, path: &Path, infotext: &str) -> anyhow::Result<()> {
    let f = BufWriter::new(std::fs::File::create(path)?);
    let mut enc = png::Encoder::new(f, img.width(), img.height());
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    if !infotext.is_empty() {
        // iTXt (UTF-8) wie PIL bei Nicht-ASCII; Forge/A1111 lesen beides.
        if infotext.is_ascii() {
            enc.add_text_chunk("parameters".into(), infotext.into())?;
        } else {
            enc.add_itxt_chunk("parameters".into(), infotext.into())?;
        }
    }
    let mut w = enc.write_header()?;
    w.write_image_data(img.as_raw())?;
    w.finish()?;
    Ok(())
}

/// Infotext aus einem PNG lesen (Forge, A1111, FluxForge).
pub fn read_png_infotext(path: &Path) -> anyhow::Result<Option<String>> {
    let dec = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(path)?));
    let reader = dec.read_info()?;
    let info = reader.info();
    for t in &info.uncompressed_latin1_text {
        if t.keyword == "parameters" {
            return Ok(Some(t.text.clone()));
        }
    }
    for t in &info.compressed_latin1_text {
        if t.keyword == "parameters" {
            return Ok(Some(t.get_text()?));
        }
    }
    for t in &info.utf8_text {
        if t.keyword == "parameters" {
            return Ok(Some(t.get_text()?));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_infotext_roundtrip() {
        let p = std::env::temp_dir().join(format!("ff_png_{}.png", std::process::id()));
        let img = RgbImage::from_pixel(16, 16, image::Rgb([10, 20, 30]));
        save_png(&img, &p, "a cat\nSteps: 20, Seed: 1").unwrap();
        assert_eq!(
            read_png_infotext(&p).unwrap().as_deref(),
            Some("a cat\nSteps: 20, Seed: 1")
        );
        save_png(&img, &p, "Füchse im Schnee\nSteps: 20").unwrap();
        assert_eq!(
            read_png_infotext(&p).unwrap().as_deref(),
            Some("Füchse im Schnee\nSteps: 20")
        );
        let _ = std::fs::remove_file(&p);
    }
}
