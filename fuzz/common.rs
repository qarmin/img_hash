use arbitrary::Arbitrary;
use image_hasher::{BitOrder, FilterType, HashAlg, HasherConfig, ImageHash};

#[derive(Arbitrary, Debug, Clone, Copy)]
pub enum Alg {
    Mean,
    Median,
    Gradient,
    VertGradient,
    DoubleGradient,
    Blockhash,
}

#[derive(Arbitrary, Debug, Clone, Copy)]
pub enum Filter {
    Nearest,
    Triangle,
    CatmullRom,
    Gaussian,
    Lanczos3,
}

#[derive(Arbitrary, Debug, Clone, Copy)]
pub enum Color {
    Gray,
    GrayAlpha,
    Rgb,
    Rgba,
    #[cfg(feature = "unstable_imagia")]
    Cmyk,
    Gray16,
    GrayAlpha16,
    Rgb16,
    Rgba16,
}

#[derive(Arbitrary, Debug)]
pub struct Case {
    pub alg: Alg,
    pub filter: Filter,
    pub dct: bool,
    pub msb_first: bool,
    pub gauss: Option<(u8, u8)>,
    pub hash_width: u8,
    pub hash_height: u8,
    pub width: u16,
    pub height: u16,
    pub color: Color,
    pub pixels: Vec<u8>,
}

const MAX_IMAGE_SIDE: u32 = 192;
const MAX_IMAGE_PIXELS: u32 = 16 * 1024;
const MAX_HASH_SIDE: u32 = 48;
const GAUSS_SIGMA_STEP: f32 = 0.5;

impl Case {
    pub fn hash_size(&self) -> (u32, u32) {
        (
            u32::from(self.hash_width) % MAX_HASH_SIDE + 1,
            u32::from(self.hash_height) % MAX_HASH_SIDE + 1,
        )
    }

    pub fn image_size(&self) -> (u32, u32) {
        let width = u32::from(self.width) % MAX_IMAGE_SIDE + 1;
        let height = (u32::from(self.height) % MAX_IMAGE_SIDE + 1).min(MAX_IMAGE_PIXELS / width);
        (width, height)
    }

    pub fn config(&self) -> HasherConfig {
        let (hash_width, hash_height) = self.hash_size();
        let mut config = HasherConfig::new()
            .hash_alg(match self.alg {
                Alg::Mean => HashAlg::Mean,
                Alg::Median => HashAlg::Median,
                Alg::Gradient => HashAlg::Gradient,
                Alg::VertGradient => HashAlg::VertGradient,
                Alg::DoubleGradient => HashAlg::DoubleGradient,
                Alg::Blockhash => HashAlg::Blockhash,
            })
            .resize_filter(match self.filter {
                Filter::Nearest => FilterType::Nearest,
                Filter::Triangle => FilterType::Triangle,
                Filter::CatmullRom => FilterType::CatmullRom,
                Filter::Gaussian => FilterType::Gaussian,
                Filter::Lanczos3 => FilterType::Lanczos3,
            })
            .bit_order(if self.msb_first {
                BitOrder::MsbFirst
            } else {
                BitOrder::LsbFirst
            })
            .hash_size(hash_width, hash_height);
        if self.dct {
            config = config.preproc_dct();
        }
        if let Some((a, b)) = self.gauss {
            config = config.preproc_diff_gauss_sigmas(f32::from(a) * GAUSS_SIGMA_STEP, f32::from(b) * GAUSS_SIGMA_STEP);
        }
        config
    }

    fn fill<T: Copy + Default>(&self, len: usize, convert: impl Fn(u8) -> T) -> Vec<T> {
        if self.pixels.is_empty() {
            return vec![T::default(); len];
        }
        self.pixels.iter().copied().cycle().take(len).map(convert).collect()
    }
}

#[cfg(feature = "imagers")]
#[cfg(not(feature = "unstable_imagia"))]
pub fn build_image(case: &Case) -> image::DynamicImage {
    use image::{DynamicImage, ImageBuffer};

    let (w, h) = case.image_size();
    let n = (w * h) as usize;
    let wide = |b: u8| u16::from(b) * 257;
    match case.color {
        Color::Gray => DynamicImage::ImageLuma8(ImageBuffer::from_raw(w, h, case.fill(n, |b| b)).unwrap()),
        Color::GrayAlpha => DynamicImage::ImageLumaA8(ImageBuffer::from_raw(w, h, case.fill(n * 2, |b| b)).unwrap()),
        Color::Rgb => DynamicImage::ImageRgb8(ImageBuffer::from_raw(w, h, case.fill(n * 3, |b| b)).unwrap()),
        Color::Rgba => DynamicImage::ImageRgba8(ImageBuffer::from_raw(w, h, case.fill(n * 4, |b| b)).unwrap()),
        Color::Gray16 => DynamicImage::ImageLuma16(ImageBuffer::from_raw(w, h, case.fill(n, wide)).unwrap()),
        Color::GrayAlpha16 => DynamicImage::ImageLumaA16(ImageBuffer::from_raw(w, h, case.fill(n * 2, wide)).unwrap()),
        Color::Rgb16 => DynamicImage::ImageRgb16(ImageBuffer::from_raw(w, h, case.fill(n * 3, wide)).unwrap()),
        Color::Rgba16 => DynamicImage::ImageRgba16(ImageBuffer::from_raw(w, h, case.fill(n * 4, wide)).unwrap()),
    }
}

#[cfg(feature = "unstable_imagia")]
pub fn build_image(case: &Case) -> imagia::Image {
    use imagia::{ColorType, Image};

    let (w, h) = case.image_size();
    let n = (w * h) as usize;
    let wide = |b: u8| u16::from(b) * 257;
    let (color, channels, sixteen) = match case.color {
        Color::Gray => (ColorType::Gray, 1, false),
        Color::GrayAlpha => (ColorType::GrayAlpha, 2, false),
        Color::Rgb => (ColorType::Rgb, 3, false),
        Color::Rgba => (ColorType::Rgba, 4, false),
        Color::Cmyk => (ColorType::Cmyk, 4, false),
        Color::Gray16 => (ColorType::Gray, 1, true),
        Color::GrayAlpha16 => (ColorType::GrayAlpha, 2, true),
        Color::Rgb16 => (ColorType::Rgb, 3, true),
        Color::Rgba16 => (ColorType::Rgba, 4, true),
    };
    if sixteen {
        Image::from_u16(w, h, 16, color, case.fill(n * channels, wide)).unwrap()
    } else {
        Image::from_u8(w, h, color, case.fill(n * channels, |b| b)).unwrap()
    }
}

pub fn check_hash_invariants(hash: &ImageHash, again: &ImageHash) {
    assert!(!hash.as_bytes().is_empty(), "empty hash");
    assert_eq!(hash, again, "hashing is not deterministic");
    assert_eq!(hash.dist(again), 0);
    let decoded = ImageHash::<Box<[u8]>>::from_base64(&hash.to_base64()).expect("own base64 must decode");
    assert_eq!(&decoded, hash, "base64 roundtrip");
}
