use std::borrow::Cow;

use imgalifier::ops::{Filter, to_8bit};
use imgalifier::{ColorType, Pixels};
use serde::{Deserialize, Serialize};

/// Grayscale 8-bit image used internally by the hashing algorithms.
pub type GrayImage = imgalifier::Image;

/// Filters available for resizing images in the `imgalifier` backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FilterType {
    /// Nearest neighbor
    Nearest,
    /// Linear filter
    Triangle,
    /// Cubic Catmull-Rom filter
    CatmullRom,
    /// Gaussian filter
    Gaussian,
    /// Lanczos with window 3
    Lanczos3,
}

impl From<FilterType> for Filter {
    fn from(filter: FilterType) -> Self {
        match filter {
            FilterType::Nearest => Self::Nearest,
            FilterType::Triangle => Self::Bilinear,
            FilterType::CatmullRom => Self::CatmullRom,
            FilterType::Gaussian => Self::Gaussian,
            FilterType::Lanczos3 => Self::Lanczos3,
        }
    }
}

/// Shorthand trait bound for APIs in this crate.
///
/// Currently only implemented for [`imgalifier::Image`], of any color type and bit depth.
pub trait Image: 'static {
    /// The equivalent owned image type for this container.
    type Buf: Image + DiffImage;

    /// Width and height of the image in pixels.
    fn dimensions(&self) -> (u32, u32);

    /// Number of channels in each pixel, including alpha.
    fn channel_count(&self) -> u32;

    /// Grayscale the image, reducing to 8 bit depth and dropping the alpha channel.
    fn to_grayscale(&self) -> Cow<'_, GrayImage>;

    /// Blur the image with the given `Gaussian` sigma.
    fn blur(&self, sigma: f32) -> Self::Buf;

    /// Iterate over the image, passing each pixel's coordinates and values in `u8` to the closure.
    ///
    /// The iteration order is unspecified but each pixel **must** be visited exactly _once_.
    ///
    /// If the pixel's channels are wider than 8 bits then the values are scaled to
    /// `[0, 255]`, not truncated.
    ///
    /// ### Note
    /// If the pixel data length is 2 or 4, the last index is assumed to be the alpha channel.
    fn foreach_pixel8<F>(&self, foreach: F)
    where
        F: FnMut(u32, u32, &[u8]);
}

/// Image types that can be diffed.
pub trait DiffImage {
    /// Subtract the pixel values of `other` from `self` in-place.
    fn diff_inplace(&mut self, other: &Self);
}

/// Same weights as image-rs, imgalifier's own `to_gray8` uses BT.601 which changes ~8% of the hash bits.
fn rec709_luma(r: u8, g: u8, b: u8) -> u8 {
    ((2126 * u32::from(r) + 7152 * u32::from(g) + 722 * u32::from(b)) / 10000) as u8
}

fn as_8bit(img: &imgalifier::Image) -> Cow<'_, imgalifier::Image> {
    if img.as_u8().is_some() {
        Cow::Borrowed(img)
    } else {
        Cow::Owned(to_8bit(img))
    }
}

impl Image for imgalifier::Image {
    type Buf = Self;

    fn dimensions(&self) -> (u32, u32) {
        (self.width(), self.height())
    }

    fn channel_count(&self) -> u32 {
        self.channels() as u32
    }

    fn to_grayscale(&self) -> Cow<'_, GrayImage> {
        match self.color() {
            ColorType::Gray if self.as_u8().is_some() => Cow::Borrowed(self),
            ColorType::Rgb | ColorType::Rgba => {
                let mut luma = Vec::with_capacity(self.pixel_count());
                Self::foreach_pixel8(self, |_, _, px| luma.push(rec709_luma(px[0], px[1], px[2])));
                Cow::Owned(
                    Self::from_u8(self.width(), self.height(), ColorType::Gray, luma)
                        .expect("one luma byte per pixel matches the image size"),
                )
            }
            ColorType::Gray | ColorType::GrayAlpha => Cow::Owned(self.to_gray8()),
        }
    }

    fn blur(&self, sigma: f32) -> Self::Buf {
        // Same fallback as image-rs for a non-positive sigma
        let sigma = if sigma > 0.0 { sigma } else { 1.0 };
        as_8bit(self)
            .gaussian_blur(sigma)
            .expect("gaussian blur of a valid image with positive sigma cannot fail")
    }

    fn foreach_pixel8<F>(&self, foreach: F)
    where
        F: FnMut(u32, u32, &[u8]),
    {
        Self::foreach_pixel8(self, foreach);
    }
}

impl DiffImage for imgalifier::Image {
    fn diff_inplace(&mut self, other: &Self) {
        Self::diff_inplace(self, other)
            .expect("diffed images must be 8-bit with the same size and color type");
    }
}

pub(crate) fn dimensions<I: Image>(img: &I) -> (u32, u32) {
    img.dimensions()
}

pub(crate) fn channel_count<I: Image>(img: &I) -> u32 {
    img.channel_count()
}

pub(crate) fn debug_filter_type(filter: FilterType) -> &'static str {
    match filter {
        FilterType::Nearest => "Nearest",
        FilterType::Triangle => "Triangle",
        FilterType::CatmullRom => "CatmullRom",
        FilterType::Gaussian => "Gaussian",
        FilterType::Lanczos3 => "Lanczos3",
    }
}

pub(crate) fn resize_gray(img: &GrayImage, width: u32, height: u32, filter: FilterType) -> Vec<u8> {
    let resized = img
        .resize(width, height, filter.into())
        .expect("resize of a gray image to a non-empty size cannot fail");
    match resized.into_pixels() {
        Pixels::U8(data) => data,
        Pixels::U16(_) => unreachable!("resizing an 8-bit image keeps 8 bits"),
    }
}
