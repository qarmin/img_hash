use std::borrow::Cow;

use imgalifier::ops::{Filter, to_8bit};
use imgalifier::{ColorType, Pixels};
use serde::{Deserialize, Serialize};

/// Grayscale 8-bit image used internally by the hashing algorithms.
pub type GrayImage = imgalifier::Image;

/// Filters available for resizing images in the `imgalifier` backend.
///
/// Compared to the `imagers` backend there is no `Gaussian` filter, because `imgalifier` does not expose it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FilterType {
    /// Nearest neighbor
    Nearest,
    /// Linear filter
    Triangle,
    /// Cubic Catmull-Rom filter
    CatmullRom,
    /// Lanczos with window 3
    Lanczos3,
}

impl From<FilterType> for Filter {
    fn from(filter: FilterType) -> Self {
        match filter {
            FilterType::Nearest => Self::Nearest,
            FilterType::Triangle => Self::Bilinear,
            FilterType::CatmullRom => Self::CatmullRom,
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
        if self.color() == ColorType::Gray && self.as_u8().is_some() {
            Cow::Borrowed(self)
        } else {
            Cow::Owned(as_8bit(self).to_color(ColorType::Gray))
        }
    }

    fn blur(&self, sigma: f32) -> Self::Buf {
        // Same fallback as image-rs for a non-positive sigma
        let sigma = if sigma > 0.0 { sigma } else { 1.0 };
        as_8bit(self)
            .gaussian_blur(sigma)
            .expect("gaussian blur of a valid image with positive sigma cannot fail")
    }

    fn foreach_pixel8<F>(&self, mut foreach: F)
    where
        F: FnMut(u32, u32, &[u8]),
    {
        let img = as_8bit(self);
        let data = img.as_u8().expect("8-bit image stores u8 samples");
        let (width, channels) = (img.width() as usize, img.channels());
        for (i, px) in data.chunks_exact(channels).enumerate() {
            foreach((i % width) as u32, (i / width) as u32, px);
        }
    }
}

impl DiffImage for imgalifier::Image {
    fn diff_inplace(&mut self, other: &Self) {
        let (left, right) = (as_8bit(self), as_8bit(other));
        let (Some(left_data), Some(right_data)) = (left.as_u8(), right.as_u8()) else {
            unreachable!("8-bit image stores u8 samples");
        };
        let diff: Vec<u8> = left_data
            .iter()
            .zip(right_data)
            .map(|(l, r)| 255 - r.saturating_sub(*l))
            .collect();
        *self = Self::from_u8(left.width(), left.height(), left.color(), diff)
            .expect("diffed images must have the same size and color type");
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
