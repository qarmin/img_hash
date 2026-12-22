use std::borrow::Cow;

use imagia::{
    ColorType, Pixels,
    ops::{Filter, Luma, to_8bit},
};
use serde::{Deserialize, Serialize};

/// Grayscale 8-bit image used internally by the hashing algorithms.
pub type GrayImage = imagia::Image;

/// Filters available for resizing images in the `imagia` backend.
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
/// Currently only implemented for [`imagia::Image`], of any color type and bit depth.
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

fn as_8bit(img: &imagia::Image) -> Cow<'_, imagia::Image> {
    if img.as_u8().is_some() {
        Cow::Borrowed(img)
    } else {
        Cow::Owned(to_8bit(img))
    }
}

impl Image for imagia::Image {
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
            Cow::Owned(self.to_gray8_with(Luma::Bt709))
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

impl DiffImage for imagia::Image {
    fn diff_inplace(&mut self, other: &Self) {
        Self::diff_inplace(self, other).expect("diffed images must be 8-bit with the same size and color type");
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

/// Relative shrink of the source box, enough to absorb the rounding error of `imagia`'s row band maths.
const RESIZE_RETRY_SHRINK: f64 = 1e-9;

pub(crate) fn resize_gray(img: &GrayImage, width: u32, height: u32, filter: FilterType) -> Vec<u8> {
    let resized = img.resize(width, height, filter.into()).or_else(|_| {
        // imagia 0.3.0 fails for some source heights (e.g. 99 -> 37) because `step * rows` ends slightly past the image
        let source = (
            0.0,
            0.0,
            f64::from(img.width()),
            f64::from(img.height()) * (1.0 - RESIZE_RETRY_SHRINK),
        );
        img.resize_crop(source, width, height, filter.into())
    });
    let resized = resized.expect("resize of a gray image to a non-empty size cannot fail");
    match resized.into_pixels() {
        Pixels::U8(data) => data,
        Pixels::U16(_) => unreachable!("resizing an 8-bit image keeps 8 bits"),
    }
}
