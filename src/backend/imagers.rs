use std::borrow::Cow;
use std::ops;

pub use image::GrayImage;
pub use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, ImageBuffer, Pixel, imageops};
use serde::{Deserialize, Serialize};

/// Shorthand trait bound for APIs in this crate.
///
/// Currently only implemented for the types provided by `image` with 8-bit channels.
pub trait Image: GenericImageView + 'static {
    /// The equivalent `ImageBuffer` type for this container.
    type Buf: Image + DiffImage;

    /// Grayscale the image, reducing to 8 bit depth and dropping the alpha channel.
    fn to_grayscale(&self) -> Cow<'_, GrayImage>;

    /// Blur the image with the given `Gaussian` sigma.
    fn blur(&self, sigma: f32) -> Self::Buf;

    /// Iterate over the image, passing each pixel's coordinates and values in `u8` to the closure.
    ///
    /// The iteration order is unspecified but each pixel **must** be visited exactly _once_.
    ///
    /// If the pixel's channels are wider than 8 bits then the values should be scaled to
    /// `[0, 255]`, not truncated.
    ///
    /// ### Note
    /// If the pixel data length is 2 or 4, the last index is assumed to be the alpha channel.
    /// A pixel data length outside of `[1, 4]` will cause a panic.
    fn foreach_pixel8<F>(&self, foreach: F)
    where
        F: FnMut(u32, u32, &[u8]);
}

/// Image types that can be diffed.
pub trait DiffImage {
    /// Subtract the pixel values of `other` from `self` in-place.
    fn diff_inplace(&mut self, other: &Self);
}

#[cfg(not(feature = "nightly"))]
impl<P, C> Image for ImageBuffer<P, C>
where
    P: Pixel<Subpixel = u8> + 'static,
    C: ops::Deref<Target = [u8]> + 'static,
{
    type Buf = ImageBuffer<P, Vec<u8>>;

    fn to_grayscale(&self) -> Cow<'_, GrayImage> {
        Cow::Owned(imageops::grayscale(self))
    }

    fn blur(&self, sigma: f32) -> Self::Buf {
        imageops::blur(self, sigma)
    }

    fn foreach_pixel8<F>(&self, mut foreach: F)
    where
        F: FnMut(u32, u32, &[u8]),
    {
        self.enumerate_pixels()
            .for_each(|(x, y, px)| foreach(x, y, px.channels()));
    }
}

#[cfg(feature = "nightly")]
impl<P, C> Image for ImageBuffer<P, C>
where
    P: Pixel<Subpixel = u8> + 'static,
    C: ops::Deref<Target = [u8]> + 'static,
{
    type Buf = ImageBuffer<P, Vec<u8>>;

    default fn to_grayscale(&self) -> Cow<'_, GrayImage> {
        Cow::Owned(imageops::grayscale(self))
    }

    default fn blur(&self, sigma: f32) -> Self::Buf {
        imageops::blur(self, sigma)
    }

    default fn foreach_pixel8<F>(&self, mut foreach: F)
    where
        F: FnMut(u32, u32, &[u8]),
    {
        self.enumerate_pixels()
            .for_each(|(x, y, px)| foreach(x, y, px.channels()));
    }
}

impl<P> DiffImage for ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8> + 'static,
{
    fn diff_inplace(&mut self, other: &Self) {
        self.iter_mut().zip(other.iter()).for_each(|(l, r)| {
            *l = 255 - r.saturating_sub(*l);
        });
    }
}

impl Image for DynamicImage {
    type Buf = image::RgbaImage;

    fn to_grayscale(&self) -> Cow<'_, GrayImage> {
        self.as_luma8()
            .map_or_else(|| Cow::Owned(self.to_luma8()), Cow::Borrowed)
    }

    fn blur(&self, sigma: f32) -> Self::Buf {
        imageops::blur(self, sigma)
    }

    fn foreach_pixel8<F>(&self, mut foreach: F)
    where
        F: FnMut(u32, u32, &[u8]),
    {
        self.pixels()
            .for_each(|(x, y, px)| foreach(x, y, px.channels()));
    }
}

#[cfg(feature = "nightly")]
impl Image for GrayImage {
    // type Buf = GrayImage;

    // Avoids copying
    fn to_grayscale(&self) -> Cow<'_, GrayImage> {
        Cow::Borrowed(self)
    }
}

pub(crate) fn dimensions<I: Image>(img: &I) -> (u32, u32) {
    img.dimensions()
}

pub(crate) fn channel_count<I: Image>(_img: &I) -> u32 {
    <<I as GenericImageView>::Pixel as Pixel>::CHANNEL_COUNT as u32
}

/// Provide Serde a typedef for `image::FilterType`: <https://serde.rs/remote-derive.html>
/// This is automatically checked, if Serde complains then double-check with the original definition
#[derive(Serialize, Deserialize)]
#[serde(remote = "FilterType")]
pub(crate) enum SerdeFilterType {
    Nearest,
    Triangle,
    CatmullRom,
    Gaussian,
    Lanczos3,
}

pub(crate) fn debug_filter_type(ft: FilterType) -> &'static str {
    use FilterType::{CatmullRom, Gaussian, Lanczos3, Nearest, Triangle};

    match ft {
        Triangle => "Triangle",
        Nearest => "Nearest",
        CatmullRom => "CatmullRom",
        Lanczos3 => "Lanczos3",
        Gaussian => "Gaussian",
    }
}

#[cfg(feature = "fast_resize_unstable")]
pub(crate) fn resize_gray(img: &GrayImage, width: u32, height: u32, filter: FilterType) -> Vec<u8> {
    use fast_image_resize::{ResizeAlg, ResizeOptions, Resizer};

    let src_image: DynamicImage = img.clone().into();
    let mut dst_image = DynamicImage::ImageLuma8(GrayImage::new(width, height));

    let mut resizer = Resizer::new();
    let resize_alg = match filter {
        FilterType::Nearest => ResizeAlg::Nearest,
        FilterType::Triangle => ResizeAlg::Convolution(fast_image_resize::FilterType::Bilinear),
        FilterType::CatmullRom => ResizeAlg::Convolution(fast_image_resize::FilterType::CatmullRom),
        FilterType::Gaussian => ResizeAlg::Convolution(fast_image_resize::FilterType::Gaussian),
        FilterType::Lanczos3 => ResizeAlg::Convolution(fast_image_resize::FilterType::Lanczos3),
    };

    let resize_options = ResizeOptions::new().resize_alg(resize_alg);
    // TODO - probably here this should be handled better, than simple fallback to imageops::resize
    if resizer
        .resize(&src_image, &mut dst_image, Some(&resize_options))
        .is_err()
    {
        return imageops::resize(img, width, height, filter).to_vec();
    }

    dst_image.into_bytes()
}

#[cfg(not(feature = "fast_resize_unstable"))]
pub(crate) fn resize_gray(img: &GrayImage, width: u32, height: u32, filter: FilterType) -> Vec<u8> {
    imageops::resize(img, width, height, filter).to_vec()
}
