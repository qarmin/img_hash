//! A crate that provides several perceptual hashing algorithms for images.
//! Supports images opened with the [image] crate from Piston (default `imagers` feature)
//! or decoded with [imgalifier] (`imgalifier` feature).
//!
#![cfg_attr(
    not(feature = "imgalifier"),
    doc = r#"
```rust,no_run
use image_hasher::{HasherConfig, HashAlg};

let image1 = image::open("image1.png").unwrap();
let image2 = image::open("image2.png").unwrap();

let hasher = HasherConfig::new().to_hasher();

let hash1 = hasher.hash_image(&image1);
let hash2 = hasher.hash_image(&image2);

println!("Image1 hash: {}", hash1.to_base64());
println!("Image2 hash: {}", hash2.to_base64());

println!("Hamming Distance: {}", hash1.dist(&hash2));
```
"#
)]
#![cfg_attr(
    feature = "imgalifier",
    doc = r#"
```rust,no_run
use image_hasher::{HasherConfig, HashAlg};

let image1 = imgalifier::decode(&std::fs::read("image1.png").unwrap()).unwrap();
let image2 = imgalifier::decode(&std::fs::read("image2.png").unwrap()).unwrap();

let hasher = HasherConfig::new().to_hasher();

let hash1 = hasher.hash_image(&image1);
let hash2 = hasher.hash_image(&image2);

println!("Image1 hash: {}", hash1.to_base64());
println!("Image2 hash: {}", hash2.to_base64());

println!("Hamming Distance: {}", hash1.dist(&hash2));
```
"#
)]
//! [image]: https://github.com/PistonDevelopers/image
//! [imgalifier]: https://github.com/qarmin/imgalifier
#![deny(missing_docs)]
#![cfg_attr(feature = "nightly", feature(specialization))]

#[macro_use]
extern crate serde;

use std::borrow::Cow;
use std::fmt;
use std::marker::PhantomData;

pub use alg::{BitOrder, HashAlg};
pub use backend::{DiffImage, FilterType, Image};
use backend::{GrayImage, debug_filter_type, resize_gray};
use base64::Engine;
use dct::DctCtxt;
use serde::{Deserialize, Serialize};
pub(crate) use traits::BitSet;
pub use traits::HashBytes;

mod dct;

mod alg;
mod backend;
mod traits;

/// **Start here**. Configuration builder for [`Hasher`](::Hasher).
///
/// Playing with the various options on this struct allows you to tune the performance of image
/// hashing to your needs.
///
/// Sane, reasonably fast defaults are provided by the [`::new()`](#method.new) constructor. If
/// you just want to start hashing images and don't care about the details, it's as simple as:
///
/// ```rust
/// use image_hasher::HasherConfig;
///
/// let hasher = HasherConfig::new().to_hasher();
/// // hasher.hash_image(image);
/// ```
///
/// # Configuration Options
/// The hash API is highly configurable to tune both performance characteristics and hash
/// resilience.
///
/// ### Hash Size
/// Setter: [`.hash_size()`](#method.hash_size)
///
/// Dimensions of the final hash, as width x height, in bits. A hash size of `8, 8` produces an
/// 8 x 8 bit (8 byte) hash. Larger hash sizes take more time to compute as well as more memory,
/// but aren't necessarily better for comparing images. The best hash size depends on both
/// the [hash algorithm](#hash-algorithm) and the input dataset. If your images are mostly
/// wide aspect ratio (landscape) then a larger width and a smaller height hash size may be
/// preferable. Optimal values can really only be discovered empirically though.
///
/// (As the author experiments, suggested values will be added here for various algorithms.)
///
/// ### Hash Algorithm
/// Setter: [`.hash_alg()`](#method.hash_alg)
/// Definition: [`HashAlg`](enum.HashAlg.html)
///
/// Multiple methods of calculating image hashes are provided in this crate under the `HashAlg`
/// enum. Each algorithm is different but they all produce the same size hashes as governed by
/// `hash_size`.
///
/// ### Hash Bytes Container / `B` Type Param
/// Use [`with_bytes_type::<B>()`](#method.with_bytes_type) instead of `new()` to customize.
///
/// This hash API allows you to specify the bytes container type for generated hashes. The default
/// allows for any arbitrary hash size (see above) but requires heap-allocation. Instead, you
/// can select an array type which allows hashes to be allocated inline, but requires consideration
/// of the possible sizes of hash you want to generate so you don't waste memory.
///
/// Another advantage of using a constant-sized hash type is that the compiler may be able to
/// produce more optimal code for generating and comparing hashes.
///
/// ```rust
/// # use image_hasher::*;
///
/// // Use default container type, good for any hash size
/// let config = HasherConfig::new();
///
/// /// Inline hash container that exactly fits the default hash size
/// let config = HasherConfig::with_bytes_type::<[u8; 8]>();
/// ```
///
#[derive(Serialize, Deserialize)]
pub struct HasherConfig<B = Box<[u8]>> {
    width: u32,
    height: u32,
    gauss_sigmas: Option<[f32; 2]>,
    #[cfg_attr(not(feature = "imgalifier"), serde(with = "backend::SerdeFilterType"))]
    resize_filter: FilterType,
    dct: bool,
    hash_alg: HashAlg,
    bit_order: BitOrder,
    _bytes_type: PhantomData<B>,
}

impl HasherConfig<Box<[u8]>> {
    /// Construct a new hasher config with sane, reasonably fast defaults.
    ///
    /// A default hash container type is provided as a default type parameter which is guaranteed
    /// to fit any hash size.
    pub fn new() -> Self {
        Self::with_bytes_type()
    }

    /// Construct a new config with the selected [`HashBytes`](trait.HashBytes.html) impl.
    ///
    /// You may opt for an array type which allows inline allocation of hash data.
    ///
    /// ### Note
    /// The default hash size requires 64 bits / 8 bytes of storage. You can change this
    /// with [`.hash_size()`](#method.hash_size).
    pub fn with_bytes_type<B_: HashBytes>() -> HasherConfig<B_> {
        HasherConfig {
            width: 8,
            height: 8,
            gauss_sigmas: None,
            resize_filter: FilterType::Lanczos3,
            dct: false,
            hash_alg: HashAlg::Gradient,
            bit_order: BitOrder::LsbFirst,
            _bytes_type: PhantomData,
        }
    }
}

impl Default for HasherConfig<Box<[u8]>> {
    fn default() -> Self {
        Self::new()
    }
}

impl<B: HashBytes> HasherConfig<B> {
    /// Set a new hash width and height; these can be the same.
    ///
    /// The number of bits in the resulting hash will be `width * height`. If you are using
    /// a fixed-size `HashBytes` type then you must ensure it can hold at least this many bits.
    /// You can check this with [`HashBytes::max_bits()`](#method.max_bits).
    ///
    /// ### Rounding Behavior
    /// Certain hash algorithms need to round this value to function properly:
    ///
    /// * [`DoubleGradient`](enum.HashAlg.html#variant.DoubleGradient) rounds to the next multiple of 2;
    /// * [`Blockhash`](enum.HashAlg.html#variant.Blockhash) rounds to the next multiple of 4.
    ///
    /// If the chosen values already satisfy these requirements then nothing is changed.
    ///
    /// ### Recommended Values
    /// The hash granularity increases with `width * height`, although there are diminishing
    /// returns for higher values. Start small. A good starting value to try is `8, 8`.
    ///
    /// When using DCT preprocessing having `width` and `height` be the same value will improve
    /// hashing performance as only one set of coefficients needs to be used.
    #[must_use]
    pub fn hash_size(self, width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            ..self
        }
    }

    /// Set the filter used to resize images during hashing.
    ///
    /// Note when picking a filter that images are almost always reduced in size.
    /// Has no effect with the Blockhash algorithm as it does not resize.
    #[must_use]
    pub fn resize_filter(self, resize_filter: FilterType) -> Self {
        Self {
            resize_filter,
            ..self
        }
    }

    /// Set the algorithm used to generate hashes.
    ///
    /// Each algorithm has different performance characteristics.
    #[must_use]
    pub fn hash_alg(self, hash_alg: HashAlg) -> Self {
        Self { hash_alg, ..self }
    }

    /// Enable preprocessing with the Discrete Cosine Transform (DCT).
    ///
    /// Does nothing when used with [the Blockhash.io algorithm](HashAlg::Blockhash)
    /// which does not scale the image.
    /// (RFC: it would be possible to shoehorn a DCT into the Blockhash algorithm but it's
    /// not clear what benefits, if any, that would provide).
    ///
    /// After conversion to grayscale, the image is scaled down to `width * 2 x height * 2`
    /// and then the Discrete Cosine Transform is performed on the luminance values. The DCT
    /// essentially transforms the 2D image from the spatial domain with luminance values
    /// to a 2D frequency domain where the values are amplitudes of cosine waves. The resulting
    /// 2D matrix is then cropped to the low `width * height` corner and the
    /// configured hash algorithm is performed on that.
    ///
    /// In layman's terms, this essentially converts the image into a mathematical representation
    /// of the "broad strokes" of the data, which allows the subsequent hashing step to be more
    /// robust against changes that may otherwise produce different hashes, such as significant
    /// edits to portions of the image.
    ///
    /// However, on most machines this usually adds an additional 50-100% to the average hash time.
    ///
    /// This is a very similar process to JPEG compression, although the implementation is too
    /// different for this to be optimized specifically for JPEG encoded images.
    ///
    /// Further Reading:
    /// * <http://www.hackerfactor.com/blog/?/archives/432-Looks-Like-It.html>
    ///   Krawetz describes a "pHash" algorithm which is equivalent to Mean + DCT preprocessing here.
    ///   However there is nothing to say that DCT preprocessing cannot compose with other hash
    ///   algorithms; Gradient + DCT might well perform better in some aspects.
    /// * <https://en.wikipedia.org/wiki/Discrete_cosine_transform>
    #[must_use]
    pub fn preproc_dct(self) -> Self {
        Self { dct: true, ..self }
    }

    /// Enable preprocessing with the Difference of Gaussians algorithm with default sigma values.
    ///
    /// Recommended only for use with [the Blockhash.io algorithm](enum.HashAlg#variant.Blockhash)
    /// as it significantly reduces entropy in the scaled down image for other algorithms.
    ///
    /// See [`Self::preproc_diff_gauss_sigmas()](#method.preproc_diff_gauss_sigmas) for more info.
    #[must_use]
    pub fn preproc_diff_gauss(self) -> Self {
        self.preproc_diff_gauss_sigmas(5.0, 10.0)
    }

    /// Enable preprocessing with the Difference of Gaussians algorithm with the given sigma values.
    ///
    /// Recommended only for use with [the Blockhash.io algorithm](enum.HashAlg#variant.Blockhash)
    /// as it significantly reduces entropy in the scaled down image for other algorithms.
    ///
    /// After the image is converted to grayscale, it is blurred with a Gaussian blur using
    /// two different sigmas, and then the images are subtracted from each other. This reduces
    /// the image to just sharp transitions in luminance, i.e. edges. Varying the sigma values
    /// changes how sharp the edges are^[citation needed].
    ///
    /// Further reading:
    /// * <https://en.wikipedia.org/wiki/Difference_of_Gaussians>
    /// * <http://homepages.inf.ed.ac.uk/rbf/HIPR2/log.htm>
    ///   (Difference of Gaussians is an approximation of a Laplacian of Gaussian filter)
    #[must_use]
    pub fn preproc_diff_gauss_sigmas(self, sigma_a: f32, sigma_b: f32) -> Self {
        Self {
            gauss_sigmas: Some([sigma_a, sigma_b]),
            ..self
        }
    }

    /// Change the bit order of the resulting hash.
    ///
    /// After the image has been turned into a series of bits using the [`hash_alg`](#method.hash_alg)
    /// this series of bits has to be turned into a hash. There are two major ways this can be done.
    /// This library defaults to `BitOrder::LsbFirst`, meaning the first bit of the hash algo's output
    /// forms the least significant bit of the first byte of the hash. This means a hash alog output of
    /// 1011 0100 results in a hash of 0010 1101 (or 0x2E). For compatability with hashes created by
    /// other libraries there is the option to instead use `BitOrder::MsbFirst`, which would creat the
    /// hash 1011 0100 (0xB4)
    #[must_use]
    pub fn bit_order(self, bit_order: BitOrder) -> Self {
        Self { bit_order, ..self }
    }

    /// Create a [`Hasher`](struct.Hasher.html) from this config which can be used to hash images.
    ///
    /// ### Panics
    /// If the chosen hash size (`width x height`, rounded for the algorithm if necessary)
    /// is too large for the chosen container type (`B::max_bits()`).
    pub fn to_hasher(&self) -> Hasher<B> {
        let Self {
            hash_alg,
            width,
            height,
            gauss_sigmas,
            resize_filter,
            dct,
            bit_order,
            ..
        } = *self;

        let (width, height) = hash_alg.round_hash_size(width, height);

        assert!(
            (width * height) as usize <= B::max_bits(),
            "hash size too large for container: {width} x {height}",
        );

        // Blockhash doesn't resize the image so don't waste time calculating coefficients
        let dct_coeffs = if dct && hash_alg != HashAlg::Blockhash {
            // calculate the coefficients based on the resize dimensions
            let (dct_width, dct_height) = hash_alg.resize_dimensions(width, height);
            Some(DctCtxt::new(dct_width, dct_height))
        } else {
            None
        };

        Hasher {
            ctxt: HashCtxt {
                gauss_sigmas,
                dct_ctxt: dct_coeffs,
                width,
                height,
                resize_filter,
                bit_order,
            },
            hash_alg,
            bytes_type: PhantomData,
        }
    }
}

// cannot be derived because of `FilterType`
impl<B> fmt::Debug for HasherConfig<B> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_struct("HasherConfig")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("hash_alg", &self.hash_alg)
            .field("resize_filter", &debug_filter_type(self.resize_filter))
            .field("gauss_sigmas", &self.gauss_sigmas)
            .field("use_dct", &self.dct)
            .field("bit_order", &self.bit_order)
            .finish()
    }
}

/// Generates hashes for images.
///
/// Constructed via [`HasherConfig::to_hasher()`](struct.HasherConfig#method.to_hasher).
pub struct Hasher<B = Box<[u8]>> {
    ctxt: HashCtxt,
    hash_alg: HashAlg,
    bytes_type: PhantomData<B>,
}

impl<B> Hasher<B>
where
    B: HashBytes,
{
    /// Calculate a hash for the given image with the configured options.
    pub fn hash_image<I: Image>(&self, img: &I) -> ImageHash<B> {
        let hash = self.hash_alg.hash_image(&self.ctxt, img);
        ImageHash {
            hash,
            __backcompat: (),
        }
    }
}

enum CowImage<'a, I: Image> {
    Borrowed(&'a I),
    Owned(I::Buf),
}

impl<I: Image> CowImage<'_, I> {
    fn to_grayscale(&self) -> Cow<'_, GrayImage> {
        match *self {
            CowImage::Borrowed(img) => img.to_grayscale(),
            CowImage::Owned(ref img) => img.to_grayscale(),
        }
    }
}

enum HashVals {
    Floats(Vec<f32>),
    Bytes(Vec<u8>),
}

// TODO: implement `Debug`, needs adaptor for `FilterType`
struct HashCtxt {
    gauss_sigmas: Option<[f32; 2]>,
    dct_ctxt: Option<DctCtxt>,
    resize_filter: FilterType,
    bit_order: BitOrder,
    width: u32,
    height: u32,
}

impl HashCtxt {
    /// If Difference of Gaussians preprocessing is configured, produce a new image with it applied.
    fn gauss_preproc<'a, I: Image>(&self, image: &'a I) -> CowImage<'a, I> {
        if let Some([sigma_a, sigma_b]) = self.gauss_sigmas {
            let mut blur_a = image.blur(sigma_a);
            let blur_b = image.blur(sigma_b);
            blur_a.diff_inplace(&blur_b);

            CowImage::Owned(blur_a)
        } else {
            CowImage::Borrowed(image)
        }
    }

    /// If DCT preprocessing is configured, produce a vector of floats, otherwise a vector of bytes.
    fn calc_hash_vals(&self, img: &GrayImage, width: u32, height: u32) -> HashVals {
        if let Some(ref dct_ctxt) = self.dct_ctxt {
            let img_vals =
                resize_gray(img, dct_ctxt.width(), dct_ctxt.height(), self.resize_filter);
            let input_len = img_vals.len() + dct_ctxt.required_scratch();

            let mut vals_with_scratch = Vec::with_capacity(input_len);

            // put the image values in [..width * height] and provide scratch space
            vals_with_scratch.extend(img_vals.into_iter().map(|x| x as f32));
            // TODO: compare with `.set_len()`
            vals_with_scratch.resize(input_len, 0.);

            let hash_vals = dct_ctxt.dct_2d(vals_with_scratch);
            HashVals::Floats(dct_ctxt.crop_2d(hash_vals))
        } else {
            let img_vals = resize_gray(img, width, height, self.resize_filter);
            HashVals::Bytes(img_vals)
        }
    }
}

/// A struct representing an image processed by a perceptual hash.
/// For efficiency, does not retain a copy of the image data after hashing.
///
/// Get an instance with `ImageHash::hash()`.
#[derive(PartialEq, Eq, Hash, Debug, Clone)]
pub struct ImageHash<B = Box<[u8]>> {
    hash: B,
    __backcompat: (),
}

/// Error that can happen constructing a `ImageHash` from bytes.
#[derive(Debug, PartialEq, Eq)]
pub enum InvalidBytesError {
    /// Byte slice passed to `from_bytes` was the wrong length.
    BytesWrongLength {
        /// Number of bytes the `ImageHash` type expected.
        expected: usize,
        /// Number of bytes found when parsing the hash bytes.
        found: usize,
    },
    /// Input bytes slice was empty.
    BytesEmpty,
    /// String passed was not valid base64.
    Base64(base64::DecodeError),
}

impl<B: HashBytes> ImageHash<B> {
    /// Get the bytes of this hash.
    pub fn as_bytes(&self) -> &[u8] {
        self.hash.as_slice()
    }

    /// Create an `ImageHash` instance from the given bytes.
    ///
    /// ## Errors:
    /// Returns a `InvalidBytesError::BytesWrongLength` error if the slice passed can't fit in `B`.
    /// Returns `InvalidBytesError::BytesEmpty` if the input slice is empty.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, InvalidBytesError> {
        if bytes.is_empty() {
            return Err(InvalidBytesError::BytesEmpty);
        }

        if bytes.len() * 8 > B::max_bits() {
            return Err(InvalidBytesError::BytesWrongLength {
                expected: B::max_bits() / 8,
                found: bytes.len(),
            });
        }

        Ok(Self {
            hash: B::from_iter(bytes.iter().copied()),
            __backcompat: (),
        })
    }

    /// Calculate the Hamming distance between this and `other`.
    ///
    /// Equivalent to counting the 1-bits of the XOR of the two hashes.
    ///
    /// Essential to determining the perceived difference between `self` and `other`.
    ///
    /// ### Note
    /// This return value is meaningless if these two hashes are from different hash sizes or
    /// algorithms.
    pub fn dist(&self, other: &Self) -> u32 {
        BitSet::hamming(&self.hash, &other.hash)
    }

    /// Create an `ImageHash` instance from the given Base64-encoded string.
    ///
    /// ## Errors:
    /// Returns `InvalidBytesError::Base64(DecodeError::InvalidLength)` if the string wasn't valid base64.
    /// Otherwise returns the same errors as `from_bytes`.
    pub fn from_base64(encoded_hash: &str) -> Result<Self, InvalidBytesError> {
        let bytes = base64::engine::general_purpose::STANDARD_NO_PAD
            .decode(encoded_hash)
            .map_err(InvalidBytesError::Base64)?;

        Self::from_bytes(&bytes)
    }

    /// Get a Base64 string representing the bits of this hash.
    ///
    /// Mostly for printing convenience.
    pub fn to_base64(&self) -> String {
        base64::engine::general_purpose::STANDARD_NO_PAD.encode(self.hash.as_slice())
    }

    /// Unwraps this `ImageHash` into its inner bytes.
    /// This is useful if you want to move ownership of the bytes to a new struct.
    pub fn into_inner(self) -> B {
        self.hash
    }
}

#[cfg(test)]
#[expect(clippy::print_stdout)]
mod test {
    use std::time::Instant;

    use base64::Engine;
    use hamming_bitwise_fast::hamming_bitwise_fast;
    use rand::rngs::Xoshiro256PlusPlus;
    use rand::{Rng, SeedableRng};

    use super::{FilterType, HashAlg, HasherConfig, ImageHash, InvalidBytesError};

    #[cfg(not(feature = "imgalifier"))]
    type RgbaBuf = image::ImageBuffer<image::Rgba<u8>, Vec<u8>>;
    #[cfg(feature = "imgalifier")]
    type RgbaBuf = imgalifier::Image;

    #[expect(clippy::uninit_vec)] // Safe because we immediately fill the buffer.
    fn gen_test_img(width: u32, height: u32) -> RgbaBuf {
        let len = (width * height * 4) as usize;
        let mut buf = Vec::with_capacity(len);
        // SAFETY:
        // We immediately fill the buffer.
        unsafe {
            buf.set_len(len);
        }
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xc0ffee);
        rng.fill_bytes(&mut buf);

        #[cfg(not(feature = "imgalifier"))]
        {
            image::ImageBuffer::from_raw(width, height, buf).unwrap()
        }
        #[cfg(feature = "imgalifier")]
        {
            imgalifier::Image::from_u8(width, height, imgalifier::ColorType::Rgba, buf).unwrap()
        }
    }

    macro_rules! test_hash_equality {
        ($fnname:ident, $size:expr, $type:ident, $preproc_dct:expr) => {
            #[test]
            fn $fnname() {
                // square, powers of two
                test_hash_equality!(1024, 1024, $size, $type, $preproc_dct);
                // rectangular, powers of two
                test_hash_equality!(512, 256, $size, $type, $preproc_dct);
                // odd size, square
                test_hash_equality!(967, 967, $size, $type, $preproc_dct);
                // odd size, rectangular
                test_hash_equality!(967, 1023, $size, $type, $preproc_dct);
            }
        };
        ($width:expr, $height:expr, $size:expr, $type:ident, $preproc_dct:expr) => {{
            let test_img = gen_test_img($width, $height);
            let mut cfg = HasherConfig::new()
                .hash_alg(HashAlg::$type)
                .hash_size($size, $size);
            if $preproc_dct {
                if HashAlg::$type != HashAlg::Blockhash {
                    cfg = cfg.preproc_dct();
                } else {
                    cfg = cfg.preproc_diff_gauss();
                }
            }
            let hasher = cfg.to_hasher();
            let hash1 = hasher.hash_image(&test_img);
            let hash2 = hasher.hash_image(&test_img);
            assert_eq!(hash1, hash2);
        }};
    }

    macro_rules! test_hash_type {
        ($type:ident, $modname:ident) => {
            mod $modname {
                use super::*;

                test_hash_equality!(hash_eq_8, 8, $type, false);
                test_hash_equality!(hash_eq_16, 16, $type, false);
                test_hash_equality!(hash_eq_32, 32, $type, false);

                test_hash_equality!(hash_eq_8_dct, 8, $type, true);
                test_hash_equality!(hash_eq_16_dct, 16, $type, true);
                test_hash_equality!(hash_eq_32_dct, 32, $type, true);
            }
        };
    }

    test_hash_type!(Mean, mean);
    test_hash_type!(Median, median);
    test_hash_type!(Blockhash, blockhash);
    test_hash_type!(Gradient, gradient);
    test_hash_type!(DoubleGradient, dbl_gradient);
    test_hash_type!(VertGradient, vert_gradient);

    #[test]
    fn size() {
        let test_img = gen_test_img(1024, 1024);
        let hasher = HasherConfig::new()
            .hash_alg(HashAlg::Mean)
            .hash_size(32, 32)
            .to_hasher();
        let hash = hasher.hash_image(&test_img);
        assert_eq!(32 * 32 / 8, hash.as_bytes().len());
    }

    #[test]
    fn base64_encoding_decoding() {
        let test_img = gen_test_img(1024, 1024);
        let hasher = HasherConfig::new()
            .hash_alg(HashAlg::Mean)
            .hash_size(32, 32)
            .to_hasher();
        let hash1 = hasher.hash_image(&test_img);

        let base64_string = hash1.to_base64();
        let decoded_result = ImageHash::from_base64(&base64_string);

        assert_eq!(decoded_result.unwrap(), hash1);

        // Test empty string input
        let empty_result = ImageHash::<Box<[u8]>>::from_base64("");
        assert_eq!(empty_result, Err(InvalidBytesError::BytesEmpty));

        // Test invalid base64
        let invalid_result = ImageHash::<Box<[u8]>>::from_base64("??");
        assert!(matches!(invalid_result, Err(InvalidBytesError::Base64(_))));
    }

    #[test]
    fn test_hash_stability() {
        let image_buffer = gen_test_img(256, 256);

        let mut expected_hashes: Vec<(FilterType, HashAlg, u32, String, String)> = Vec::new();
        #[cfg(not(any(feature = "fast_resize_unstable", feature = "imgalifier")))]
        #[rustfmt::skip]
        let data = &[
            (FilterType::Lanczos3, HashAlg::Blockhash, 8, "zcYPaHZw0Pg"),
            (FilterType::Lanczos3, HashAlg::Blockhash, 16, "lbH1ZDXhHHL3ke8AoJrlNl42nU8B3EwXeDpB08Cj2ts"),
            (FilterType::Lanczos3, HashAlg::Blockhash, 32, "I88CzyWTU+m6o7S8M7xAnDu7J3kRjgep2Kcq29ZaJAYq3RVjeS8ihhdtGEr3ZdWogMjtwSDWzRm1PjjLM/q9DTwiqIvHN2wU44duIdVq+RuDEtDz5jyJq+2fDhFxELfVRLdubZME6lsVMQdngqov85XgD0hFNhlPqAP5Y8z6bfk"),
            (FilterType::Lanczos3, HashAlg::Blockhash, 64, "H4yrlDSQvVNuFfTwjhlBdjcUHQNPcuq5aspvYys2Q/TMx+/s0C9Ex8KsGl9I77CJlwPW7Fgx1AeFjbX1Fgkq8sOr/uUFJMkvNgVKyvKMkiSbKPlNFmW1yExLPuJ3G8bdA3fqjmAq3ddY8i7s7FyGGxbf3gOQo38eHmGd+FIMoYCOGhGTXSWVtLlY9vYbSUVxVDteLkWaT5Dbrq6EbA56VQZKoizwG8Yguyf3JQXVnVFHtWIZM9Jjb321Vd97IYBYMOSw6ON8QoTTx8yvuf+n4IBMPuMC6OsTEwR7QfSV61cTUtmPZKvt+GC/RQbpnqliB2fFweKl46EKC9T1U9fiJOgYqQzDTc/Isu9W6hbk2WB59o0vcX2VBY+0PidRGHiGD2Zj6rSdZ4kl7tbIX5jAHBpXYJqCScXTouotPNn/CpanYAYNDdsOz5tyaAAit7s7HF6WN4dJa4mb/mlJKdUpnvK0tLfQWIMDl7bOUj0qRwNZrzBJH425Kws1Awh/d1uxGXC75nwffp4wGE+nnhDTOJpQOEy0/O5zrlkaJo1hY2R7WoFWPsB9MHcwRS3xFkmtWG70rr2ZCuwZAkzEPCbf31PDoPb+FJkZGh463TuWYuSw1HKCynNqand6+J2DQCexEIxHBOb7Cl3n+oj5g7AvmsH0x60mdOHOpWDNo9C1FfE"),
            (FilterType::Lanczos3, HashAlg::Gradient, 8, "ykchMjEySog"),
            (FilterType::Lanczos3, HashAlg::Gradient, 16, "iKCqNJpYZ5JTMoZKjEq6sjWcRmeUToMtmC2gSWgprc0"),
            (FilterType::Lanczos3, HashAlg::Gradient, 32, "kFjqaurZWm5EkZSOjcpKWs3FkLZIU0SpLEkuSSlJEqerbs4kLVWKU1nmrQlpqVykTtTmuNRCpprKxqUqWMks7QajluuznFaWWWElPXQ0O6tQjV1ZE8uMtWaLsoyKvJG0+lMjLkhJowSaXNdyatUkicpeViWpqFrNVK1lKUbJcWw"),
            (FilterType::Lanczos3, HashAlg::Gradient, 64, "Y8ekViRlyumZXNNaxqhMJJhZk2tmU6qtlfWmWAkrybRg/DRFMenJ5XV31m2zVZkJymVZd0qdxrLCxMpggo2sJbJUY/CVtGkmwrNxJbQqiiaxI5VmrRaz4pIVrTJyqeZsrDnJVnSp5FYkm9QWrCRn2aXJZnhasStbjZ2kJVnnrcRVpdhYzbT91FYsaVM9pVJRaR0pNXjZLZylV8aypmQDxaMlWXKmxWJUndBUnDnMaFW7MtWFaep0ZYTawkrdJbNOqfRUzimppvTNcCbXqNigVmVnt1lM1CzTscIcVGuSpMWk4WjFKspsbJRLpvFtTEhqbLKiajdkYk2o1eyimFVislqFVcbwTuesmyVTLTZmTDMWy0LRmHXaZJVZVZNaJr5mJjO1NSaOM2WiMyssZVpFtJUtJp2WbE9MU9piVlJJadqRdqWFxUnWym1T0lKpUau5liVLNmlkK5k2l6ykpNquTynJikI6TZFKWiJVRhrzo12sWLqtlGkZi6yS2a0ndZmppbNdcxZV2oxMLSazxlbbqlUtViaZTiYi0WRNGuVke1Qs7exTF9MclUmZEneRksyoqS0yt9RtQ+q2cSzTkpfR2YxZXCub0lmYxc3JtpLaMqpMasnEJjkqqqucpMpubaOpibcihqJJY0VwOWUsU5thm6pq4rCRNdke2DTCwBqWpDI"),
            (FilterType::Lanczos3, HashAlg::Mean, 8, "n9wPdO9nUJg"),
            (FilterType::Lanczos3, HashAlg::Mean, 16, "E+395TXz/PbnMD8dsFolP2442WzzHH5rMWvDS8B7X8k"),
            (FilterType::Lanczos3, HashAlg::Mean, 32, "L7PKzdWXE+yZ5728M7lT2huLB/QRnhy70Pt439baNA5+3BT9eu4CA/cNKxv/X9HhmIr9AYHfzj+VDSzuM5r5CXwopcvGP+S+8kdqYclocDsDGvFTZp65p/23phkQIaclADdmfJcajAn1saYAlKhP+xHxB2kCM9Kb+WvL69zyR+A"),
            (FilterType::Lanczos3, HashAlg::Mean, 64, "H4yrvUzA3uv/sY7FjLhRYHe3PsfN9gi9Y+s95zsC2/TPw2/cdIvZhcPuHJ1mf7F7Fdsy79oxjiOdibzXHoGo58Wr3uUnBcFuHSZGyugMGuYHRrhNenWnzwQ72uPmA87NAHOyz8CL7ffJdo/92H1Pm1rz3eMQL38SOjMJa3IO+YyuWJHzmiHx3bhb0vZx63dX0nNeZlDDabAL/px1DAEOBQZao6Tsj84UeqftIXOcSVFG5awZ0/tnbT+1H5IbZwBcQMXxsAPghISS502v6b8DxsLIbrd7vGmTDwVxYdCyb8d7w9nI9YrIaCH3bAPLydhqn2zMQ+7pZglXD9nlE+9CoPAYqZzhWc+o9Ov2GmzEX2JpsMWXMe7eRy+wvDfUbLDnXGZvdWwcM20F799Bxx7ANGPbSD6gCd9d7vDH/E/fW5anSAgNBfue2xMA7AMjVwszfA62fMNMb7Do/DnJqZ8vzvOzP4942IPL9d/u3Hzg50FZ42SbP095iwM1Bwtv7BuoCkS75nyw8p0bUEwGnFTaP7tD7ECy3KoGr0neJ8xBYkR72gPWfPQxATIyZezyJom7QnvEprXZX+5to1iENDTD2xGjwf7+EZMYCxgD7TeWYy6ZgZOBSHPuK14xyZ9NQSbhEg7HDG/fTl/n8sp5VrJPuFTdjac/MMD8semMr3C+iPc"),
            (FilterType::Lanczos3, HashAlg::Median, 8, "n9wPdO9nUJg"),
            (FilterType::Lanczos3, HashAlg::Median, 16, "E+395TXz/PbnMD8dsFolP2442WzzHH5rMWvDS8B7X8k"),
            (FilterType::Lanczos3, HashAlg::Median, 32, "L7PKzdWXE+yZ5728M7lT2huLB/QRnhy70Pt439baNA5+3BT9eu4CA/cNKxv/X9HhmIr9AYHfzj+VDSzuM5r5CXwopcvGP+S+8kdqYclocDsDGvFTZp65p/23phkQIaclADdmfJcajAn1saYAlKhP+xHxB2kCM9Kb+WvL69zyR+A"),
            (FilterType::Lanczos3, HashAlg::Median, 64, "H4yrvUzA3uv/sY7FjLhRYHe3PsfN9gi9Y+s95zsC2/TPw2/cdIvZhcPuHJ1mf7F7Fdsy79oxjiOdibzXHoGo58Wr3uUnBcFuHSZGyugMGuYHRrhNenWnzwQ72uPmA87NAHOyz8CL7ffJdo/92H1Pm1rz3eMQL38SOjMJa3IO+YyuWJHzmiHx3bhb0vZx63dX0nNeZlDDabAL/px1DAEOBQZao6Tsj84UeqftIXOcSVFG5awZ0/tnbT+1H5IbZwBcQMXxsAPghISS502v6b8DxsLIbrd7vGmTDwVxYdCyb8d7w9nI9YrIaCH3bAPLydhqn2zMQ+7pZglXD9nlE+9CoPAYqZzhWc+o9Ov2GmzEX2JpsMWXMe7eRy+wvDfUbLDnXGZvdWwcM20F799Bxx7ANGPbSD6gCd9d7vDH/E/fW5anSAgNBfue2xMA7AMjVwszfA62fMNMb7Do/DnJqZ8vzvOzP4942IPL9d/u3Hzg50FZ42SbP095iwM1Bwtv7BuoCkS75nyw8p0bUEwGnFTaP7tD7ECy3KoGr0neJ8xBYkR72gPWfPQxATIyZezyJom7QnvEprXZX+5to1iENDTD2xGjwf7+EZMYCxgD7TeWYy6ZgZOBSHPuK14xyZ9NQSbhEg7HDG/fTl/n8sp5VrJPuFTdjac/MMD8semMr3C+iPc"),
            (FilterType::Lanczos3, HashAlg::DoubleGradient, 8, "mUUKgAI"),
            (FilterType::Lanczos3, HashAlg::DoubleGradient, 16, "ysdFsnUyKg6IEpqUCeREFCmZ"),
            (FilterType::Lanczos3, HashAlg::DoubleGradient, 32, "iKiqNpr4JpJRspZSjU6aKrOaRSVsRpEKry24KeBpaCmtzVoTjJSZpJWhNMlSVUOUjWOrplKtVTK1ozLWxkRFTVOrwqE"),
            (FilterType::Lanczos3, HashAlg::DoubleGradient, 64, "kFjqSurZWm5kkZSOjVpKW83NkLZI00WpLEkOySlJEqOpaoqkLVXSURlGqQlpqaWsSqJeuETdppDQZoaqSM2kbA6rFOkjjdbKuVA1lVhkLSlkvDm7WclMSRfLprROoZKMmpiRNnpRIy5ISecEulTWUmrXIInKXlYlqalazVStZSlGyXFsUGdOU8wmGivtJhGn6pUpYi9FZMqESzZmZUEhZHNfZ+lqLqMUaVUXYVGlMikKM1VpZFY5sjdVq4XipWxeJNmm1oncOIzPVtZMRBJrlJt2cVe0cpYrc+6aNmZSrsgUzYo0qhU5QjjTGHpms40kanSrGLIyRSmzEWutmSSuTaxlls2ZpLus"),
            (FilterType::Lanczos3, HashAlg::VertGradient, 8, "EpqUieQUCYk"),
            (FilterType::Lanczos3, HashAlg::VertGradient, 16, "WhOIlJmklakgxVtUhWmtIjusVz3VIjCD1kZFTVOpoqk"),
            (FilterType::Lanczos3, HashAlg::VertGradient, 32, "UCdOU8wmGiPtpjGn6pVpYi9FdMqESzRmMUUhZGNeZ+1oJqMUaVU3qdGhMilOM1VrJVS7kjKNahTilKZeLdk0lMnGmE5EMuJUWxRh1bJytmsx6J4ma9KqxHTcim2KVXkiONcYWjazjSZqNKuQsnJFKbMRaa2ZJK9NrCWWzZmku6w"),
            (FilterType::Lanczos3, HashAlg::VertGradient, 64, "ihBVWiZRybKRcjZNZpkmG2ijKG6btO0qSLlNWo5m1SJheVN4ShsV1XfVvZhhtpa8mRSyVMWsVCyZmDGzySintqlsUWmpeuzFt00SUTtWtThSm200mqYYV5TmTWaxpkraszRJtmaOKiuVTTapSuoyrZcbLbOaJEWulTi1Urc8l3Vku9zN3s44W6mVS1Kb1ogWxxRWMhtTIlrGNjarLB3HrpIqwe4WVo0mVsuepgkrJS+uJZNrMiJrHGys1U22si0lV6o0M5JNimYjrWoSR8lJzSoaY1PEkllICFsqzWlktKlc2uVKZTacraSUisZs1ClpZSXRappmlSGkiM3SVBrZZsbUsdq2bGZZ1+a6dpRTtnnbFC5emfTZOSWTbBPZTMpNZTJyRUY8kanURZlqWxu1USpPOzVdloq1KY1OqS2mIrk7pmjpdmlslRIta93WSjmWmrJKVaLqstoZXQka3Exm2jMSG5GUyFeVE7ppZZakmDaaG7NipXJOT0lum1NTjVSTza46k1mr2qqmM00tWZNqEiifrWUltVaOZi2Gl2Nmt5RceSW152jIZFUqaCbNJlUnzc4oNnE1STauzsqaJRjhREqWpSYrMdmMHJupEsNI85LjzGypZixF09LWZAp9raFWlr1bUnm0sTDxiXKSDcOy6tTKeZUOnWVKTsu2xazsUK4"),
            (FilterType::Triangle, HashAlg::Blockhash, 8, "zcYPaHZw0Pg"),
            (FilterType::Triangle, HashAlg::Blockhash, 16, "lbH1ZDXhHHL3ke8AoJrlNl42nU8B3EwXeDpB08Cj2ts"),
            (FilterType::Triangle, HashAlg::Blockhash, 32, "I88CzyWTU+m6o7S8M7xAnDu7J3kRjgep2Kcq29ZaJAYq3RVjeS8ihhdtGEr3ZdWogMjtwSDWzRm1PjjLM/q9DTwiqIvHN2wU44duIdVq+RuDEtDz5jyJq+2fDhFxELfVRLdubZME6lsVMQdngqov85XgD0hFNhlPqAP5Y8z6bfk"),
            (FilterType::Triangle, HashAlg::Blockhash, 64, "H4yrlDSQvVNuFfTwjhlBdjcUHQNPcuq5aspvYys2Q/TMx+/s0C9Ex8KsGl9I77CJlwPW7Fgx1AeFjbX1Fgkq8sOr/uUFJMkvNgVKyvKMkiSbKPlNFmW1yExLPuJ3G8bdA3fqjmAq3ddY8i7s7FyGGxbf3gOQo38eHmGd+FIMoYCOGhGTXSWVtLlY9vYbSUVxVDteLkWaT5Dbrq6EbA56VQZKoizwG8Yguyf3JQXVnVFHtWIZM9Jjb321Vd97IYBYMOSw6ON8QoTTx8yvuf+n4IBMPuMC6OsTEwR7QfSV61cTUtmPZKvt+GC/RQbpnqliB2fFweKl46EKC9T1U9fiJOgYqQzDTc/Isu9W6hbk2WB59o0vcX2VBY+0PidRGHiGD2Zj6rSdZ4kl7tbIX5jAHBpXYJqCScXTouotPNn/CpanYAYNDdsOz5tyaAAit7s7HF6WN4dJa4mb/mlJKdUpnvK0tLfQWIMDl7bOUj0qRwNZrzBJH425Kws1Awh/d1uxGXC75nwffp4wGE+nnhDTOJpQOEy0/O5zrlkaJo1hY2R7WoFWPsB9MHcwRS3xFkmtWG70rr2ZCuwZAkzEPCbf31PDoPb+FJkZGh463TuWYuSw1HKCynNqand6+J2DQCexEIxHBOb7Cl3n+oj5g7AvmsH0x60mdOHOpWDNo9C1FfE"),
            (FilterType::Triangle, HashAlg::Gradient, 8, "wkcAMjEiDo4"),
            (FilterType::Triangle, HashAlg::Gradient, 16, "iKiKNLr4JpITEoRKikqaohUsRkaUBoctnC2oaWgopMw"),
            (FilterType::Triangle, HashAlg::Gradient, 32, "kEnqaurZWm5kkZSOzcgqW83FkLtIQ0SpLFkuyylLEqcpakolLFWKsRlGraloqdmkTtTumNRH5prIxqSqWM0kqQujtMuzmHaWWWAlPXQ0PStQiVxZEcuMlGaLsoyKrLGUelEjLkhZqyTKWNdSaNQkiahe1SWpqFLNVK3lOUbJcWw"),
            (FilterType::Triangle, HashAlg::Gradient, 64, "Y8akRiR1z6iZXMFaxqhINZhUk2tmW6qslfWmWAmrSbTw9DVHseHJxXF11mezZZkIykVYd0oVxjLC5Mphhq2sJPJUY/CUpGkmwrNxpbQqiiazIaVmrRKj6pIVrXJyqeZs7LlJU3Sp5lIkudVSriQnWa1JZFBaky9bhZykGVnnrdRXpdhYzbW9VFYsaVMcpRBVaR0pMzTpbJnlU1Y2pkRDxaMlGTKmxGZMnVBVtDnEbFWzWpWEactyZYbahorJJbFOqfRU3iitpsTNcCbTqNqgVnFmp1hN3iTTpOY8VGvapMGM4GhFKspsLJRLonFpTGxqbLOiajNkYk2o9eyqkHVjvBqFVcfwVuesmzVTzTZnTDMWzVLRmHXeZZdYVZNSJrhmJjOxNSeOM0WCMyt8ZVpNFZEtIpdWTc3MUVpiVlJJSdIRdqWFxUnGyilT09KpUaO5hydLNulkI5o2k6zspNuqxjnIikI6TbFK2mpXRBrzoU2sWLqtkmMZiazSma0iZ5mppbOZcxZVWIxNjSaz1lbbqlUkViKZTiJi0SRHEuVka1QN7exzF3IclQ2ZMneRksyqqS0yt9RNQuq2WWxzFpTQSYxZdCsT0FmbzM3JthKbcitMasnEIjkyqqucpcqubaOpKbcihqJZY0VwOeQsU5thn6pq4rCTtdEe2jTCkBqXhDI"),
            (FilterType::Triangle, HashAlg::Mean, 8, "39wPfO//EZg"),
            (FilterType::Triangle, HashAlg::Mean, 16, "V+395fXz/PbvoD8d8B8lP348/X7zHH57UWvBS8F738k"),
            (FilterType::Triangle, HashAlg::Mean, 32, "L7uKzdeXE+jZp7e8M78T3hubB+ARnh670Pt4/9LaNA9+2BT9e+4AA/cNOyv3X/HhmIv9gYHfzz+RHz3uM5r9C3wopM/Gf+S/8kdqccNjeDsDEvHTbr65t/23hplQMac1ATdGfBcejAnXsc4AlKjv+RHxB2kCc9Kd+Wvf8/zyR+A"),
            (FilterType::Triangle, HashAlg::Mean, 64, "H4yrvUzA3/n/uQ7BjPh5cHc7PseN/4i9Y+o/5zsC+/XHw1+c9wfZhcPuHJ8mf7F7l9sz79oxjiOdib7HH4G478Wr3+UnBcluDSfGyOoMmm4HRrrNfnWnzwRr2uPmA87tAHOyz+CL7/fIco/92H/u20Lz3eMQP38SOjOZa3IO+YS+GpHzmiHx3bhb0vZx63N/wnNeZlDDafEL/7h9DAEOBQ5e46Tsj84Re6ftMHOcS1VG5a0Z09tnbT+1n5IbZwBcQMHxsCPwBISS402v+f8DxsDIfrd7uGmTDwBxcdjy78c/gdnI7YrI6QH3bQPpjfhon27MQ+ft5gkHD9nlE/9GoPAYiJzhXc+o9O/2kmTEX2J4uM2XMe7eRS+wvDdUbvjnHOZ/dWwcN30F7t9hxj8APGf7SD7gC90f7/DH/Af/S5YnQAgPA/uenxoA7AOjVw8zPA6+fMPLb6Do/DnJqZ8vzvO3P4942IPL9f/u3Hzg50HZp2DbP0/5iwM1Bwtv7DuoAEA75jz48r0bUEwGnFDSP7tD7ECy2OoGr0veB8zBYwR72gPGfOQxAHJyZexyJwm6UnvE5rfZz+tto0iGNDTD+xGjwf7+EYMaAwAD7DfWYzqYgYOBSHPiKx5wz59NQSbhEw7HDO/fTl/n8sp5VrBPvPT/jac/MMD8MeGMr3y+iPc"),
            (FilterType::Triangle, HashAlg::Median, 8, "39wPfO//EZg"),
            (FilterType::Triangle, HashAlg::Median, 16, "V+395fXz/PbvoD8d8B8lP348/X7zHH57UWvBS8F738k"),
            (FilterType::Triangle, HashAlg::Median, 32, "L7uKzdeXE+jZp7e8M78T3hubB+ARnh670Pt4/9LaNA9+2BT9e+4AA/cNOyv3X/HhmIv9gYHfzz+RHz3uM5r9C3wopM/Gf+S/8kdqccNjeDsDEvHTbr65t/23hplQMac1ATdGfBcejAnXsc4AlKjv+RHxB2kCc9Kd+Wvf8/zyR+A"),
            (FilterType::Triangle, HashAlg::Median, 64, "H4yrvUzA3/n/uQ7BjPh5cHc7PseN/4i9Y+o/5zsC+/XHw1+c9wfZhcPuHJ8mf7F7l9sz79oxjiOdib7HH4G478Wr3+UnBcluDSfGyOoMmm4HRrrNfnWnzwRr2uPmA87tAHOyz+CL7/fIco/92H/u20Lz3eMQP38SOjOZa3IO+YS+GpHzmiHx3bhb0vZx63N/wnNeZlDDafEL/7h9DAEOBQ5e46Tsj84Re6ftMHOcS1VG5a0Z09tnbT+1n5IbZwBcQMHxsCPwBISS402v+f8DxsDIfrd7uGmTDwBxcdjy78c/gdnI7YrI6QH3bQPpjfhon27MQ+ft5gkHD9nlE/9GoPAYiJzhXc+o9O/2kmTEX2J4uM2XMe7eRS+wvDdUbvjnHOZ/dWwcN30F7t9hxj8APGf7SD7gC90f7/DH/Af/S5YnQAgPA/uenxoA7AOjVw8zPA6+fMPLb6Do/DnJqZ8vzvO3P4942IPL9f/u3Hzg50HZp2DbP0/5iwM1Bwtv7DuoAEA75jz48r0bUEwGnFDSP7tD7ECy2OoGr0veB8zBYwR72gPGfOQxAHJyZexyJwm6UnvE5rfZz+tto0iGNDTD+xGjwf7+EYMaAwAD7DfWYzqYgYOBSHPiKx5wz59NQSbhEw7HDO/fTl/n8sp5VrBPvPT/jac/MMD8MeGMr3y+iPc"),
            (FilterType::Triangle, HashAlg::DoubleGradient, 8, "GUULgAM"),
            (FilterType::Triangle, HashAlg::DoubleGradient, 16, "wsNEEjUyIw6qUoqUiKBEHAmZ"),
            (FilterType::Triangle, HashAlg::DoubleGradient, 32, "iKiKIJrYNpIRMpZSjk6aK7OmBSdsRpUOry2YKeJpaCmkzFqTiJSJpJWlMMFCVUPUhWOpplCtVTK1IzAGxmBFTEOpQqU"),
            (FilterType::Triangle, HashAlg::DoubleGradient, 64, "kEnqaurZWG5kkZSOzdoqS83FgDpIQ0WpLFkOiy1JEqMpagqlLFfWcBlGrSloqK2oSqJcuETdppjI5oaqWM2lbAq7FOkjrdbKuRA3lVhgLStkPDibUcncWRfLtpROofKMmpixNHpRIyxIS+ckqlTVemjWZImoXNUlqahKzVStZTlGyXFsUCfOU8wmGyPlphmn6sUp5q9FZMqEQzZmYUEhZHNXZ+VoLqdUaVUTYVmlMilKMVVrZFYxsibRipWypGwUZtmm1q3cPIxNVsZcRBJj1Jpzc1a2cpYrc6aeFmLWrkAUzIkkKhU5QjrTGHpmM41kYnSrOLIyRamzESktmSSmTazllsWZpLqs"),
            (FilterType::Triangle, HashAlg::VertGradient, 8, "UpKEgWQcCZk"),
            (FilterType::Triangle, HashAlg::VertGradient, 16, "WhOIlImklaEgxVMVhWCNIlGuVTXVIqSC1kZFTUOpQqE"),
            (FilterType::Triangle, HashAlg::VertGradient, 32, "UCdOU8QmGiPlpjnn6tUpYi9FZMqEQjZmYUUjZGNeZ+VoJqN0SVUz4dGhMiFOMVVrZVSpkjaVapTilC6WLdgk3MnGnMxEUuNcWxRh1bJylkMz4p4mY9KqxHScjkWKVSkiONcYWjazjWZidKs4snJFKbMRaS2ZJKdNrOWW1Zmkuqw"),
            (FilterType::Triangle, HashAlg::VertGradient, 64, "ghJVXi5ZzbORcjZNppkHG2ijKE7atc0qQOlNXk5m1SpheVF4CgMVRefQvZhhJJa8mRyyVGUsVCyZmBOzySwnNqlsU2mpeuzll00SUTkW1TiSm000mqZYVdLkTeYxpkpaMzRJtmaOOiuVTTapSm4yrZUbbbO6LGWslTi1E6cs1XWkudzdntq4U6mVS1Kb1ogWxxB2MhtTY1rWNnarKB2HrpYq4e4eRq0kRsuehg0vJS6OJZNqMiIrHGysVU1yli1ld6o0M5JNim5zrWoSV9nJ7WoaY1PElhlJDFtizW1EtKlM2mlKZTScLaQUi8Js1ClpZSXRahpmlSG0iMnSVBzZZObksdq0ZG5b1ea6dpRSdnnZFi5WmeTZOWWTbBOZTMhFZDJqR0c9kanERZlaUxu10apPuz0dlq6VKY1OKS2GIpk7pmipdEEolRItS93WSriWkjJKVabqnNoZXQkb3Exm2jMSm4OUyGcTE7t5ZZakmHaaE7NipfBOT0lsG0tTjVWTzao6k1mruiqkOw0tSZNqEiwfLeUlJWaOZi0Ol2FkEZRcOSW1x+jYRFUqKCbNJkUnxc6oNmE0STYuzoqaJRjhRAqWpScrMdmcvpqpAsNI85KnxGiqbqxl0tKWbAp97KE2lp1Skn2UsTBxiXKULdOy6lTKcZUOnWRKTku2xazIeKw"),
            (FilterType::Nearest, HashAlg::Blockhash, 8, "zcYPaHZw0Pg"),
            (FilterType::Nearest, HashAlg::Blockhash, 16, "lbH1ZDXhHHL3ke8AoJrlNl42nU8B3EwXeDpB08Cj2ts"),
            (FilterType::Nearest, HashAlg::Blockhash, 32, "I88CzyWTU+m6o7S8M7xAnDu7J3kRjgep2Kcq29ZaJAYq3RVjeS8ihhdtGEr3ZdWogMjtwSDWzRm1PjjLM/q9DTwiqIvHN2wU44duIdVq+RuDEtDz5jyJq+2fDhFxELfVRLdubZME6lsVMQdngqov85XgD0hFNhlPqAP5Y8z6bfk"),
            (FilterType::Nearest, HashAlg::Blockhash, 64, "H4yrlDSQvVNuFfTwjhlBdjcUHQNPcuq5aspvYys2Q/TMx+/s0C9Ex8KsGl9I77CJlwPW7Fgx1AeFjbX1Fgkq8sOr/uUFJMkvNgVKyvKMkiSbKPlNFmW1yExLPuJ3G8bdA3fqjmAq3ddY8i7s7FyGGxbf3gOQo38eHmGd+FIMoYCOGhGTXSWVtLlY9vYbSUVxVDteLkWaT5Dbrq6EbA56VQZKoizwG8Yguyf3JQXVnVFHtWIZM9Jjb321Vd97IYBYMOSw6ON8QoTTx8yvuf+n4IBMPuMC6OsTEwR7QfSV61cTUtmPZKvt+GC/RQbpnqliB2fFweKl46EKC9T1U9fiJOgYqQzDTc/Isu9W6hbk2WB59o0vcX2VBY+0PidRGHiGD2Zj6rSdZ4kl7tbIX5jAHBpXYJqCScXTouotPNn/CpanYAYNDdsOz5tyaAAit7s7HF6WN4dJa4mb/mlJKdUpnvK0tLfQWIMDl7bOUj0qRwNZrzBJH425Kws1Awh/d1uxGXC75nwffp4wGE+nnhDTOJpQOEy0/O5zrlkaJo1hY2R7WoFWPsB9MHcwRS3xFkmtWG70rr2ZCuwZAkzEPCbf31PDoPb+FJkZGh463TuWYuSw1HKCynNqand6+J2DQCexEIxHBOb7Cl3n+oj5g7AvmsH0x60mdOHOpWDNo9C1FfE"),
            (FilterType::Nearest, HashAlg::Gradient, 8, "xiVGUhUpVdk"),
            (FilterType::Nearest, HashAlg::Gradient, 16, "tGiWidqorTWmitLRDk0rl6dya1KlNtVqVVWijqq02vo"),
            (FilterType::Nearest, HashAlg::Gradient, 32, "VGryuLXKCqWFb1UW5hJbmZltWuor1YYu6pQmKSqtM7MqVduYUtWata+12isqq2YrZlXa1FqmVtWcjvBKSi7dtNxW1WqSnTKrTVMaNbtJKmOo7hhT1qrq0nYim6zZraVcS5OVq1ubqqTTiFRZUUyVlK2qlWpYpbrIe3aVStcppLQ"),
            (FilterType::Nearest, HashAlg::Gradient, 64, "cnK1KmUl1S5WqslSZisRVnMW52JrdcnsWLWQS4oqTaWRkiVVSbKpLC0Vp3ApKy3WTZmyBlJVwqRXdEqp10qsZrKWw1Y1bVvLlBItq6WM8yVUmyQvmcooq5UUrXJGreesrKpUW1UI93U1MZW2qqS0yblWlfXWuitRpVYtjZW0MZVhWdkVrTajDlGnKmcttavcYiyqWnG1UrxFWW6bKiyvlXMXqUJyS2tZvZN6rumkWIMzsVRUUZNmTZfc0oVKNbpq7bRWSiuZNlfNUyvNqsI2VVZni2o2STlVqjKLonVpYZTs0kplyeZqLZdKZVpqZq0+LDtWKa100myqrlqzkU4to71GTbfocM0IW1UoTbWjbNUWykRUWVU1pVZJVUlFsWolpjWpKKoMN20iRaIy815VnbQtsRVpTUsldJWqNApbtpJF1axP003nvCkl0mZ9daVpZ23LjGFKNWoqTSbLVJuG1CWVqmJrJlU0s6pNxnKaaS0rYqqkh1Zb88oW2afyM5kvlLqYVbSLcswapYaVTLSxoUqlVWurWErOUaRRq6txS1k1bcljM5vbirwvKlWqONWSqSV3tyxV47a0WFFaRrguTWhaxW4bNVrdSVTTVnqjIqpSbFupw6jT0hq3bZZrWdNMceUxxaUbJVVWW5wsU9AnWSriojSzM3VS0rSZl1W2yrE"),
            (FilterType::Nearest, HashAlg::Mean, 8, "t4VWBIk+/3o"),
            (FilterType::Nearest, HashAlg::Mean, 16, "ToXa9j68DVUhUsnrqUJ+u8XMn0w1DopUjxGEy9lFCPM"),
            (FilterType::Nearest, HashAlg::Mean, 32, "L6inPSfBP+Vpvsb0n/4Muxnso8o1CfZnWV8u6SXqcqS0BRAeiCpqs7pMOmHzktMl6u1QkOeDDdKP0F1cgpAyIXQlbumXf9o3sp3Lfsk2BktkEpHccEfp1pTJbKIGumRXfcFjrH1JurgExWnQBwZCn8RjwO0zQZKJOwm/SnSCMqk"),
            (FilterType::Nearest, HashAlg::Mean, 64, "S6IZmWDCkSDU6RbSmokwFNU5Fgex24jsLgIHyBmsSa3mQD9KxvWrLNL023G0mTnWl/E3Tx9LjqAXAelnL7G877Qiby35kFPY3WJhzCDexiXDQvYXMBYgqoHxTPxC3YepYTU3rTim5mVYdMe54+WkyViX/MyPFn9Xe2rx56YK4Ze6yBeqCCSmfoB9HkaptKvZBfhJKVXU0KAzv+gppdAsHzUqk9j8zmoYHkU9QhTnWJ6O0/XNctpEXU021LeL5TBK8ZHyVPPwdsbY6zNrofok1WnO7adM3HvBKYIxUEfF4xW/4tmGpZdqb1c2tg1hn7hwnBVBk9xIw0hrOLMlsvcvorAgyqN1wI05tN+/kCzAbIVMY0XEcbcFjSqxNV6MMAplxqUSeU5XJm0cYdcoy51wHGYQw/67NM9nf9XiuJH/9gMHVSATyVzEsZWoLUPo5YTrZsyacJ+J98pCZGWrOJuPhECTj6ya0cfx1lY/zD1gYz07HxlxYT9T4spzo1HZRDvuJsfK3niR4hheYQ1V4jChoTvAtKnR0ciIgMtOPeah2xNAwoJyu+fYgMYQ2WARMZ0Cae2RJlLIjvZI7is/IQcuGUJX8r7r0BIRsMVZ8Iw85oMSY5znCHP30lz6HjcYVN9JeDL9PLm+f8XAfsM43JVnURkajD2WoMVWrxxPClS+m7M"),
            (FilterType::Nearest, HashAlg::Median, 8, "t4VUBIk+f3o"),
            (FilterType::Nearest, HashAlg::Median, 16, "ToXa9j68DVUhVsvrqUJ+u8XMn0w1DopUjxGEy9lFCPM"),
            (FilterType::Nearest, HashAlg::Median, 32, "L6inPSfBP+Vpvsb0n/4Muxnso8q1CfZnWV8+6SXrcqS0BRAeyCpqt7pMOmHzktMl6u1QkefDDdKP1F1cgpAyIXQlbumXf9o3sp3Lfsk2Bkt0EpHccEfp1pTJbKoGumRXfcFjrH1JurgExWnUBwZCn8RjwO2zQZKJOwm/SnSCMqk"),
            (FilterType::Nearest, HashAlg::Median, 64, "S6MZnWDCkSDV6xbS2okwFNU5Fgex24jsLgIHyBmsSa3mQD9KxvXrLNL023G1mTnWl/E3Tx9LjqAXEelnL7G877Qiby35kFPY3WJpzCDexiXLQvYXMBYoqoHxXPxC3YepYTU3rTim5mVYdMe54+WkyViX/MyPFn9Xe2rx5+YK4Ze6yBeqCCWmfoR9HkaptKvZBfhJKVXU0KEzv+kppdAsHzUqk9z8zmoYnkU9QhTnWJ6O0/XNctpEXU021LeL5TBK8ZHy1PPwdsbY6zNvqfok1WnO7adM3HvBKYIxUEfF5xW/4tuGpZdqb1c2tg1hn7hwnBVBk9xIw0hrOLMls/cvorAgyqN1wI05tN+/sGzAbIXMY0XEcbcFrSqxNV6MMgpl5qUSe05XJm0cYdcoy91wHGYQw/67Nc9nf9XiuJH/9gMHVSBTyVzMsZWoLcPo5YXrZsyacJ+J98pCZGWrOJuPhECTj6ya0cf11lY/zP9gYz07HxlxYT9T4spzo1HZRDvuJsfK3niR4hheYQ1V4jChoTvAtKvR0ciIgMtOPeeh2xNA4oJyu+/YgMYQ2WAxMZ0Cae2RJlLIjvZI7is/IQc+GUNX8r7r0BIRsM1Z8Iw85oMSY7znCHP30lz6HjcYVN9JeDL9PLm+f8XAf8M43JVnURkajD2WoMVWrzxPClS+m7M"),
            (FilterType::Nearest, HashAlg::DoubleGradient, 8, "tb9/VXo"),
            (FilterType::Nearest, HashAlg::DoubleGradient, 16, "uGZJtWu5QlXvqFatNap2lKm2"),
            (FilterType::Nearest, HashAlg::DoubleGradient, 32, "VPem9RZPl5NJ7NRu2l6LR25ULVaqKddZajKVUZukuaza+rKqDFFtplO3a6lqtklTqkysJnVSVItUKVt3t8xUilrJVcw"),
            (FilterType::Nearest, HashAlg::DoubleGradient, 64, "nqrUZlrFTMttVSXNqzEqUaSOxqpmdFsrjJHKqSznGLMUbWp2RllTkrp0rWnKq3U5j5KULV1Bo7xqRvammYhVk/KQmpoqx6RYchJOjVxmq6qVMauaVg1WWNa1lpQ1pmSpLNqN6iXVCFNISZRdc1gRMhrVlSytqpVqWKW6yHt2lUrXKaS0qfSYamNRTVVFtxlF6YyW1fNMtSrhSiWqYZpqVNGZdmal4y5WtdWsiSSFGlppmlVtyFRbkirJusVW1irVU1GlS3XtcYlRVe1EllRkNYo3UU412mt1WKmqFVOSLbWxNFs9LJMt2jUndetVscRVVLk6axOrcitXQaprXVe2x5RK0VMpmcOy"),
            (FilterType::Nearest, HashAlg::VertGradient, 8, "6lSVq6naSlo"),
            (FilterType::Nearest, HashAlg::VertGradient, 16, "SlRKoioRXZNWKdkylBR7G12ZQ+OhkWtq+5ZR6dplVcw"),
            (FilterType::Nearest, HashAlg::VertGradient, 32, "XbRUdaTS9CnMiirTrlSlbl2jpiKp2+bqppy5lcqaT5Wq1uoSW9Ur03qr2k26rVRT58yqlUqsVUpuy3OVblo1qs3YvVVVqayq2aW6TKWqK0c1p5ktmlGl1UlKbBkwHbNVWdqarCpTWG51SjqLksplQ1dBqmtdV7bHlErRUymZw7I"),
            (FilterType::Nearest, HashAlg::VertGradient, 64, "sjx1EiszRVlHbk1LtIoklVnWJEqmtamtaiZlTqRi8sgdjUVde56iU6VSLSqL1lWboXWabbU4uimdqVeX3K0usqdqUVIXVUk1tCSTkxxSiWVYKrY2NTpFuu5UjXZbVc3qLVU5y2TOqK3VKharKrZavNVZpUmpa9MgtKkyM66dxYq0kVWVltUquildpnqp1oyo41uxc2ySTk9VqDaZtVSqShNlaUqSWiXZs0KVRjVtlZSqpTKqcjKpmSxCktRYUlV1Nko07ZpRz2Q6lXmWl2TVzEu7RG+mUmldTNuczW5uxLlV6e3KvE3JSuZ6qprbtDZLco1UEpOiOVPFuqvS1GzVUQpL+qql7pbYFJMqLdfaWknqVqdUU6xKu2e0jNM0RZmrFhauyia9VKmVSbaSXMmK0cCoda0sWUu1JN2YnFejilmmKmmp1tWttHqxke1UW9mWstq6KgTXnprJTWKrtSRXm6jWltVWlDeVSIgsJVUUC1bSkpWm6bNWTatOrUnyZVVZppZilRmqKs8gO6UYNltJqqqdfL0oSW0+S6WUrJlmlJyV2SI1z0i6xdZbKXNGVNsSZc6Yvpc1TVKq0WpWZYo1xk0VmSFTpMqalsxM2lZNKlOmxrTrZCxyVlSXZ5egTsWojJmWjcpizXVTrbRdt61CqlbKVNVo405faua0zqNqVpc"),
            (FilterType::CatmullRom, HashAlg::Blockhash, 8, "zcYPaHZw0Pg"),
            (FilterType::CatmullRom, HashAlg::Blockhash, 16, "lbH1ZDXhHHL3ke8AoJrlNl42nU8B3EwXeDpB08Cj2ts"),
            (FilterType::CatmullRom, HashAlg::Blockhash, 32, "I88CzyWTU+m6o7S8M7xAnDu7J3kRjgep2Kcq29ZaJAYq3RVjeS8ihhdtGEr3ZdWogMjtwSDWzRm1PjjLM/q9DTwiqIvHN2wU44duIdVq+RuDEtDz5jyJq+2fDhFxELfVRLdubZME6lsVMQdngqov85XgD0hFNhlPqAP5Y8z6bfk"),
            (FilterType::CatmullRom, HashAlg::Blockhash, 64, "H4yrlDSQvVNuFfTwjhlBdjcUHQNPcuq5aspvYys2Q/TMx+/s0C9Ex8KsGl9I77CJlwPW7Fgx1AeFjbX1Fgkq8sOr/uUFJMkvNgVKyvKMkiSbKPlNFmW1yExLPuJ3G8bdA3fqjmAq3ddY8i7s7FyGGxbf3gOQo38eHmGd+FIMoYCOGhGTXSWVtLlY9vYbSUVxVDteLkWaT5Dbrq6EbA56VQZKoizwG8Yguyf3JQXVnVFHtWIZM9Jjb321Vd97IYBYMOSw6ON8QoTTx8yvuf+n4IBMPuMC6OsTEwR7QfSV61cTUtmPZKvt+GC/RQbpnqliB2fFweKl46EKC9T1U9fiJOgYqQzDTc/Isu9W6hbk2WB59o0vcX2VBY+0PidRGHiGD2Zj6rSdZ4kl7tbIX5jAHBpXYJqCScXTouotPNn/CpanYAYNDdsOz5tyaAAit7s7HF6WN4dJa4mb/mlJKdUpnvK0tLfQWIMDl7bOUj0qRwNZrzBJH425Kws1Awh/d1uxGXC75nwffp4wGE+nnhDTOJpQOEy0/O5zrlkaJo1hY2R7WoFWPsB9MHcwRS3xFkmtWG70rr2ZCuwZAkzEPCbf31PDoPb+FJkZGh463TuWYuSw1HKCynNqand6+J2DQCexEIxHBOb7Cl3n+oj5g7AvmsH0x60mdOHOpWDNo9C1FfE"),
            (FilterType::CatmullRom, HashAlg::Gradient, 8, "ykcBMjMiDq4"),
            (FilterType::CatmullRom, HashAlg::Gradient, 16, "iKiqNJr4JpJTEoZKikq6sjWcRmeURoMtnC2gSWgprc0"),
            (FilterType::CatmullRom, HashAlg::Gradient, 32, "kEjqaurZWm5kkZSOjcgqSs3FtLJIQ0WpLEkuyylJEqepakolLFWKE5nmrYlpqVikTtTmmNRG5prKxqSqWM0k6QqjluuznHaWWWElPWQ0PStQjVxZEcuMlWaLsoyKrJG0+lMjLkhJqySqWNdSatUkiape1yWpqFrNVK1lOUbJcWw"),
            (FilterType::CatmullRom, HashAlg::Gradient, 64, "Y8akViRlzuiZXNNSxqhINJhck2tmW6qtlfWmWAmrybTg/DVFtePJ5XF11mWzRZkIykVYV0qdxjLC5Mpgho2sJPJUY/CVpGkmwrNxp7QqiiaxI5VmrRKj6pIVrXJyqeZsrDlpUnSp5FIkmdRWriRn2a1JZFBasytbhZykPRnnrcRXpdhYzbT9VFYsaVM9pVJRKR0pM3TZLJjlV1a2pkQDxaMlGXKmxWJMndFUvDnEbFW7MtWFacpyZYbaxsrJJbFOqfRUzimtptTNcCbTqNqgVnFnp1lN1CTTpOIcVWuapMGs4WhFKspsLJRLonVpTGxqbLKiajNkYk2o1eyqmHVjvlqFVcfwXsesmzVTjTZjTDMWy1LRmHXeZJVZVZtSJrhmJjO1NSeOM02iMyt8ZVpNlZEtJpXWTc1MU9piVlJJadJRdqWFxUnGy2lT0tKpUau5liVLNmlkK5s2k6yspNuqzznJikI6TZFKWipVRhrzoU2uWLqtlmkZq7TS2a0idZmppbNdcxZV2oxNjSazxlbbqlUpViKZTiZi0WRFGuVke1QM7exzF9IclUmZEleRksyqqS0yt9RtQ+u2WWzzkpfRyYxZVCuT0lmaxc3JtpLacitMasnEJjk6qqucpcoubaOpqbcihqJJY0VwOeQsU5thm6pq4rCRtdke2jTCwRiWhDI"),
            (FilterType::CatmullRom, HashAlg::Mean, 8, "39wPdO9/EJg"),
            (FilterType::CatmullRom, HashAlg::Mean, 16, "E+395XXz/PbvID8dsF4lP3483U7zHH5rMWvDS8F738k"),
            (FilterType::CatmullRom, HashAlg::Mean, 32, "L7OKz9WXE+jZp7W8M71T2huLJ+QRnh670Pt439baNA9+2BT9ee4CA/cNOwv/X9HhmIr9gYHfzj+VDyzuM5r5CXwopMvGP+S+8kdqYcNoeDsDEvHTbp65p/23pplQMac1ATdGfJcajAnVsY4AlKhP+RHxB2kCM9Kf+WvL89zyR+A"),
            (FilterType::CatmullRom, HashAlg::Mean, 64, "H4yrvUzA3vv/sQ7BjLhRYHe/PsfN/oi9Y+o95zsC+/THw0+c9IvZhcPuHJ1mf7F7Fdsz79oxjiOdibzXHoGo78Wr3uUnBcFuHSZGyOhMGm4HRrhNOnWnzwQr2uPmA87tAHOyz+Cr7ffJdo/92H/u20Lz3eMQP38SOjOJa3IO+YSuGpHzmiHx3bhb0vZx63NX0nNeZlHDabEL/qx9jAEOBQZao6Tsj84Ze6ftMHOcS1VG5awZ09tnbT+1n5IbZwBcQMHxsCPwhISS402v6b8DxsDIbrd7vGmTDwBxcdjy78d/wtnI7YrIaCH3bAPJzfhon27MQ+7p5gkXD9nlE+9CoPAYqZzhWc+o9Ov2mmzEX2JpsM2XMe7eRS+wvDdUbrjnXGZ/dWwcN30F7t9Bxx7APGPbSD6gC90f7/DH/E/fS5anSAgNBfue2hMA7AMjVw8zPA6+fMNKb6Do/DnJqZ8vzvOzP4942IPL9d/u3Hzg50FZo2TbP0/5iwM1Bwtv7BuoCkC75nzw8p0bUEwGnFDSP7tD7ECy3KoGr0neJ8xFYkR72gPGfOQxADIyZexyJom6QnvEprfZ3+5to1iENDTD2xGjwf7+EYMaCxgD7TeWYy6ZgZOBSHPiKl5wy59NQSbhEg7HBG/fTl/n8sp5VrBvuNTdhac/MMD8MemMr3C+iPc"),
            (FilterType::CatmullRom, HashAlg::Median, 8, "39wPdO9/EJg"),
            (FilterType::CatmullRom, HashAlg::Median, 16, "E+395XXz/PbvID8dsF4lP3483U7zHH5rMWvDS8F738k"),
            (FilterType::CatmullRom, HashAlg::Median, 32, "L7OKz9WXE+jZp7W8M71T2huLJ+QRnh670Pt439baNA9+2BT9ee4CA/cNOwv/X9HhmIr9gYHfzj+VDyzuM5r5CXwopMvGP+S+8kdqYcNoeDsDEvHTbp65p/23pplQMac1ATdGfJcajAnVsY4AlKhP+RHxB2kCM9Kf+WvL89zyR+A"),
            (FilterType::CatmullRom, HashAlg::Median, 64, "H4yrvUzA3vv/sQ7BjLhRYHe/PsfN/oi9Y+o95zsC+/THw0+c9IvZhcPuHJ1mf7F7Fdsz79oxjiOdibzXHoGo78Wr3uUnBcFuHSZGyOhMGm4HRrhNOnWnzwQr2uPmA87tAHOyz+Cr7ffJdo/92H/u20Lz3eMQP38SOjOJa3IO+YSuGpHzmiHx3bhb0vZx63NX0nNeZlHDabEL/qx9jAEOBQZao6Tsj84Ze6ftMHOcS1VG5awZ09tnbT+1n5IbZwBcQMHxsCPwhISS402v6b8DxsDIbrd7vGmTDwBxcdjy78d/wtnI7YrIaCH3bAPJzfhon27MQ+7p5gkXD9nlE+9CoPAYqZzhWc+o9Ov2mmzEX2JpsM2XMe7eRS+wvDdUbrjnXGZ/dWwcN30F7t9Bxx7APGPbSD6gC90f7/DH/E/fS5anSAgNBfue2hMA7AMjVw8zPA6+fMNKb6Do/DnJqZ8vzvOzP4942IPL9d/u3Hzg50FZo2TbP0/5iwM1Bwtv7BuoCkC75nzw8p0bUEwGnFDSP7tD7ECy3KoGr0neJ8xFYkR72gPGfOQxADIyZexyJom6QnvEprfZ3+5to1iENDTD2xGjwf7+EYMaCxgD7TeWYy6ZgZOBSHPiKl5wy59NQSbhEg7HBG/fTl/n8sp5VrBvuNTdhac/MMD8MemMr3C+iPc"),
            (FilterType::CatmullRom, HashAlg::DoubleGradient, 8, "GUUKgAM"),
            (FilterType::CatmullRom, HashAlg::DoubleGradient, 16, "ysdFMnUyIwysUoqUiaRElCmZ"),
            (FilterType::CatmullRom, HashAlg::DoubleGradient, 32, "iKiKNJr4NpJRspZSjE6aKrOaBSVkRpUKjy24KeBpbCmlzVoTiJSJpJWlMMFSVUPUjWOrplGtVTK1ozCG1kBFTEOrwqE"),
            (FilterType::CatmullRom, HashAlg::DoubleGradient, 64, "kEjqaurZWm5ksZSOzdpqWs3FkDJIU0WpLEkOyy1JEiOpagqlLFXGVBlGqQlpqa2oSqJeuETdppDIZoaqWM2lbA6rFOkjrdbKuRAllVhkLSlkPDmbUclcWRfLsrROodKMmpixNHpRIyxIS+ckqlTXWmjWZImqXlclqalazVStZTlCyXFsUCdOU8wmGivlphGn6pUpYq9FZMqESzZmYUEhZHNXZ+loLqNUaVUTYVmlMilKMVVpZFY5sjfVqoWypGwWJpmm16ncPIzPVtZcRBJjlBtzcVa0cpYrc6KeNmLSrshUzIskqhUpQjjXWFpms41kanSrOLIyRamzESktmSSmTaxlls2ZpLqs"),
            (FilterType::CatmullRom, HashAlg::VertGradient, 8, "UpqUieQUCZk"),
            (FilterType::CatmullRom, HashAlg::VertGradient, 16, "WhOIlJmklaEwxVMVhemtIjmsVz2VIqSD1kZFSEOrwqE"),
            (FilterType::CatmullRom, HashAlg::VertGradient, 32, "UCdOU8wmGiPlpjGn6tUpYi9FdMqESjRmcUUhZGNeZ+VoJqM0aVU36dGhMilOMVVrJVS5kjaFapTilK5WLdk0lMnGnM5EEuNUWxRh1bJytkMxqp4ma9KqxHScjmyKVWkiONVYWjazjWZqNKs4snJFKbMRaS2ZJKdNrGWWzZmkuqw"),
            (FilterType::CatmullRom, HashAlg::VertGradient, 64, "ihJVWi5ZzbORcjZNZpkGG2ijKE6atO0qRKlNXk5m1SphfVN4ChMVRffUvZhhpJasmRSyVOUsVCyZmDOzySinNqlsUWmpeuzFl00SUTlWlThSm200mqZYVdb2zeaxpkpaMzRJtmaOKiuVTDapSuoyrZ8bbbO6LGWulTi1Eqcs13Ukudzdnto4W6mVS1Kb1ogWxxRWMhtbI1rWNjarKB2HrpIq4e4WVq0kVsuehg0rJS+OJZNqMiIrHGyuVU2yti1tV6o0M5JNim5jrWoSV9lJ7SoaY1PEkllJDFsizWlktKlc2mVKRTScLaQUisJu1ClpZSXVahpmlSG0iM3SVBrZZqbUsdq2ZGZZ1ea6dpRTNnnbFi5WmeTZOWWTbBPZTMhFZDJ6RUY8kanERZlKUxu1UapPuz0dlqq1KY1OqS2mIpk7pijpdGkolRItS93WSjmWkjJKVabqvtpZXQka3Exm2jMSG4OUyFcRE7tpZZakmDaaE7NipVJOT0lsm0tTjVWTzao6k1mr2iqkM00tSZNqEiifLWUlpVaOZi2Ol2NmF5RcOSW1x+jIRFUqKCbNJkUnzc6oNnE0STYuzsqaJRjhRAqWpSYrMdmMHpqpAsNI85LjxGipbqxF29LWZAp9raF0lp1S0n2UsTDxiXKUDdOy6tTKcZUOnWRKTsu2xazMUK4"),
            (FilterType::Gaussian, HashAlg::Blockhash, 8, "zcYPaHZw0Pg"),
            (FilterType::Gaussian, HashAlg::Blockhash, 16, "lbH1ZDXhHHL3ke8AoJrlNl42nU8B3EwXeDpB08Cj2ts"),
            (FilterType::Gaussian, HashAlg::Blockhash, 32, "I88CzyWTU+m6o7S8M7xAnDu7J3kRjgep2Kcq29ZaJAYq3RVjeS8ihhdtGEr3ZdWogMjtwSDWzRm1PjjLM/q9DTwiqIvHN2wU44duIdVq+RuDEtDz5jyJq+2fDhFxELfVRLdubZME6lsVMQdngqov85XgD0hFNhlPqAP5Y8z6bfk"),
            (FilterType::Gaussian, HashAlg::Blockhash, 64, "H4yrlDSQvVNuFfTwjhlBdjcUHQNPcuq5aspvYys2Q/TMx+/s0C9Ex8KsGl9I77CJlwPW7Fgx1AeFjbX1Fgkq8sOr/uUFJMkvNgVKyvKMkiSbKPlNFmW1yExLPuJ3G8bdA3fqjmAq3ddY8i7s7FyGGxbf3gOQo38eHmGd+FIMoYCOGhGTXSWVtLlY9vYbSUVxVDteLkWaT5Dbrq6EbA56VQZKoizwG8Yguyf3JQXVnVFHtWIZM9Jjb321Vd97IYBYMOSw6ON8QoTTx8yvuf+n4IBMPuMC6OsTEwR7QfSV61cTUtmPZKvt+GC/RQbpnqliB2fFweKl46EKC9T1U9fiJOgYqQzDTc/Isu9W6hbk2WB59o0vcX2VBY+0PidRGHiGD2Zj6rSdZ4kl7tbIX5jAHBpXYJqCScXTouotPNn/CpanYAYNDdsOz5tyaAAit7s7HF6WN4dJa4mb/mlJKdUpnvK0tLfQWIMDl7bOUj0qRwNZrzBJH425Kws1Awh/d1uxGXC75nwffp4wGE+nnhDTOJpQOEy0/O5zrlkaJo1hY2R7WoFWPsB9MHcwRS3xFkmtWG70rr2ZCuwZAkzEPCbf31PDoPb+FJkZGh463TuWYuSw1HKCynNqand6+J2DQCexEIxHBOb7Cl3n+oj5g7AvmsH0x60mdOHOpWDNo9C1FfE"),
            (FilterType::Gaussian, HashAlg::Gradient, 8, "wsMBEjEiCo4"),
            (FilterType::Gaussian, HashAlg::Gradient, 16, "iKiKcJrwNhITEoRKikqaohUORkYUDoMtmC2oSWwppcw"),
            (FilterType::Gaussian, HashAlg::Gradient, 32, "kFnKaurZWG5kkZSOzMkISszFgLNMQ0SpLEkOyylJEqcpS4IlLFeCMRlGrSlpqdi0TtTmuNRG5prIxqSqWM8E6Qej1MszmHaWWWAlPXA0PTtQiRxZE8uMlUaLsoyKuLGU+tEjLkhLoyTKWNdSatRkmOhcxi2oqFLNZK1FOWbJcXw"),
            (FilterType::Gaussian, HashAlg::Gradient, 64, "Y8akRmZhzaiZXMNyRqhIPJhMg2tmW+islfWGWQmjybRw9BRHMeHJ5XF1lmWzZZkIykRYd8odxjLCxMpgxo2sJPJUY/CUpGkmwrFxJ7QiiiazIYVmrxKj5pIdrXJyqeZs7DnpcnapZlIkmcVSbiRnWaVJZnBakw9bhZzkGRmnPcRXpchYzbX9VFYsaVMcpRBRaR0rMzzpLJ3lV08ypkQDxYMlGTKmxGJEnVFUlDnEYFWzGtWEScpwZYbaxovJJbFOqXJUzjitpsbNcCbTqNigVnFmp1lM3iTToOY8NWvaJMGE4GhFKspsbIRronFpTGxq7LOiaDNkYkyoteyikHVjvBqFRcbwRmesmyVTzTZnTDMWzVLZmHfeZJZJVZNSJrpmJjOxNSeOM2WCMyk8ZxpNBZEtIhdWzc3MEXpiFlJJSdIRdqeFwUnHywlT09KpUaO5hyNLNmlkI5s2l6zkpMuoxznJjkI+T7FLWmpXRh7zoU2sWLrtlmcZiazama0nZ5mppbOZcwZV2IxNrSazxlbbLlUkViKZTmIi0SRHMuVkc1Qd7exzF3IclQmZMHcRksypqSkyt9RMwemyWWxzkpbRyYzZbCsT0lmYzM3IthKbMivM7snEJjkzqKucpcoubaPpKbcihqNZY0VwOeYsU5lhn7po4rATtfke2jTC0RiXxDI"),
            (FilterType::Gaussian, HashAlg::Mean, 8, "394PfO//EJg"),
            (FilterType::Gaussian, HashAlg::Mean, 16, "P+X95/Xz/PbvcL8f+B8lP358/X7zHH57MWvBS8D738k"),
            (FilterType::Gaussian, HashAlg::Mean, 32, "L7OKzd+XE/jZtz/8O78T/hufB/ARnh770Pt8/9LaNA9+2BT9e+4AA/cNOwv/X/HhmIv9AYHfzz+THz3uM5r9C3yopI/mf+S/8kd6cMNj+DsDMvHTbp65l/23hhlQMec9ATfGfBcejgmXsc4AEaDP+QHwD2kDc9Kf/WvP8/zyR+A"),
            (FilterType::Gaussian, HashAlg::Mean, 64, "H4yvvczA3/n/uQ7HjPhZcHe7PseN/4i9Y+s/x3sC+/XHw1/cdwfZh8PuHI9Gf7B7h8sz79oxjiOdi77HH4G478Wr3+UnBcluDSfOyOkMGu4HRrrNfmWHzwQz2OPmA87tAHOK7+CL7//Ico//2H/+20rz3eMQP38SOjOZY3IO+YS+G5HzmiHx3bgb0vZx63N/wnPeZkDDa/AL/rh9DAEOBQ5e46Tsj84BfqfvIfOcD0Vm9a0Z0/tnbD+9n5IbZwBcQMXxsCPwBISC402v+f8DxsDIfvd7+GmXDwB5cdjw74c/gNnI7YrIaQH3bQPpjfhon2/MQ+ft5gkHD9ntE/9GoPAYiJzhXc+o9P/0GmTE32J4uM2XMe7+Rz+wPD9UbvjnHOZ/dWw8I20F/l9hxj+APCf7SH7gG90f7/DH/Af/254HQAgPA/uOmx8A7AGD1w8zPA6+bMPHb6D4/DnJqZ8vzvb3P4943IPL9f/+nHzA4wHZ52CbP077iwEkBwtv7DuoAEA75jz48L0bUGwGnFDSP79B7ACw2OIGr0veB8zBYwR72gPGfOQxAHJyRex2Jgm6QnvExrf5j+9tA0jGNjTD+xGjwf7+EcMaAwAD7DeWYzqYgYOBSHPmKR5wz59NQWbhEw7PHO/fT1/n9s95V7BHvPX/j6c/MMD8MeGMr368gPc"),
            (FilterType::Gaussian, HashAlg::Median, 8, "394PfO//EJg"),
            (FilterType::Gaussian, HashAlg::Median, 16, "P+X95/Xz/PbvcL8f+B8lP358/X7zHH57MWvBS8D738k"),
            (FilterType::Gaussian, HashAlg::Median, 32, "L7OKzd+XE/jZtz/8O78T/hufB/ARnh770Pt8/9LaNA9+2BT9e+4AA/cNOwv/X/HhmIv9AYHfzz+THz3uM5r9C3yopI/mf+S/8kd6cMNj+DsDMvHTbp65l/23hhlQMec9ATfGfBcejgmXsc4AEaDP+QHwD2kDc9Kf/WvP8/zyR+A"),
            (FilterType::Gaussian, HashAlg::Median, 64, "H4yvvczA3/n/uQ7HjPhZcHe7PseN/4i9Y+s/x3sC+/XHw1/cdwfZh8PuHI9Gf7B7h8sz79oxjiOdi77HH4G478Wr3+UnBcluDSfOyOkMGu4HRrrNfmWHzwQz2OPmA87tAHOK7+CL7//Ico//2H/+20rz3eMQP38SOjOZY3IO+YS+G5HzmiHx3bgb0vZx63N/wnPeZkDDa/AL/rh9DAEOBQ5e46Tsj84BfqfvIfOcD0Vm9a0Z0/tnbD+9n5IbZwBcQMXxsCPwBISC402v+f8DxsDIfvd7+GmXDwB5cdjw74c/gNnI7YrIaQH3bQPpjfhon2/MQ+ft5gkHD9ntE/9GoPAYiJzhXc+o9P/0GmTE32J4uM2XMe7+Rz+wPD9UbvjnHOZ/dWw8I20F/l9hxj+APCf7SH7gG90f7/DH/Af/254HQAgPA/uOmx8A7AGD1w8zPA6+bMPHb6D4/DnJqZ8vzvb3P4943IPL9f/+nHzA4wHZ52CbP077iwEkBwtv7DuoAEA75jz48L0bUGwGnFDSP79B7ACw2OIGr0veB8zBYwR72gPGfOQxAHJyRex2Jgm6QnvExrf5j+9tA0jGNjTD+xGjwf7+EcMaAwAD7DeWYzqYgYOBSHPmKR5wz59NQWbhEw7PHO/fT1/n9s95V7BHvPX/j6c/MMD8MeGMr368gPc"),
            (FilterType::Gaussian, HashAlg::DoubleGradient, 8, "GUUCgAI"),
            (FilterType::Gaussian, HashAlg::DoubleGradient, 16, "wsNFEjEyIw6MUoKUkKAEHAmZ"),
            (FilterType::Gaussian, HashAlg::DoubleGradient, 32, "iKiKMJrwNhIzMpZSjk6aK7OGBidERpEOjy2YKeBpbCilzFgTiJSJpJWBMMFSBUHEhWOpplGtVTK1IzRCxkBFSUOroqE"),
            (FilterType::Gaussian, HashAlg::DoubleGradient, 64, "kFnKaurZWG5kkZSOzNgIWszNgLJIw0SpLEkOyy1JEqMpSgqnLVfGcRlGqSlppKyoSqBcuETN5pjIRoaKWM2krA6rtOkjjdaCORA3lVhgLSl0PDmZEcncWRPLtpROqLKMipixJHhRIyxIS+ckqlTXemrWYAnoXNYlqahAzVSt5TlmzXF8QCZOU8wmGyPt5jGn68UpZq9FZMqEQzZmYUMhZHNGZ+VrLmd0aVUTYUmlMiFOMRFrZFQ5sibRq5WihW4cZpgm3o3cPMzPVsbMRBJj1Btzc1a2cpYrc+aeJmPWrsRU3IsiqJU5QjjXGHpmsolkYjCrOLIyRSmTECstmSSnTaxlks2ZpDvs"),
            (FilterType::Gaussian, HashAlg::VertGradient, 8, "ApKQwWQcCYk"),
            (FilterType::Gaussian, HashAlg::VertGradient, 16, "GJOIlImklaEwxVMVhWGFYjGsVTw1I7SCxkJFSEOpouE"),
            (FilterType::Gaussian, HashAlg::VertGradient, 32, "QCZOU8wmGyPt5jnn6sUp4i9FZMqEQzRmcUEjZGNOZ+VoJqd0SVUzYdGlMiFOMRVjZVSpkzaVapTilC6eLdg0nMnGnMxEEuNcWxRh1LJylkMz4p4mY9KqxHScjkSAVTliOJcYWjaziWZiMKk4snJhKbMSay2JJKdNrCWWzZmku+w"),
            (FilterType::Gaussian, HashAlg::VertGradient, 64, "gpJVXiZZzLORcjZN5pkGO2jjKE7aFE8qQPltXk5m1SpheVlYCgMXxefQvZhhJpasmRyz1OUsVDyZmDOzySwmNulMU3mpOszlt00SUTkW/TiSm000miZYX5KmTeYxpkpaMzxJtmeOOiuRTDa5TiwyrZ8bbbO6LGWsFDi1EzY8nXWkudzdHtw4U6mVS1Kb1ogWxzB2MhtTI1rGNnaqKB2HLpYi4e4eRo0kRsuehg0vJQ7OJZNqMiIjHHwsFU2yli1td6o0M5ZNim9zrGIzR9nJ6SoaY1PEkhlJDFsizW1ktKlM2mnKZTScLaQUi0JsxClhZSXRahpmlSHkjMnS1B7ZZObksdK0Zm5Z1+S4dpRzNnlZFg5WmfTYOWWSbBMZXNhNZDJ4R0c8kenERZkbUxu10S5POz0dlq6VKY1OOT2GJpk7pmi5dEFolRMtS93WSjiWmjlKVabqvNIZXQlb3Exm2jMSGcOUyGOTE7txZZbkWDaaEzNi5/BOT0lsM0NTjVSTzao7g1mr3jqkMw0tSZNuEiwfLeVhJWaeZj0Ol2NkM5RcOSW1x+zYRFUqKCbNJkknzc4oNmE2yTYuxoqeJRjhRAqWpSYrOfGcHpqpAsNM85LjxGiqZqxh0tLWZAp97KE0kp1Tkn2VsTDxiHOcDcMyatTKcZUPnWRORstyxazMcK4"),
        ];
        #[cfg(all(feature = "fast_resize_unstable", not(feature = "imgalifier")))]
        #[rustfmt::skip]
        let data = &[
            (FilterType::Lanczos3, HashAlg::Blockhash, 8, "zcYPaHZw0Pg"),
            (FilterType::Lanczos3, HashAlg::Blockhash, 16, "lbH1ZDXhHHL3ke8AoJrlNl42nU8B3EwXeDpB08Cj2ts"),
            (FilterType::Lanczos3, HashAlg::Blockhash, 32, "I88CzyWTU+m6o7S8M7xAnDu7J3kRjgep2Kcq29ZaJAYq3RVjeS8ihhdtGEr3ZdWogMjtwSDWzRm1PjjLM/q9DTwiqIvHN2wU44duIdVq+RuDEtDz5jyJq+2fDhFxELfVRLdubZME6lsVMQdngqov85XgD0hFNhlPqAP5Y8z6bfk"),
            (FilterType::Lanczos3, HashAlg::Blockhash, 64, "H4yrlDSQvVNuFfTwjhlBdjcUHQNPcuq5aspvYys2Q/TMx+/s0C9Ex8KsGl9I77CJlwPW7Fgx1AeFjbX1Fgkq8sOr/uUFJMkvNgVKyvKMkiSbKPlNFmW1yExLPuJ3G8bdA3fqjmAq3ddY8i7s7FyGGxbf3gOQo38eHmGd+FIMoYCOGhGTXSWVtLlY9vYbSUVxVDteLkWaT5Dbrq6EbA56VQZKoizwG8Yguyf3JQXVnVFHtWIZM9Jjb321Vd97IYBYMOSw6ON8QoTTx8yvuf+n4IBMPuMC6OsTEwR7QfSV61cTUtmPZKvt+GC/RQbpnqliB2fFweKl46EKC9T1U9fiJOgYqQzDTc/Isu9W6hbk2WB59o0vcX2VBY+0PidRGHiGD2Zj6rSdZ4kl7tbIX5jAHBpXYJqCScXTouotPNn/CpanYAYNDdsOz5tyaAAit7s7HF6WN4dJa4mb/mlJKdUpnvK0tLfQWIMDl7bOUj0qRwNZrzBJH425Kws1Awh/d1uxGXC75nwffp4wGE+nnhDTOJpQOEy0/O5zrlkaJo1hY2R7WoFWPsB9MHcwRS3xFkmtWG70rr2ZCuwZAkzEPCbf31PDoPb+FJkZGh463TuWYuSw1HKCynNqand6+J2DQCexEIxHBOb7Cl3n+oj5g7AvmsH0x60mdOHOpWDNo9C1FfE"),
            (FilterType::Lanczos3, HashAlg::Gradient, 8, "ykcBMjEyTog"),
            (FilterType::Lanczos3, HashAlg::Gradient, 16, "iKCqNJpYZ5JTEoZKjEq6sjWcRmeUToMtmC2gSWgprc0"),
            (FilterType::Lanczos3, HashAlg::Gradient, 32, "kFnqaurZ2m5EkZSOjcpKWs3FkLZIU0WpLEkuSSlJEqerbs4kLVWKU1nmrQlpqVykTtTmuNRC5prKxqUqWMks7QajluuzmFaWWWElPXQ0O6tQjVxZE8uMtWaLsoyKvJG0elMjLkhJpwSaXNdyatUkicpeViWpqFrNVK1lKUbJcWw"),
            (FilterType::Lanczos3, HashAlg::Gradient, 64, "Y8ekViRlyum5XNNaxqhINJhZk2tmW6qtlfWmWAkrybRg/DRFMenJ5XV3122zVZkJymVZd0qdxrLCxMpgho2sJbJUY/CVtGkmwrNxJbQqiiaxI5Vmrxaz4pIVrTJyqeZsrDnJVnSp5FYkm9QWrCRn2aXJZnBasStbjZ2kJVnnrcRVpdhYzbT91FYsaVM9pVJRaR0pNXhZLZylV9aypmQDxaMtWVKmxeJUndBUnDnMbFW7MtWFaep0ZYTawkrdJbNOqfRUzimpptTNcCbXqNigVmVnt1lM1CzTscIcVGuSpMWk4WjFKspsbJRLpvFtTEhqbLKiajdkYk2o1eyimFVislqFVcbwTuesmzVTLTZmTDMWy0LRmHXaZJRZVZNaJr5mJjO1NSaOM2WiMyssZVpFtJUtJp2WbE9MU9piVlJJadqRdqWFxUnWym1T0lKpUau5liVLNmlkK5k2l6ykpNqsTynJikI6TZFKWiJVRhrzo12kWLqtlGkZi6yS2a0ndZmppbNdcxZV2oxMLSazxlbbqlUtViaZTiYi0WRNGuVke1Qs7exzF9MclUmZMnaRksyoqS0yt9RtQ+q2cSTTkpfR2YxZXCub0lmYxc3JtpLaMqpMasnEJjkqqqucpMpubaOpibcihqJJY0VwOWUsU5thm6pq4rCRNdke2DTCwBqXpDI"),
            (FilterType::Lanczos3, HashAlg::Mean, 8, "39wPdO9nUJg"),
            (FilterType::Lanczos3, HashAlg::Mean, 16, "E+395TXz/PbnMD8dsFolP2442U7zHH5rMWvDS8B7X8k"),
            (FilterType::Lanczos3, HashAlg::Mean, 32, "L7PKzdWXE+yZ5728M7lT2huLB/QRnBy70Pt839baNA9+3BT9eu4CA/cNKxv/X9HhmIr9AYHfzj+VDSzuM5r5CXwopcvGP+S+8kdqYclocDsDGvFTZp65p/23phkQIaclADdmfJcajAn1sa4AlKhP+xHxB2kCM9Kb+WvL69zyR+A"),
            (FilterType::Lanczos3, HashAlg::Mean, 64, "H4yrvUzA3uv/sY7FjLhRYHe3PsfN9gi9Y+s95zsC2/TPw2/cdIvZhcPuHJ1mf7F7Fcsy79oxjiOdibzXHoGo58Wr3uUnBcFuHSZGyugMGuYHRrhNenWnzwQ72uPmA87NAHOyz+CL7ffJdo/92H1Pm1rz3eMQL38SOjMJa3IO+YyuWJHzmiHx3bhb0vZx63dX0nNeZlDDabAL/rx1DAEOBQZao6Tsj84UeqftIXOcSVFG5awZ0/tnbT+1H5IbZwBcQMXxsAPghISS502v6b8DxsLIbrd7vGmTDwVxYdCyb8d7w9nI9YrIaCH3bAPLydhqn2zMQ+7pZglXD9nlE+9CoPAYqZzhWc+o9Ov2GmzEX2JpsMWXMe/eRy+wvDfUbLDnXGZvdWwcM20F799Bxx7ANGPbSD6gCd9d7vDH/E/fW5anSAgNBfue2xMA7AMjVwszfA62fMNMb7Do/DnJqZ8vzvO3P4942IPL9d/u3Hzg50FZ42SbP095iwM1Bwtv7BuoCkS75nyw8p0bUEwGnFTaP7vD7ECy3KoGr0neJ8xBYkR72gPWfPQxATIyZezyJom7QnvEprXZX+5to1iGNDTD2xGjwf7+ERMYCxgD7TeWYy6ZgZOBSHPuK14xyZ9NQSbhEg7HDG/fTl/n8sp5VrJPuFTdjac/MMD8semMr3C+iPc"),
            (FilterType::Lanczos3, HashAlg::Median, 8, "39wPdO9nUJg"),
            (FilterType::Lanczos3, HashAlg::Median, 16, "E+395TXz/PbnMD8dsFolP2442U7zHH5rMWvDS8B7X8k"),
            (FilterType::Lanczos3, HashAlg::Median, 32, "L7PKzdWXE+yZ5728M7lT2huLB/QRnBy70Pt839baNA9+3BT9eu4CA/cNKxv/X9HhmIr9AYHfzj+VDSzuM5r5CXwopcvGP+S+8kdqYclocDsDGvFTZp65p/23phkQIaclADdmfJcajAn1sa4AlKhP+xHxB2kCM9Kb+WvL69zyR+A"),
            (FilterType::Lanczos3, HashAlg::Median, 64, "H4yrvUzA3uv/sY7FjLhRYHe3PsfN9gi9Y+s95zsC2/TPw2/cdIvZhcPuHJ1mf7F7Fcsy79oxjiOdibzXHoGo58Wr3uUnBcFuHSZGyugMGuYHRrhNenWnzwQ72uPmA87NAHOyz+CL7ffJdo/92H1Pm1rz3eMQL38SOjMJa3IO+YyuWJHzmiHx3bhb0vZx63dX0nNeZlDDabAL/rx1DAEOBQZao6Tsj84UeqftIXOcSVFG5awZ0/tnbT+1H5IbZwBcQMXxsAPghISS502v6b8DxsLIbrd7vGmTDwVxYdCyb8d7w9nI9YrIaCH3bAPLydhqn2zMQ+7pZglXD9nlE+9CoPAYqZzhWc+o9Ov2GmzEX2JpsMWXMe/eRy+wvDfUbLDnXGZvdWwcM20F799Bxx7ANGPbSD6gCd9d7vDH/E/fW5anSAgNBfue2xMA7AMjVwszfA62fMNMb7Do/DnJqZ8vzvO3P4942IPL9d/u3Hzg50FZ42SbP095iwM1Bwtv7BuoCkS75nyw8p0bUEwGnFTaP7vD7ECy3KoGr0neJ8xBYkR72gPWfPQxATIyZezyJom7QnvEprXZX+5to1iGNDTD2xGjwf7+ERMYCxgD7TeWYy6ZgZOBSHPuK14xyZ9NQSbhEg7HDG/fTl/n8sp5VrJPuFTdjac/MMD8semMr3C+iPc"),
            (FilterType::Lanczos3, HashAlg::DoubleGradient, 8, "mUUKgAI"),
            (FilterType::Lanczos3, HashAlg::DoubleGradient, 16, "ysdFsnUyKg6IEpqUCeREFCmZ"),
            (FilterType::Lanczos3, HashAlg::DoubleGradient, 32, "iKiqNJr4JpJRspZSjU6aKrOaRSVsRpEKry24KeBJaCmtzVoTjJSZpJWhNMlSVUOUjWOrplGtVTK1ozLWxkRFTVOrwqE"),
            (FilterType::Lanczos3, HashAlg::DoubleGradient, 64, "kFjqaurZWm5ksZSOjdpKW83NkLZI00WpLEkOySlJEiepaoqkLVXSURlGqQlpraWsSqJeuETdppDQZqaqSM2kbB6rFOkjjdbKuVA1lVhkLSlkvDm7WclMSRfLprROoZKMmpiRNnpRIy5ISecEulTWUmrXIInKXlYlqalKzVStZSlGyXFsUGdOU8wmGivtZhGn6pUpYi9FZMqESzZmZUEhZHNfZ+lqLqMUaVUXYVGlMikKM1VpZFY5sjVVq4XipWxeJNmm1oncOMzPVtZMRBJrlJt2cde0cpYrc+6aNmZSrsgUzYqkqhU5QjjXWHpms40kanSrGLIyRSmzEWutmSSuTaxlls2ZpLus"),
            (FilterType::Lanczos3, HashAlg::VertGradient, 8, "EpqUieQUCYk"),
            (FilterType::Lanczos3, HashAlg::VertGradient, 16, "WhOIlJmklakgxVuUhWmtIjusVz3VIjCD1kZFTVOpgqk"),
            (FilterType::Lanczos3, HashAlg::VertGradient, 32, "UCdOU8xmGiPtpjGn6pVp4i9FdMqESzRmMUUhZGNeZ+1oJqNUaVU3qdGhMilOM1VrJVS7kjKNahTilKZeLdk2lcnGmE5EMuJUWxRh1bJytmsx6J4ma9KqxDTcim2KVXkiONcYWjazjSZqNKuQsnJFKbMRaa2ZJK9NrCWWzZmku6w"),
            (FilterType::Lanczos3, HashAlg::VertGradient, 64, "ihBVWiZRybKRcjZNZpkmG2ijKG6btO0qSLlNWs5m1SJheVN4ShsV1XfVvZhhtpa0mRSyVMWsVCyZmDGzySintqlsUWmpeuzFt00SUTlWtThSm200mqYYV5TmTWaxpkraszRJtmaOKiuVTTapSuoyrZcbbbOaJEWulTi1Urc8l3Vku9jN3s44W6mVS1Kb1ogWxxRWMhtTIlrGNjarKB3HrpIqwe4WVo0mVsuepgkrJS+uJZNrMiIrHGysVU22si2lV6o0M5JNimYjrWoSR8lJzSoaY1PEkllICFsqzWlktKlc2uVKZTacraSUisZs1ClpZSXRappmlSGkiM3SVBrZZsbUsdq2bGZZ1+a6dpRTtnnbFC5emfRZOSWTbBPZzMpNZTJ6RUY8kanURZlqWxu1USpPOzVdloq1KY1OqS2mIpk7pmjpdmlslRIta93WahmWmpJKVaLqstoZXQka3Exm2jMSG5GUyFeVE7ppZZakmDaaG7NipXJOT0lum1NTjVSTza46k1mr2qqmM00tSZNqEiifrWUltXaOZi2Gl2Nmt5RceSW152jIZFUqaCbNJlUnzc4oNnE1STauzsqaJRjhREqWpSYrMdmMHJupEsNI85LjzGipZixF0dLWZAp9raFWlr1bUnm0sTDxiHKSDcOy6tTKeZUOnWVKTsu2xazsUK4"),
            (FilterType::Triangle, HashAlg::Blockhash, 8, "zcYPaHZw0Pg"),
            (FilterType::Triangle, HashAlg::Blockhash, 16, "lbH1ZDXhHHL3ke8AoJrlNl42nU8B3EwXeDpB08Cj2ts"),
            (FilterType::Triangle, HashAlg::Blockhash, 32, "I88CzyWTU+m6o7S8M7xAnDu7J3kRjgep2Kcq29ZaJAYq3RVjeS8ihhdtGEr3ZdWogMjtwSDWzRm1PjjLM/q9DTwiqIvHN2wU44duIdVq+RuDEtDz5jyJq+2fDhFxELfVRLdubZME6lsVMQdngqov85XgD0hFNhlPqAP5Y8z6bfk"),
            (FilterType::Triangle, HashAlg::Blockhash, 64, "H4yrlDSQvVNuFfTwjhlBdjcUHQNPcuq5aspvYys2Q/TMx+/s0C9Ex8KsGl9I77CJlwPW7Fgx1AeFjbX1Fgkq8sOr/uUFJMkvNgVKyvKMkiSbKPlNFmW1yExLPuJ3G8bdA3fqjmAq3ddY8i7s7FyGGxbf3gOQo38eHmGd+FIMoYCOGhGTXSWVtLlY9vYbSUVxVDteLkWaT5Dbrq6EbA56VQZKoizwG8Yguyf3JQXVnVFHtWIZM9Jjb321Vd97IYBYMOSw6ON8QoTTx8yvuf+n4IBMPuMC6OsTEwR7QfSV61cTUtmPZKvt+GC/RQbpnqliB2fFweKl46EKC9T1U9fiJOgYqQzDTc/Isu9W6hbk2WB59o0vcX2VBY+0PidRGHiGD2Zj6rSdZ4kl7tbIX5jAHBpXYJqCScXTouotPNn/CpanYAYNDdsOz5tyaAAit7s7HF6WN4dJa4mb/mlJKdUpnvK0tLfQWIMDl7bOUj0qRwNZrzBJH425Kws1Awh/d1uxGXC75nwffp4wGE+nnhDTOJpQOEy0/O5zrlkaJo1hY2R7WoFWPsB9MHcwRS3xFkmtWG70rr2ZCuwZAkzEPCbf31PDoPb+FJkZGh463TuWYuSw1HKCynNqand6+J2DQCexEIxHBOb7Cl3n+oj5g7AvmsH0x60mdOHOpWDNo9C1FfE"),
            (FilterType::Triangle, HashAlg::Gradient, 8, "wkcAMjEiDo4"),
            (FilterType::Triangle, HashAlg::Gradient, 16, "iKiKNLr4JpITkoRKikqaohUsRkaUBoctmC2oaWgopMw"),
            (FilterType::Triangle, HashAlg::Gradient, 32, "kEnqaurZWm5kkZSOzcgqW83FkLtIQ8WpLFkuyylLEqcpakolLFWKsRlGraloqdmkTtTumNRH5prIxqSqWM0kqQujtMuzmHaWWWAlPXQ0PStQiVxZEcuMlGaLsoyKrLGU+lEjLkhZqySqWNdSaNQkiKhe1SWpqFLNVK3lOUbJcWw"),
            (FilterType::Triangle, HashAlg::Gradient, 64, "Y8akRiR1zaiZXMFaxqhINZhUk2tmW6islfWmWAmrSbTw9DVHseHJxXF11mezZZkIykVYd0oVxjLC5Mphhq2sJPJUY/CUpGkmwrNxpbQqiiazIaVmrxKj6pIVrXJyqeZs7LlJU3SpZnIkmdVSriQnWa1JZFBakw9bhZykGVnnrdRXpdhYzbW9VFYsaVMcpRBVaR0pMzTpbJnlU1Y2pkRDxaMlGTKmxGZMnVBVtDnGbFWzEtWEactyZYbahorJJbFOqfRU3iitpsTNcCbTqNqgVnFmp1hN3iTTpOY8VGvapMGM4GhFKspsLJRLonFpTGxqbLOiajNkYk2o9eyqkHVjvBqFVcfwVuesmzVTzTZnTDMWz1LRmHXeZZdYVZNSJrhmJjOxNSeOM0WCMyt8ZVpNFZEtIpdWTc3MUVpiVlJJSdIRdqWFxUnGyilT09KpUaO5hydLNulkI5o2k6zspNuoxjnIikIaTbFK2mpVRBrzoU2sWLqtkmMZibzSma0iZ5mppbOZcxZVWIxNjSaz1lbbqlUkViKZTiJi0SRHEuVka1QN7exzF3IclQ2ZMneRksyKqS0yt9RNQuq2WWxzFpTQSYxZdCsT0FmbzM3JthKbcitMbtnEIjkyqqucpcqubaOpKbcihqJZY0VwOeQsU5thn6pq4rATtdEe2jTCkBqXhDI"),
            (FilterType::Triangle, HashAlg::Mean, 8, "39wPfO//EZg"),
            (FilterType::Triangle, HashAlg::Mean, 16, "V+395fXz/PbvoD8d+F8lP348/X7zHH57UWvBS8B738k"),
            (FilterType::Triangle, HashAlg::Mean, 32, "L7uKzdeXE+zZp7e8M78T3hubB+ARnh670Pt4/9LaNA9+3BT9e+4AA/cNOwv3X/HhmIv9gYHfzz+RDz3uM5r9C3wopM/Gf+S/8kdqccNheDsDEvHTbp65t/23hplQMac1ATfGfBcejAnXsc4AlKjv+RHxB2kCc9Kd/Wvf8/zyR+A"),
            (FilterType::Triangle, HashAlg::Mean, 64, "H4yrvUzA3/n/uQ7BjPh5cHc7PseN/4i9Y+o/5zsC+/XHw1+c9wfZhcPuHJ8mf7F7l9sz79oxjiOdib7HH4G478Wr3+UnBcluDSdGyOpMmm4HRrrNfnWnzwRr2uPmA87tAHOyz+CL7/fIco/92H/u20Lz3eMQP38SOrOZa3IO+YS+GpHzmiHx3bhb0vZx63N/wnNeZlDDafEL/7x9DAEOBQ5e46Tsj84Re6ftMPOcS1VG5a0Z09tnbT+1n5IbZwBcQMHxsCPwBISS402v+f8DxMDIfrd7vGmTDwBxcdjy78c/gdnI7YrI6QH3bQPpjfhon27MQ+ft5gkHD9nlE/9GoPAYiJzhXc+o9O/2kmTEX2Z4uM2XMe7eRS+wvDdUbvjnHOZ/dXwcN30F7t9hxj8APGf7SD7gC90f7/DH/Af/S5YnQAgPA/uenxoA7AOjVw8zPA6+fMPLb6Do/DnJqZ8vzvOzP4942IPL9f+u3Hzg50HZp2DbP0/5iwM1Bwtv7DuoAEA75jz48r0bUEwGnFDSP7tD7ECy2OoGr0veB8zBYwR72gPGfOQxAHJyZexyJwm6UnvE5rfZz+ttI0iGNDTD+xGjwf7+EYMaAwAD7DfWYzqYgYOBSHPiKx5wz59NQSbhEw7HBO/fTl/n8sp5VrBPvPT/jac/MMD8MeGMr3y+iPc"),
            (FilterType::Triangle, HashAlg::Median, 8, "39wPfO//EZg"),
            (FilterType::Triangle, HashAlg::Median, 16, "V+395fXz/PbvoD8d+F8lP348/X7zHH57UWvBS8B738k"),
            (FilterType::Triangle, HashAlg::Median, 32, "L7uKzdeXE+zZp7e8M78T3hubB+ARnh670Pt4/9LaNA9+3BT9e+4AA/cNOwv3X/HhmIv9gYHfzz+RDz3uM5r9C3wopM/Gf+S/8kdqccNheDsDEvHTbp65t/23hplQMac1ATfGfBcejAnXsc4AlKjv+RHxB2kCc9Kd/Wvf8/zyR+A"),
            (FilterType::Triangle, HashAlg::Median, 64, "H4yrvUzA3/n/uQ7BjPh5cHc7PseN/4i9Y+o/5zsC+/XHw1+c9wfZhcPuHJ8mf7F7l9sz79oxjiOdib7HH4G478Wr3+UnBcluDSdGyOpMmm4HRrrNfnWnzwRr2uPmA87tAHOyz+CL7/fIco/92H/u20Lz3eMQP38SOrOZa3IO+YS+GpHzmiHx3bhb0vZx63N/wnNeZlDDafEL/7x9DAEOBQ5e46Tsj84Re6ftMPOcS1VG5a0Z09tnbT+1n5IbZwBcQMHxsCPwBISS402v+f8DxMDIfrd7vGmTDwBxcdjy78c/gdnI7YrI6QH3bQPpjfhon27MQ+ft5gkHD9nlE/9GoPAYiJzhXc+o9O/2kmTEX2Z4uM2XMe7eRS+wvDdUbvjnHOZ/dXwcN30F7t9hxj8APGf7SD7gC90f7/DH/Af/S5YnQAgPA/uenxoA7AOjVw8zPA6+fMPLb6Do/DnJqZ8vzvOzP4942IPL9f+u3Hzg50HZp2DbP0/5iwM1Bwtv7DuoAEA75jz48r0bUEwGnFDSP7tD7ECy2OoGr0veB8zBYwR72gPGfOQxAHJyZexyJwm6UnvE5rfZz+ttI0iGNDTD+xGjwf7+EYMaAwAD7DfWYzqYgYOBSHPiKx5wz59NQSbhEw7HBO/fTl/n8sp5VrBPvPT/jac/MMD8MeGMr3y+iPc"),
            (FilterType::Triangle, HashAlg::DoubleGradient, 8, "GUULgAM"),
            (FilterType::Triangle, HashAlg::DoubleGradient, 16, "wsNEEjUyIw6uUoKUiKBEHAmZ"),
            (FilterType::Triangle, HashAlg::DoubleGradient, 32, "iKiKIJrQNpIRMpZSjk6aK7OmBSdkRpUOry2YKeJoaCml7FoTiJSJpJWlMMFCVUPUhWOpplGtVTK1IzQGxkBFTEOpwqU"),
            (FilterType::Triangle, HashAlg::DoubleGradient, 64, "kEnqaurZWG5kkZSOzdoqS83FgDpIQ0WpLFkOiy1JEqMpagqlLFfWcRlGrSlorK2oSrJcuETdppjI5oaqWM2lbAq7FOkjjdbKuRA3lVhgLStkPDibUcncWRfLspROofKMmpixJHpRIyxISeMkqlTVemjWZImoXNUlqahIzVStZTlGyXFsUCfOU8wmGyPlphmn6sUpZq9FZMqEQzZmYUEhZHNXZ+VpLqdUaVUTYVmlMilKMVVrZFYxsibRqpWypGwUZtmm1q3cPIxNVsZcRBJj1BpzcVa0cpYrc6aeNmLWrkAUjIskKhU5QjzTGHpmM41kYnSrOLIyRamzECktmSSmTazllsWZpLqs"),
            (FilterType::Triangle, HashAlg::VertGradient, 8, "UpKUiWQcCZk"),
            (FilterType::Triangle, HashAlg::VertGradient, 16, "WhOIlImklaEgxVMVhWGNIlGsVTXVIqSC1kZFTUOpwqE"),
            (FilterType::Triangle, HashAlg::VertGradient, 32, "UCdOU8QmGiPlpjmn6tUpYi9FZMqEQjZmYUUhZGNeZ+VoJqM0SVUz4dGhMiFOMVVrZVSpkjaVapTihC6WLdgk3MnGnMxEUuNcWxRh1bJylkMz4p4mY9KqxDScjkUKVSkieNcYWjazjWZidKs4snJFKbMSaS2ZJKdNrGWW1Zmkuqw"),
            (FilterType::Triangle, HashAlg::VertGradient, 64, "gpJVXi5ZzbORcjZNppkGG2ijKE7atc0qQPlNXk5m1SpheVFYCgMVRefQvZhhJJa8mRyyVGUsVCyZmBOzySwnNqlsU2mpeuzll00SUTkW1TiSm000mqZYVZLkTeYxpkpaMzRJtmaOOiuVTTapTi4yrZUbbbO6LGWslTi1E6cs1XWkuVzdntq4U6mVS1Kb1ogWxxB2MhtTY1rWNnarKB2HLpYq4e4eRq0kRsuehg0vJS6OJZNqMiIrHHysVU1yli1ld6o0M5JNim5zrWoSV9nJ7WoaY1PElhlJDFtizW1EtKlM2mlKZTScLaQUi8Js1ClpZSXRahpmlSG0iMnSVBzZZObksdq0ZG5b1ea6dpRSdnnZFi5WmeTZOWWTbBOZTMhFZDJqR0c9kanERZlbUxu10apPOz0dlq6VKY1OKS2GIpk7pmipdEEolRItS93WSjiWkjpKVabqnNoZXQk73ExmmjMSm4OUyGcTE7t5ZZakmHaaE7NipfBOT0lsG0tTjVWTzao6k1mrviqkM00tSZNuEiwfLeUlJWaOZi0Ol2NkEZRcOSW1x+jYRFUqKCbNJkUnxc6oNmE0STYuzoqaJRjhRAqWpScrMdmcPpqpAsNI85KnxGiqbqxl2tKWbApt7KE2lp1Skn2UsTBxiXKUDdOy6tTKcZUOnWRKTsu2xazIeKw"),
            (FilterType::Nearest, HashAlg::Blockhash, 8, "zcYPaHZw0Pg"),
            (FilterType::Nearest, HashAlg::Blockhash, 16, "lbH1ZDXhHHL3ke8AoJrlNl42nU8B3EwXeDpB08Cj2ts"),
            (FilterType::Nearest, HashAlg::Blockhash, 32, "I88CzyWTU+m6o7S8M7xAnDu7J3kRjgep2Kcq29ZaJAYq3RVjeS8ihhdtGEr3ZdWogMjtwSDWzRm1PjjLM/q9DTwiqIvHN2wU44duIdVq+RuDEtDz5jyJq+2fDhFxELfVRLdubZME6lsVMQdngqov85XgD0hFNhlPqAP5Y8z6bfk"),
            (FilterType::Nearest, HashAlg::Blockhash, 64, "H4yrlDSQvVNuFfTwjhlBdjcUHQNPcuq5aspvYys2Q/TMx+/s0C9Ex8KsGl9I77CJlwPW7Fgx1AeFjbX1Fgkq8sOr/uUFJMkvNgVKyvKMkiSbKPlNFmW1yExLPuJ3G8bdA3fqjmAq3ddY8i7s7FyGGxbf3gOQo38eHmGd+FIMoYCOGhGTXSWVtLlY9vYbSUVxVDteLkWaT5Dbrq6EbA56VQZKoizwG8Yguyf3JQXVnVFHtWIZM9Jjb321Vd97IYBYMOSw6ON8QoTTx8yvuf+n4IBMPuMC6OsTEwR7QfSV61cTUtmPZKvt+GC/RQbpnqliB2fFweKl46EKC9T1U9fiJOgYqQzDTc/Isu9W6hbk2WB59o0vcX2VBY+0PidRGHiGD2Zj6rSdZ4kl7tbIX5jAHBpXYJqCScXTouotPNn/CpanYAYNDdsOz5tyaAAit7s7HF6WN4dJa4mb/mlJKdUpnvK0tLfQWIMDl7bOUj0qRwNZrzBJH425Kws1Awh/d1uxGXC75nwffp4wGE+nnhDTOJpQOEy0/O5zrlkaJo1hY2R7WoFWPsB9MHcwRS3xFkmtWG70rr2ZCuwZAkzEPCbf31PDoPb+FJkZGh463TuWYuSw1HKCynNqand6+J2DQCexEIxHBOb7Cl3n+oj5g7AvmsH0x60mdOHOpWDNo9C1FfE"),
            (FilterType::Nearest, HashAlg::Gradient, 8, "xiVGUhUpVdk"),
            (FilterType::Nearest, HashAlg::Gradient, 16, "tGiWidqorTWmitLRDk0rl6dya1KlNtVqVVWijqq02vo"),
            (FilterType::Nearest, HashAlg::Gradient, 32, "VGryuLXKCqWFb1UW5hJbmZltWuor1YYu6pQmKSqtM7MqVduYUtWata+12isqq2YrZlXa1FqmVtWcjvBKSi7dtNxW1WqSnTKrTVMaNbtJKmOo7hhT1qrq0nYim6zZraVcS5OVq1ubqqTTiFRZUUyVlK2qlWpYpbrIe3aVStcppLQ"),
            (FilterType::Nearest, HashAlg::Gradient, 64, "cnK1KmUl1S5WqslSZisRVnMW52JrdcnsWLWQS4oqTaWRkiVVSbKpLC0Vp3ApKy3WTZmyBlJVwqRXdEqp10qsZrKWw1Y1bVvLlBItq6WM8yVUmyQvmcooq5UUrXJGreesrKpUW1UI93U1MZW2qqS0yblWlfXWuitRpVYtjZW0MZVhWdkVrTajDlGnKmcttavcYiyqWnG1UrxFWW6bKiyvlXMXqUJyS2tZvZN6rumkWIMzsVRUUZNmTZfc0oVKNbpq7bRWSiuZNlfNUyvNqsI2VVZni2o2STlVqjKLonVpYZTs0kplyeZqLZdKZVpqZq0+LDtWKa100myqrlqzkU4to71GTbfocM0IW1UoTbWjbNUWykRUWVU1pVZJVUlFsWolpjWpKKoMN20iRaIy815VnbQtsRVpTUsldJWqNApbtpJF1axP003nvCkl0mZ9daVpZ23LjGFKNWoqTSbLVJuG1CWVqmJrJlU0s6pNxnKaaS0rYqqkh1Zb88oW2afyM5kvlLqYVbSLcswapYaVTLSxoUqlVWurWErOUaRRq6txS1k1bcljM5vbirwvKlWqONWSqSV3tyxV47a0WFFaRrguTWhaxW4bNVrdSVTTVnqjIqpSbFupw6jT0hq3bZZrWdNMceUxxaUbJVVWW5wsU9AnWSriojSzM3VS0rSZl1W2yrE"),
            (FilterType::Nearest, HashAlg::Mean, 8, "t4VWBIk+/3o"),
            (FilterType::Nearest, HashAlg::Mean, 16, "ToXa9j68DVUhUsnrqUJ+u8XMn0w1DopUjxGEy9lFCPM"),
            (FilterType::Nearest, HashAlg::Mean, 32, "L6inPSfBP+Vpvsb0n/4Muxnso8o1CfZnWV8u6SXqcqS0BRAeiCpqs7pMOmHzktMl6u1QkOeDDdKP0F1cgpAyIXQlbumXf9o3sp3Lfsk2BktkEpHccEfp1pTJbKIGumRXfcFjrH1JurgExWnQBwZCn8RjwO0zQZKJOwm/SnSCMqk"),
            (FilterType::Nearest, HashAlg::Mean, 64, "S6IZmWDCkSDU6RbSmokwFNU5Fgex24jsLgIHyBmsSa3mQD9KxvWrLNL023G0mTnWl/E3Tx9LjqAXAelnL7G877Qiby35kFPY3WJhzCDexiXDQvYXMBYgqoHxTPxC3YepYTU3rTim5mVYdMe54+WkyViX/MyPFn9Xe2rx56YK4Ze6yBeqCCSmfoB9HkaptKvZBfhJKVXU0KAzv+gppdAsHzUqk9j8zmoYHkU9QhTnWJ6O0/XNctpEXU021LeL5TBK8ZHyVPPwdsbY6zNrofok1WnO7adM3HvBKYIxUEfF4xW/4tmGpZdqb1c2tg1hn7hwnBVBk9xIw0hrOLMlsvcvorAgyqN1wI05tN+/kCzAbIVMY0XEcbcFjSqxNV6MMAplxqUSeU5XJm0cYdcoy51wHGYQw/67NM9nf9XiuJH/9gMHVSATyVzEsZWoLUPo5YTrZsyacJ+J98pCZGWrOJuPhECTj6ya0cfx1lY/zD1gYz07HxlxYT9T4spzo1HZRDvuJsfK3niR4hheYQ1V4jChoTvAtKnR0ciIgMtOPeah2xNAwoJyu+fYgMYQ2WARMZ0Cae2RJlLIjvZI7is/IQcuGUJX8r7r0BIRsMVZ8Iw85oMSY5znCHP30lz6HjcYVN9JeDL9PLm+f8XAfsM43JVnURkajD2WoMVWrxxPClS+m7M"),
            (FilterType::Nearest, HashAlg::Median, 8, "t4VUBIk+f3o"),
            (FilterType::Nearest, HashAlg::Median, 16, "ToXa9j68DVUhVsvrqUJ+u8XMn0w1DopUjxGEy9lFCPM"),
            (FilterType::Nearest, HashAlg::Median, 32, "L6inPSfBP+Vpvsb0n/4Muxnso8q1CfZnWV8+6SXrcqS0BRAeyCpqt7pMOmHzktMl6u1QkefDDdKP1F1cgpAyIXQlbumXf9o3sp3Lfsk2Bkt0EpHccEfp1pTJbKoGumRXfcFjrH1JurgExWnUBwZCn8RjwO2zQZKJOwm/SnSCMqk"),
            (FilterType::Nearest, HashAlg::Median, 64, "S6MZnWDCkSDV6xbS2okwFNU5Fgex24jsLgIHyBmsSa3mQD9KxvXrLNL023G1mTnWl/E3Tx9LjqAXEelnL7G877Qiby35kFPY3WJpzCDexiXLQvYXMBYoqoHxXPxC3YepYTU3rTim5mVYdMe54+WkyViX/MyPFn9Xe2rx5+YK4Ze6yBeqCCWmfoR9HkaptKvZBfhJKVXU0KEzv+kppdAsHzUqk9z8zmoYnkU9QhTnWJ6O0/XNctpEXU021LeL5TBK8ZHy1PPwdsbY6zNvqfok1WnO7adM3HvBKYIxUEfF5xW/4tuGpZdqb1c2tg1hn7hwnBVBk9xIw0hrOLMls/cvorAgyqN1wI05tN+/sGzAbIXMY0XEcbcFrSqxNV6MMgpl5qUSe05XJm0cYdcoy91wHGYQw/67Nc9nf9XiuJH/9gMHVSBTyVzMsZWoLcPo5YXrZsyacJ+J98pCZGWrOJuPhECTj6ya0cf11lY/zP9gYz07HxlxYT9T4spzo1HZRDvuJsfK3niR4hheYQ1V4jChoTvAtKvR0ciIgMtOPeeh2xNA4oJyu+/YgMYQ2WAxMZ0Cae2RJlLIjvZI7is/IQc+GUNX8r7r0BIRsM1Z8Iw85oMSY7znCHP30lz6HjcYVN9JeDL9PLm+f8XAf8M43JVnURkajD2WoMVWrzxPClS+m7M"),
            (FilterType::Nearest, HashAlg::DoubleGradient, 8, "tb9/VXo"),
            (FilterType::Nearest, HashAlg::DoubleGradient, 16, "uGZJtWu5QlXvqFatNap2lKm2"),
            (FilterType::Nearest, HashAlg::DoubleGradient, 32, "VPem9RZPl5NJ7NRu2l6LR25ULVaqKddZajKVUZukuaza+rKqDFFtplO3a6lqtklTqkysJnVSVItUKVt3t8xUilrJVcw"),
            (FilterType::Nearest, HashAlg::DoubleGradient, 64, "nqrUZlrFTMttVSXNqzEqUaSOxqpmdFsrjJHKqSznGLMUbWp2RllTkrp0rWnKq3U5j5KULV1Bo7xqRvammYhVk1tj3Voqx6RYchJOjVxmq6qVMauaVg1WWNa1lpQ1pmSpLNqN6iXVCFNISZRdc1gRMhrVlSytqpVqWKW6yHt2lUrXKaS0qXSZamNRTVVFtxlF6YyX1fNMtSrhSiSqYZpqVNGZdmalYy9WtdWsiSSFGlppmlRtyNRakipJusVW1irVU9GkS3XtcYlRVexEllRlNYo3UU41Wmt1WKmqFVOSLbWxNFo9LJMt2jUndetVscRVVLk6axOrcitXQaprXVe2x5TK0VMpmcOy"),
            (FilterType::Nearest, HashAlg::VertGradient, 8, "6lSVq6naSlo"),
            (FilterType::Nearest, HashAlg::VertGradient, 16, "SlRKoioRXZNWKdkylBR7G12ZQ+OhkWtq+5ZR6dplVcw"),
            (FilterType::Nearest, HashAlg::VertGradient, 32, "XbRUdaRS9SnMiirTrlSlbl2jpiKp2+bqppy4lcqaTpWq1uoSW9Uq03qr2k26rVVT58yqlUqsVUpuS3OVbto0qs3YvVVVKa2q2SW6TKUqK0c1p5ktmtGl1UlKbBkwnbJVWdqarCpTWW51yjqLkspkQ1dBqmtdV7bHlMrRUymZw7I"),
            (FilterType::Nearest, HashAlg::VertGradient, 64, "sjx1EiszRVlHbk1LtIoklVnWJEqmtamtaiZlTqRi8sgdjUVde56iU6VSLSqL1lWboXWabbU4uimdqVeX3K0usqdqUVIXVUk1tCSTkxxSiWVYKrY2NTpFuu5UjXZbVc3qLVU5y2TOqK3VKharKrZavNVZpUmpa9MgtKkyM66dxYq0kVWVltUquildpnqp1oyo41uxc2ySTk9VqDaZtVSqShNlaUqSWiXZs0KVRjVtlZSqpTKqcjKpmSxCktRYUlV1Nko07ZpRz2Q6lXmWl2TVzEu7RG+mUmldTNuczW5uxLlV6e3KvE3JSuZ6qprbtDZLco1UEpOiOVPFuqvS1GzVUQpL+qql7pbYFJMqLdfaWknqVqdUU6xKu2e0jNM0RZmrFhauyia9VKmVSbaSXMmK0cCoda0sWUu1JN2YnFejilmmKmmp1tWttHqxke1UW9mWstq6KgTXnprJTWKrtSRXm6jWltVWlDeVSIgsJVUUC1bSkpWm6bNWTatOrUnyZVVZppZilRmqKs8gO6UYNltJqqqdfL0oSW0+S6WUrJlmlJyV2SI1z0i6xdZbKXNGVNsSZc6Yvpc1TVKq0WpWZYo1xk0VmSFTpMqalsxM2lZNKlOmxrTrZCxyVlSXZ5egTsWojJmWjcpizXVTrbRdt61CqlbKVNVo405faua0zqNqVpc"),
            (FilterType::CatmullRom, HashAlg::Blockhash, 8, "zcYPaHZw0Pg"),
            (FilterType::CatmullRom, HashAlg::Blockhash, 16, "lbH1ZDXhHHL3ke8AoJrlNl42nU8B3EwXeDpB08Cj2ts"),
            (FilterType::CatmullRom, HashAlg::Blockhash, 32, "I88CzyWTU+m6o7S8M7xAnDu7J3kRjgep2Kcq29ZaJAYq3RVjeS8ihhdtGEr3ZdWogMjtwSDWzRm1PjjLM/q9DTwiqIvHN2wU44duIdVq+RuDEtDz5jyJq+2fDhFxELfVRLdubZME6lsVMQdngqov85XgD0hFNhlPqAP5Y8z6bfk"),
            (FilterType::CatmullRom, HashAlg::Blockhash, 64, "H4yrlDSQvVNuFfTwjhlBdjcUHQNPcuq5aspvYys2Q/TMx+/s0C9Ex8KsGl9I77CJlwPW7Fgx1AeFjbX1Fgkq8sOr/uUFJMkvNgVKyvKMkiSbKPlNFmW1yExLPuJ3G8bdA3fqjmAq3ddY8i7s7FyGGxbf3gOQo38eHmGd+FIMoYCOGhGTXSWVtLlY9vYbSUVxVDteLkWaT5Dbrq6EbA56VQZKoizwG8Yguyf3JQXVnVFHtWIZM9Jjb321Vd97IYBYMOSw6ON8QoTTx8yvuf+n4IBMPuMC6OsTEwR7QfSV61cTUtmPZKvt+GC/RQbpnqliB2fFweKl46EKC9T1U9fiJOgYqQzDTc/Isu9W6hbk2WB59o0vcX2VBY+0PidRGHiGD2Zj6rSdZ4kl7tbIX5jAHBpXYJqCScXTouotPNn/CpanYAYNDdsOz5tyaAAit7s7HF6WN4dJa4mb/mlJKdUpnvK0tLfQWIMDl7bOUj0qRwNZrzBJH425Kws1Awh/d1uxGXC75nwffp4wGE+nnhDTOJpQOEy0/O5zrlkaJo1hY2R7WoFWPsB9MHcwRS3xFkmtWG70rr2ZCuwZAkzEPCbf31PDoPb+FJkZGh463TuWYuSw1HKCynNqand6+J2DQCexEIxHBOb7Cl3n+oj5g7AvmsH0x60mdOHOpWDNo9C1FfE"),
            (FilterType::CatmullRom, HashAlg::Gradient, 8, "ykcBMjMiDq4"),
            (FilterType::CatmullRom, HashAlg::Gradient, 16, "iKiqNJr4JpJTEoZGiEqasjWcRmeURoMtnC2gSWgprc0"),
            (FilterType::CatmullRom, HashAlg::Gradient, 32, "kFjqaurZWm5kkZSOjcgqSs3FlLJIQ0WpLEkuyylLEqerakolLFWKE5nmrYlpqVikTtTmuNRH5prKxqSqWM0k6QajluuzmHaWWWElPWQ0PStQjVxZEcuMlWaLsoyKrJG0+lMjLkhJqySqXNdSatUkiape1yWpqFrNVK1FOUbJcWw"),
            (FilterType::CatmullRom, HashAlg::Gradient, 64, "Y8akViRlzuiZXNNSxqhINJhck2tmU6qtlfWmWAmrybTg/DVFtePJ5XF11m2zRZkIykVYV0qdxjLC5Mpgho2sJPJUY/CVpGkmwrNxo7QqiiaxI5VmrRKj6pIVrXJyqeZsrDlJUnSp5FIkmdRWriRn2a1JZFBasytbhZykPRnnrcRXpdhYzbT9VFYsaVM9pVJRaR0pM3TZbJjlU1a2pmQDxaMlGXKmxWJMndFUvDnEbFW7MtWFacpyZYbaxsrJJbFOqfRUzimtptTNcCbTqNqgVnFnp1lN1CTTpOIcVWuapMGs4WhFKspsLJRLonVpTGxqbLKiajNkYk2o1eyqmHVjvlqFVcfQXses2zVTjTZjTDMWy1LRmHXeZJVZVZtSJrpmJjO1NSeOM02iMyt8ZVpNlZEtJpXWTc1MU9piVlJJadJRdqWFxUnGy2lT0tKpUau5liVLNmlkK5k2k6yspNuqzznJikI6TZFKWipVRhrzoU2mWLqtlmkZq7TS2a0idZmppbNdcxZV2oxNjSazxlbbqlUpViKZTiZi0WRFGuVke1QM7exzF9IclUmZEleRksyqqS0yt9RtS+u2WWzzkpfQyYxZVCuT0lmaxc3JtpLacitMasnEJjk6qqucpcoubaOpqbcihqJJY0VwOeQsU5thm6pq4rCRtdke2jTC0RiWhDI"),
            (FilterType::CatmullRom, HashAlg::Mean, 8, "39wPfO9/EJg"),
            (FilterType::CatmullRom, HashAlg::Mean, 16, "E+395XXz/PbvID8d8F4lP3483U7zHF5rMWvDS8F738k"),
            (FilterType::CatmullRom, HashAlg::Mean, 32, "L7OKz9WXE+jZp7W8M71T2huLJ+QRnh670Pt439baNA9+2BT9ee4CA/cNOwv/X9HhmIr9gYHfzj+VDyzuM5r5CXwopMvGP+S+8sdqYcNoeDsDEvHTbp65p/23pplQMac1ATfGfJcajAnVsY4AlKhP+RHxB2kCM9Kf+WvL+9zyR+A"),
            (FilterType::CatmullRom, HashAlg::Mean, 64, "H4yrvUzA3/v/uQ7BjLhRYHe/PsfN/oi9Y+o95zsC+/THw0+c9IvZhcPuHJ1mf7F7Fdsz79oxjiOdibzXHoGo78Wr3uUnBcFuHSZGyOhMGm4HRrhNenWnzwQr2uPmA87tAHOyz+Cr7ffJdo/92H/u20Lz3eMQP38SOjOJa3MO+YSuGpHzmiHx3bhb0vZx63NX0nNeZlHDabAb/qx9jAEOBQZao6Tsj84Ze6ftMHOcC1VG5awZ09tnbT+1n5IbZwBcQMHxsCPwhISS402v6b8DxsDIbrd7vGmTDwBxcdjy78d/wtnI7YrIaCH3bAPJzfhon27MQ+7p5gkXD9nlE+9CoPAYqZzhWc+o9Ov2mmzEX2JpsM2HMe7eRS+wvDfUbrjnXGZ/dWwcN30F7t9Bxx7APGPbSD6gC90f7/DH/E/fS5anSAgNBfue2hMA7AMjVw8zPA6+fMNKb6Do/DnJqZ8vzvOzP4942IPL9d/u3Hzg50FZo2TbP0/5iwM1Bwtv7BuoCkA75nzw8pkbUEwGnFDSP7tD7ECy3KoGr0neJ8xFYkR72gPGfOQxADIyZexyJom6QnvEprfZ3+5to1iGNDTD2xGjwf7+EYMaCxgD7TeWYy6ZgZOBSHPiKl5wy59NQSbhEg7HBG/fTl/n8sp5VrBvuNTfhacvMMD8MemMr3C+iPc"),
            (FilterType::CatmullRom, HashAlg::Median, 8, "39wPfO9/EJg"),
            (FilterType::CatmullRom, HashAlg::Median, 16, "E+395XXz/PbvID8d8F4lP3483U7zHF5rMWvDS8F738k"),
            (FilterType::CatmullRom, HashAlg::Median, 32, "L7OKz9WXE+jZp7W8M71T2huLJ+QRnh670Pt439baNA9+2BT9ee4CA/cNOwv/X9HhmIr9gYHfzj+VDyzuM5r5CXwopMvGP+S+8sdqYcNoeDsDEvHTbp65p/23pplQMac1ATfGfJcajAnVsY4AlKhP+RHxB2kCM9Kf+WvL+9zyR+A"),
            (FilterType::CatmullRom, HashAlg::Median, 64, "H4yrvUzA3/v/uQ7BjLhRYHe/PsfN/oi9Y+o95zsC+/THw0+c9IvZhcPuHJ1mf7F7Fdsz79oxjiOdibzXHoGo78Wr3uUnBcFuHSZGyOhMGm4HRrhNenWnzwQr2uPmA87tAHOyz+Cr7ffJdo/92H/u20Lz3eMQP38SOjOJa3MO+YSuGpHzmiHx3bhb0vZx63NX0nNeZlHDabAb/qx9jAEOBQZao6Tsj84Ze6ftMHOcC1VG5awZ09tnbT+1n5IbZwBcQMHxsCPwhISS402v6b8DxsDIbrd7vGmTDwBxcdjy78d/wtnI7YrIaCH3bAPJzfhon27MQ+7p5gkXD9nlE+9CoPAYqZzhWc+o9Ov2mmzEX2JpsM2HMe7eRS+wvDfUbrjnXGZ/dWwcN30F7t9Bxx7APGPbSD6gC90f7/DH/E/fS5anSAgNBfue2hMA7AMjVw8zPA6+fMNKb6Do/DnJqZ8vzvOzP4942IPL9d/u3Hzg50FZo2TbP0/5iwM1Bwtv7BuoCkA75nzw8pkbUEwGnFDSP7tD7ECy3KoGr0neJ8xFYkR72gPGfOQxADIyZexyJom6QnvEprfZ3+5to1iGNDTD2xGjwf7+EYMaCxgD7TeWYy6ZgZOBSHPiKl5wy59NQSbhEg7HBG/fTl/n8sp5VrBvuNTfhacvMMD8MemMr3C+iPc"),
            (FilterType::CatmullRom, HashAlg::DoubleGradient, 8, "GUUKgAM"),
            (FilterType::CatmullRom, HashAlg::DoubleGradient, 16, "ysdFMnUyIwysUoqUiaRElCmZ"),
            (FilterType::CatmullRom, HashAlg::DoubleGradient, 32, "iKiKMJr4NpJRspZSjE6aKrOaBSVkRpUKjy24KeBpbCmlzVoTiJSJpJWlMMlCVUPUjWOrplGtVTK1ozCG1kBFTEOrwqE"),
            (FilterType::CatmullRom, HashAlg::DoubleGradient, 64, "kEjqaurZWm5ksZSOzdpqWs3FkDJIU0WpLEkOyy1JEiOpagqlLVXWVBlGqQlpra2oSqJeuETdppDIZoaqWM2lbA66FOkjrdbKuRAllVhkLSlkPDmbUclcWRfLsrROodKMipixNHpRIyxIS+ckqlTXWmjWZImqXlYlqalazVStZTlCyXFsUCdOU8wmGivlphGn6pUpYi9FZMqEQzZmYUEhZHNXZ+loLqdUaVUXYVmlMilKMVVpZFY5sjfVqoWypGwWJpmm163cPIzPVtJMRBJjlBtzcVa0cpYrc6KeNmLSrshUzIskqhUpQjjXWFpms41kanSrOLIyRamzESktmSSmTaxlls2ZpLqs"),
            (FilterType::CatmullRom, HashAlg::VertGradient, 8, "UpqUieQUCZk"),
            (FilterType::CatmullRom, HashAlg::VertGradient, 16, "WhOIlJmklaEgxVNVhemtIjmsVz2VIqSD1kZFSEOrwqE"),
            (FilterType::CatmullRom, HashAlg::VertGradient, 32, "WCdOU8wmGiPlpjGn6tUpYi9FdMqEQjRmcUUhZGNeZ+NoJqM0aVU36dGhMilOMVVrZVS5kjaFahTilK5WLdk0lMnGmM5EEuNcWxRh1bJytkMxqp4ma9KqxHWcjmyKVWkiOtVYWjazjWZqNKs4snJFKbMRaS2ZJKdNrGWWzZmkuqw"),
            (FilterType::CatmullRom, HashAlg::VertGradient, 64, "ihJVWi5ZzbORcjZNZpkGG2ijKE6atO0qQKlNXk5m1SpheVN4ChMVRffUvZhhpJasmRSyVOUsVCyZmDOzySinNqlsUWmpeuzFt00SUTkWlThSm200mqZYVdL2zfaxpkpaMzRJtmaOKiuVTDapSuoyrZ8bbbO6LGWulTi1Eqcs13Vkudzdnto4W6mVS1Kb1ogWxxRWMhtbI1rWNjarKB2HrpIq6e4WVo0kVsuehgkrJS+OJZNqMiIrHGyuVU2yti1tV6o0M5JNim5jrWoSV9lJ7SoaY1PEkllJDFsizWlktKlc2mVKRTScLaQUisJu1ClpZSXVahpmlSG0iM3S1BrZZqbUsdq2bGZZ1ea6dpRTNnnbFi5WmeTZOWWTbBPZTMhFZDJ6RUY8kanERZlKUxu1UapPuz0dlqq1KY1OqS2mIpk7pmipdGkolVItS93WSjiWmjJKVabqvtpZXQka3Exm2jMSG4OUyFcRE7tpZJakmDaaE7NipVJOT0lsm0tTjVWTzao6k1mrmiqkM00tSZNqEiifLWUlpVaOZi2Ol2NkE5RcOSW1x+jIRFUqKCbNJkUnzc6oNnE0STYuzsqaJRjhRAqWpSYrMdmMHpqpAsNI85LnxGipbixF29LWZAp9raF0lp1S0n2UsTDziXKUDdOy6tTKWZUOnWRKTsu2xazMUK4"),
            (FilterType::Gaussian, HashAlg::Blockhash, 8, "zcYPaHZw0Pg"),
            (FilterType::Gaussian, HashAlg::Blockhash, 16, "lbH1ZDXhHHL3ke8AoJrlNl42nU8B3EwXeDpB08Cj2ts"),
            (FilterType::Gaussian, HashAlg::Blockhash, 32, "I88CzyWTU+m6o7S8M7xAnDu7J3kRjgep2Kcq29ZaJAYq3RVjeS8ihhdtGEr3ZdWogMjtwSDWzRm1PjjLM/q9DTwiqIvHN2wU44duIdVq+RuDEtDz5jyJq+2fDhFxELfVRLdubZME6lsVMQdngqov85XgD0hFNhlPqAP5Y8z6bfk"),
            (FilterType::Gaussian, HashAlg::Blockhash, 64, "H4yrlDSQvVNuFfTwjhlBdjcUHQNPcuq5aspvYys2Q/TMx+/s0C9Ex8KsGl9I77CJlwPW7Fgx1AeFjbX1Fgkq8sOr/uUFJMkvNgVKyvKMkiSbKPlNFmW1yExLPuJ3G8bdA3fqjmAq3ddY8i7s7FyGGxbf3gOQo38eHmGd+FIMoYCOGhGTXSWVtLlY9vYbSUVxVDteLkWaT5Dbrq6EbA56VQZKoizwG8Yguyf3JQXVnVFHtWIZM9Jjb321Vd97IYBYMOSw6ON8QoTTx8yvuf+n4IBMPuMC6OsTEwR7QfSV61cTUtmPZKvt+GC/RQbpnqliB2fFweKl46EKC9T1U9fiJOgYqQzDTc/Isu9W6hbk2WB59o0vcX2VBY+0PidRGHiGD2Zj6rSdZ4kl7tbIX5jAHBpXYJqCScXTouotPNn/CpanYAYNDdsOz5tyaAAit7s7HF6WN4dJa4mb/mlJKdUpnvK0tLfQWIMDl7bOUj0qRwNZrzBJH425Kws1Awh/d1uxGXC75nwffp4wGE+nnhDTOJpQOEy0/O5zrlkaJo1hY2R7WoFWPsB9MHcwRS3xFkmtWG70rr2ZCuwZAkzEPCbf31PDoPb+FJkZGh463TuWYuSw1HKCynNqand6+J2DQCexEIxHBOb7Cl3n+oj5g7AvmsH0x60mdOHOpWDNo9C1FfE"),
            (FilterType::Gaussian, HashAlg::Gradient, 8, "wsMAEjEiCo4"),
            (FilterType::Gaussian, HashAlg::Gradient, 16, "iKiKcJrwNhITEoRKikqaohUORkYUBoMtmCmoSWwppcw"),
            (FilterType::Gaussian, HashAlg::Gradient, 32, "kFnKaurZ2G5kkZSOzMkISs3FgLNMQ8SpLEkOyylJEqcpS4IlLFeCMRlGrSlpqdi0TtTmuNRG5prIxqSqWM8E6Qej1MszmHaWWWAlPXA0PTtQiRxZE8uMlUaLsoyKuLGU+NEjLkhLoyTKWNdSatRkmehcxi2oqFLNZK1FOWbJcXw"),
            (FilterType::Gaussian, HashAlg::Gradient, 64, "Y8akVmZhzqiZTMNyRqhIPJhMg2tmW+islfWGWQmjybRw9BZHsePJ5XF1lmezZZkIymRYd8odxjLCxMpgxo2sJPJUY/CUpGkmwrFxJ7QiiiazMYVmrzKj5pIVrXJyqeZs7DnpcnapZlIkmcVSbiRnWaVJZnBakw9bhZzkGRmnPcRXpchYzbX9VFYsaVMcpRBRaR0rMzzpLJ3lV08ypkQDxYMlGTKmxGZEnVFUlDnEYEWzGtWEScpwZYbaxovJJbNOqXJUzjitpsbNcCbTqNigVnFmp1lM3iTToOY8FWvaJMGk4GhFKspsbIRronFpTGxq7LOiaDNkYkyoteyikHVjvBqFRcbwRmesmyVTzTZmTDMWzVLZmHfeZJZJVZNSJrpmJjOxNSeOM2WCMyk8ZxpNBZEtIpdWyc3MEXpiFlJJSdJRdqfFwUnHywlT09KpUaO5hyNLNmlkI5s2l6zkpNuoxznJjkI+T7FLWmpXRh7zoU2sWLrtlmcZiazama0nZ5mppbOZcwZV2IxNrSazxlbbLlUkViKZTmIi0SRHMuVkc1Qd7exzF3IclQmZMHcRksypqSkyt9RMwemyWWxzkpbRyYzZbCsT0lmYzM3IthKbMyrM7snEJjkzqKucpcoubaPpKbcihqNZY01wOeYsU5thn7po4rATtfke2jTC0RiXxDI"),
            (FilterType::Gaussian, HashAlg::Mean, 8, "394PfO//EJg"),
            (FilterType::Gaussian, HashAlg::Mean, 16, "P+X95/Hz/Pbv8L8f8B8lP358/X7zHH57MWvBC8D738k"),
            (FilterType::Gaussian, HashAlg::Mean, 32, "L7OKzd+XE/jZtz/8O78T/hufB/ARnh770Pt8/9LaNA9+2BT8e+4AA/cNOwv/X/GhmIv9AYHfzz+THz3uM5r9C3yopI/mf+S/8kd6cMNj+DsDMvHTbp65l/23hhlQMec9ATfGfBcejgmXsc4AEaDP+QHwB2kDc9Kf/WvP8/zyR+A"),
            (FilterType::Gaussian, HashAlg::Mean, 64, "H4zvvczA3/n/uQ7HjPhZcHe7PseN/4i9Y+s/x3sC+/XHw1/cdwfZh8PuHJ9Gf7B7h8sz79oxjiOdib7HH4G478Wr3+UnBcluDSfOyOkMGu4HRrjNfmWHzwQz2OPmA87tAHOK7+CL7//Ico//2H/+20Lz3eMQP38QOjOZY3IO+YS+G5HzmiHx3bgb0vZx63N/wnPeZkDDafEL/rh9DAEOBQ5e46Tsj84BfqfvIPOcD0Vm9a0Z0/tnbD+9n5IbZwBcQMXxsCPwBISC402v+f8DxsDIfvd7+OmXDwB5cdjw74c/gNnI7YrI6QH3bQPpjfhon2/MQ+ft5gkHD9nlE/9GoPAYiJzhXc+o9P/0mmTE32J4uM2XMe7+Rz+wPD9UbvjnHOZ/dWw8I20F/l9hxj+APCf7SH7gG90f7/DH/Af/254HQAgPA/uOmx8A7AOD1w8zPA6+bMPHb6D4/DnJqZ8vzvf3P4942KPL9f/+nHzA4wHZ52CbP077iwEkBwtv7DuoAEA75jz48L0bUGwGnFDSP79B7ACw2OIGr0veB8zBYwR72gPGfOQxAHJyRex2Jgm6QnvExrf5j+9tA0jGNjTD+xGDwf7+EYMaAwAD/DeWYzqYgYOBSHPmKR5wz59NQWbhEw7PHO/fT1/n9s95V7BHvPX/jac/MMD8MeGMr368gPc"),
            (FilterType::Gaussian, HashAlg::Median, 8, "394PfO//EJg"),
            (FilterType::Gaussian, HashAlg::Median, 16, "P+X95/Hz/Pbv8L8f8B8lP358/X7zHH57MWvBC8D738k"),
            (FilterType::Gaussian, HashAlg::Median, 32, "L7OKzd+XE/jZtz/8O78T/hufB/ARnh770Pt8/9LaNA9+2BT8e+4AA/cNOwv/X/GhmIv9AYHfzz+THz3uM5r9C3yopI/mf+S/8kd6cMNj+DsDMvHTbp65l/23hhlQMec9ATfGfBcejgmXsc4AEaDP+QHwB2kDc9Kf/WvP8/zyR+A"),
            (FilterType::Gaussian, HashAlg::Median, 64, "H4zvvczA3/n/uQ7HjPhZcHe7PseN/4i9Y+s/x3sC+/XHw1/cdwfZh8PuHJ9Gf7B7h8sz79oxjiOdib7HH4G478Wr3+UnBcluDSfOyOkMGu4HRrjNfmWHzwQz2OPmA87tAHOK7+CL7//Ico//2H/+20Lz3eMQP38QOjOZY3IO+YS+G5HzmiHx3bgb0vZx63N/wnPeZkDDafEL/rh9DAEOBQ5e46Tsj84BfqfvIPOcD0Vm9a0Z0/tnbD+9n5IbZwBcQMXxsCPwBISC402v+f8DxsDIfvd7+OmXDwB5cdjw74c/gNnI7YrI6QH3bQPpjfhon2/MQ+ft5gkHD9nlE/9GoPAYiJzhXc+o9P/0mmTE32J4uM2XMe7+Rz+wPD9UbvjnHOZ/dWw8I20F/l9hxj+APCf7SH7gG90f7/DH/Af/254HQAgPA/uOmx8A7AOD1w8zPA6+bMPHb6D4/DnJqZ8vzvf3P4942KPL9f/+nHzA4wHZ52CbP077iwEkBwtv7DuoAEA75jz48L0bUGwGnFDSP79B7ACw2OIGr0veB8zBYwR72gPGfOQxAHJyRex2Jgm6QnvExrf5j+9tA0jGNjTD+xGDwf7+EYMaAwAD/DeWYzqYgYOBSHPmKR5wz59NQWbhEw7PHO/fT1/n9s95V7BHvPX/jac/MMD8MeGMr368gPc"),
            (FilterType::Gaussian, HashAlg::DoubleGradient, 8, "GUQCgAI"),
            (FilterType::Gaussian, HashAlg::DoubleGradient, 16, "wsNFEjEyIgyMEoKUkKAEHAmZ"),
            (FilterType::Gaussian, HashAlg::DoubleGradient, 32, "iKiKMJrwNpJzMpZSjE6aKrOWBidMRpEOjy2YKeBpbCilzFiTiJSJpJWBMMFSBUXUjWOpplGtVTK1IzRCxkBFSEOrQqE"),
            (FilterType::Gaussian, HashAlg::DoubleGradient, 64, "kFnKaurZWG5kkZSOzNgIWszNgLJIw0SpLEkOyy1JEqMpSgqnLVfGcRlGqSlppKyoSqBcuETN5pjIRoaKWM2k7A7rlOkjjdaCORA3lVhgLSl0PDmZEcncWRPLtpROqLKMipixJHhRIyxIS+ckqlTXemrWRAnoXNYtqahCzVStYTlmzXF8QCZOU8wmGyPtpjGn64UpZqtFZMqEQzZmYUMhZHNGZ+VrLmd0aVUTYVmlMiFOMRFrZFQ5sibRq5WihW4cZpgm3oncPMzPVsbMRBJj1Btzc1a0cpYrc+KOJmPWrkRU3ItkKJU5QjjXGHpmsolkYjCrOLIyRSmzECstmSSnTaxlks2ZpDvs"),
            (FilterType::Gaussian, HashAlg::VertGradient, 8, "EpKQgWQcCYk"),
            (FilterType::Gaussian, HashAlg::VertGradient, 16, "GJOIlImklaEwxVMVpWGNYjGsVTy1IrSCxkJFSEOpYuE"),
            (FilterType::Gaussian, HashAlg::VertGradient, 32, "QGZOU8wmGyPt5jnn6sVp4i9FZMqEQzRmYUEjZGNOZ+VoJqd0SVUzYVGhMiFOMRVjZVSpkzaVapTikC6eLdg0nMnGnMxEEuPcWxRh1bJylkMz4p4mY9KqxHScjkSAlTliOJcYWjaziWZiMKk4snJhKbMSay2JJKdNrGWWzZmku+w"),
            (FilterType::Gaussian, HashAlg::VertGradient, 64, "ghJVXiZZzbORcjZN5pkGO2jjKE7aFE8qQPltXk5m1SpheVlYCgMXxefQvZhhJpasmRyz1OUsVDyZmDMzySwmNulMU3mpOszlt00SUTkW/TiSm000miZYX5K2TeYxpkpaMzxJtmeOOiuRTTa5TiwyrZ8bb7O6LGWsFDi1EzY8nXWkuNzdHtw4U6mVS1Kb1ogWxzB2MhtTI1rGNnaqKB2HLpYi4e4eRo0kRsuehg0rJQzOJZNqMiIjHGwoFU2yli9td6o0M5JNim9zrGIzR9nJzSoaY1PEkhlJDFsizW1ktKlM2mHKZTScLaQUi0JsxClhZSXRahpmlSHkiNnS1B7ZZMbksdK0ZmxZ1+S4dpRzNnlZFg5WmfTYOWWSbBMZXNhNZDJ4R0c8kenERZkbUxu10S5POz0dlq6VKY1OOT2GIpk7pmj5dGFolRMta93WSjiWmjFKVbbKvNIZXQlb3Exm2jMSG8OUyGcTE7txZZbkWDaaEzNi5/BOT0lsM0NTjVSTzao7g1mrzjqkMw0tSZNuEiwfLeVhIWaOZj0Ol2NkE5RcOSW1x+zYRFUqKCbNJkknzc4oNmE2yTYuxoqeJRjhRAqWpSYrMfGMHpqpAsNM85LjxGiqbqxh0tLWZAp97KE0kp1Tkn2VsTDxiHOcDcMyatTKcZUPjWRORst2xazMcK4"),
        ];
        #[cfg(feature = "imgalifier")]
        #[rustfmt::skip]
        let data = &[
            (FilterType::Lanczos3, HashAlg::Blockhash, 8, "zcYPaHZw0Pg"),
            (FilterType::Lanczos3, HashAlg::Blockhash, 16, "lbH1ZDXhHHL3ke8AoJrlNl42nU8B3EwXeDpB08Cj2ts"),
            (FilterType::Lanczos3, HashAlg::Blockhash, 32, "I88CzyWTU+m6o7S8M7xAnDu7J3kRjgep2Kcq29ZaJAYq3RVjeS8ihhdtGEr3ZdWogMjtwSDWzRm1PjjLM/q9DTwiqIvHN2wU44duIdVq+RuDEtDz5jyJq+2fDhFxELfVRLdubZME6lsVMQdngqov85XgD0hFNhlPqAP5Y8z6bfk"),
            (FilterType::Lanczos3, HashAlg::Blockhash, 64, "H4yrlDSQvVNuFfTwjhlBdjcUHQNPcuq5aspvYys2Q/TMx+/s0C9Ex8KsGl9I77CJlwPW7Fgx1AeFjbX1Fgkq8sOr/uUFJMkvNgVKyvKMkiSbKPlNFmW1yExLPuJ3G8bdA3fqjmAq3ddY8i7s7FyGGxbf3gOQo38eHmGd+FIMoYCOGhGTXSWVtLlY9vYbSUVxVDteLkWaT5Dbrq6EbA56VQZKoizwG8Yguyf3JQXVnVFHtWIZM9Jjb321Vd97IYBYMOSw6ON8QoTTx8yvuf+n4IBMPuMC6OsTEwR7QfSV61cTUtmPZKvt+GC/RQbpnqliB2fFweKl46EKC9T1U9fiJOgYqQzDTc/Isu9W6hbk2WB59o0vcX2VBY+0PidRGHiGD2Zj6rSdZ4kl7tbIX5jAHBpXYJqCScXTouotPNn/CpanYAYNDdsOz5tyaAAit7s7HF6WN4dJa4mb/mlJKdUpnvK0tLfQWIMDl7bOUj0qRwNZrzBJH425Kws1Awh/d1uxGXC75nwffp4wGE+nnhDTOJpQOEy0/O5zrlkaJo1hY2R7WoFWPsB9MHcwRS3xFkmtWG70rr2ZCuwZAkzEPCbf31PDoPb+FJkZGh463TuWYuSw1HKCynNqand6+J2DQCexEIxHBOb7Cl3n+oj5g7AvmsH0x60mdOHOpWDNo9C1FfE"),
            (FilterType::Lanczos3, HashAlg::Gradient, 8, "ykcgEjEySoo"),
            (FilterType::Lanczos3, HashAlg::Gradient, 16, "iKCqNJr4Z5JTkpRKiEq6uiWfRmeUTqctnC2gSWworc0"),
            (FilterType::Lanczos3, HashAlg::Gradient, 32, "kEjqTsrZ2mxksZSKjdkqS8zFkLZoU0SpLkkuSSlJEqepbsJkLVWKQ9lkpQloolSkTtRmmNRCppjKxqVuWM2M7QOjluuzmHaWWWElNXQ0PatRjVxZE8uMlGaLspyKrJG2clMjLkhJ6wSaWNcyatWkicpa1mW7qUjNdK1tKWbJcWw"),
            (FilterType::Lanczos3, HashAlg::Gradient, 64, "Y8ekRiZlz2m5WtFSxqxYNZhbk2tmU6qtlfWmUAmrybZi+FRFO6PN5XVXl22yVZ1IykVbV8mdxrLCxspgxo2sJbBUY/GVtGkmQrtxLbQiiiaRo5VmrRax6pIVpXJyreJs7BlJR3Sp5NYkmdaWpiZnma1JZlBasQtbjZxkNVnnrMRXpdhYzbXVlFYsaVMdpVJRaR0pNXXJbJRlV8eypmUDRYMlWRImxepUndFUlLnMbFW7GpWFSetwbYTajlrZJbNOqfZUzimpovTNcGbXqNqgVmVms9gE1CzTocIcFWuSJMWs4WhFOspsbpRLplFtTEgqarLiarN0Yk2oleyymFVisl6FVcb4TMesmzVTKTZmSDMWzkLRmDXaZZVYVZNaJrlmpjO1NSbOM2WiMytsZVpFJJUpJo2W7EnMU5tiVlpJSdvRNqWF1UnWy21Tk/qpUam5liVLNmlkKZk2m6ykpNqsyynJikIaTZFKWipVRhozI02kWLqtlWUZi6Wa2a0nd5mpJLNdcxZV2sxELSazylZbqlUkViLZTiYy0WRNmuVke2Ys6e1bF9IckQmZUlaRksyoqS0yt9RsS++2MWRTkpPF2YxZXCuX0tmahc/JtpLacqtMbsnUJhlrqKucpMpubaOpCaeihqpJakVwOeQuU5thm6pq4rKRNPlu2jbC0RqWpDI"),
            (FilterType::Lanczos3, HashAlg::Mean, 8, "395/fP//0fo"),
            (FilterType::Lanczos3, HashAlg::Mean, 16, "N//95fXz/Pbvsr9dsF+lt/6+2W7zXH57cWvD29H739k"),
            (FilterType::Lanczos3, HashAlg::Mean, 32, "L7vKzfeXE+zZ5728M7tT3hubh/RRnh672Pt8/9baNi5+3BX9eu4SA/fNKxv/T9WhmIr9gYHf7r+VDSzuM5r5CXyqpMvmN+Se8sdq4clreDsDEvFTZp65p/2/pjlQMaelALdmbJcejgn3sa4G1ah/+xHxB2lHN9Lf7Wvb+936R/k"),
            (FilterType::Lanczos3, HashAlg::Mean, 64, "n4zrvWzCn+v/tY7HjLjxYH+3PsfN/6i9Y+t95zsC2/TPw2/cdofZh8PsPJ1mf7B7ldtS79oxjiOdjbzXH4G448Or3uUnJcFuHSbGyukMGmYHRrlNPnWnzwRr+uLmA87NAHOyz+CL7ffZdo/9/H1PG1qz3eMUL38SOjMJenKO+YyuGpHzmyH1v7hb0vZ563d30jPebkHD6bGb/7z1DAEeBQZeoqTsn84Re6fvMTOcSVFG5WoZ09vnbz+1HfYbZQJcUMXxuGPwBISS502v6b8HxsDIbrd/vGmTAwV5cdL278d7wtnK9YrIaCn3bAPLiflqn23MQ+7tZgkbD9HlE+9GoPA4qJzhXc/4dOv2WmzEX3J5uN2XMe3eRw+xPz/UbLjnDGZvdWycM30F7t/Axx/APHvbSD6gCd+d5vDH/N/fW5anQAgPBfue2xsg7AMjVwszfA62fMNMa4Do/DnJqZ8pzvO3P4942oPL9f/q1Hzg50F5p2DbP0/7iwM1BwtvbBuoCUC75ny88pwZUGyGnFDSP7pDrESw2O4Gr0vaJ81BYkR72gPWfPR5ADIyZez2Jom7Qnrk5rXZX+5tI1iGNDTP+xGjwf7+FZE6AxgD7TeWYzqRgROBTHPuKx5x2Z9NQWbhEgzHDG//Tl/n8sp51rJvuNT1j6c/cOP8semMq3C+ifc"),
            (FilterType::Lanczos3, HashAlg::Median, 8, "395/fP//0fo"),
            (FilterType::Lanczos3, HashAlg::Median, 16, "E+X05TXj/PbnML8EsFolNn482U4xHH5rMSvBS8BjW8k"),
            (FilterType::Lanczos3, HashAlg::Median, 32, "L7PKzNWXE+iZ5zW8M7pT2huLB/QRjhy70Lp439baNC5+0BTteu4CArcNKQvfT9WhmIrtgYHf7j+VDSzuM5q5CXwgpMvGN+Se8sdqYcloeDsDEvFTZp65pf2/phlQMacFALdmbJcajAl1sYYE1Kh/+xHxB2lGM1CJ6WvLY9zaR+A"),
            (FilterType::Lanczos3, HashAlg::Median, 64, "H4ypnWzAnuv/sY7FjLhxYHc3PsfN9oC9Y+t95zsC2/TPg2/cdoPZh8PsPI1mf7B7FYtS79gxjiOdjbzXH4Go48Or3uUnJcFuHSbGyOgMGmYHRrlNPnWnzwQr2uLmA87NAHOyz+AL7ffJdo/9/H1PG1qz3eMQL38SOjMJenKO+YyuGpHzGiH1v7hb0vZ56Xd30jNeZkHDybGb/px1DAAOAQZaoqTsj84Qe6ftMTOUSVFG5SgZ09vnbT+1HfIaZQBcQMTxuGPgBISS502v6b8DxMDILrc7vGmTAwVxYdK2b8d7wtmK9YrIaCn3bAPJifhqn2zMQ+bpZgkTD9HlE+9CoPAYiJzhXc/odOv2WmzEX2J5sNWXMe3eRw+wPD9UbLjnDGZvYWyYM20F7t/Axx7ALCvbSDqgCd+dpuDHvN9fW5aHQAgNBfse2xsgrAMjVwszPA62bMNMa4Do/DnJqZ8pzvO3P4d4WoND5f/K1Hzg50FZo2DbP097iwM1BwtvbBuoCUC75ny88pwZUEyGnFDSP7pDrECw2OwGL0vaJ81BYkR72gNWfPQ5ADIyRez2Bok7QnrkprXZX+5tI1iGNDTP+xGjwf7+FZE6AxgD7TeWYzqRgROBTHPqKx5x2Z9NQSbhEgzHDG//Dl/n8op5VrJvuMT1jqc/IML8semMq3C+iec"),
            (FilterType::Lanczos3, HashAlg::DoubleGradient, 8, "GVUCgCI"),
            (FilterType::Lanczos3, HashAlg::DoubleGradient, 16, "ysdFolEyak6KEoqUgeRMlimZ"),
            (FilterType::Lanczos3, HashAlg::DoubleGradient, 32, "iKCKNproJpJRkpZSjU6aK7OaRiVsRpUKpy2cKeRJbCmlzVoTjJSJpJWlJMFSVUOEjWmrplCtVTKloyLWxERFSVOrwqg"),
            (FilterType::Lanczos3, HashAlg::DoubleGradient, 64, "kEjqTsrZWmxksZSOzNpqS83NkPZIU0WpLFkuySlJEiOpaoIkLVXCURlGqQlopbSsSrJWuETNppDSQoaqSM2sbB67lOkjjdbKuVg1lVhlLSlkvDubWcncWRPLprROrZKMqpixJnJTIy5IS+MkulyXMmrXosmKWlZlq6lIzXStbSlmyXFsWCdOU8xmGivlpjGn6oVpYitFZMqkSzRmcUEhZHNPZ+lqJqNUaVUTYVGlMimKMVVpZFY5sidRq4WipGx2pNim1q3MOIzNUtZcRBpp1Jt2YdW0WpYrc+eKFmZSqswUzIsgyBU5QjDTXHpms4lkajSrMLIyRCmiFWutmSSmTawlls2ZpLqs"),
            (FilterType::Lanczos3, HashAlg::VertGradient, 8, "EpoUkWQUKZk"),
            (FilterType::Lanczos3, HashAlg::VertGradient, 16, "WpOslJmklakgxVKVhemtInqsRT3VIiSBxlZFTFOrQqk"),
            (FilterType::Lanczos3, HashAlg::VertGradient, 32, "WCdOU8xmEivlpjGn6oVp4itFdMqkSzR2cUUhZGNOZ+1oJqNUaVU3qZGlMilOMVVrZVS7kjKtahzihKZWrNg2nMnG2kxEEuNU2xxh1bJytmsz7Z4mY9KqxDTcimlKVZliONUcWjazjSZqNKsQsjJEKbIRaa2ZJKdNrCWWzZmkuqw"),
            (FilterType::Lanczos3, HashAlg::VertGradient, 64, "wpJVWiZRybGRcjZtZpkmG2ijKG6btO0qSLtFWg5n1WphfVFoIlsVzVPVvZhhNJS+kRSyVOUuUiyZmDGzySynNqlsVWmreuzFp00CUTsSnThSm2U0mqZYW5TmzfYxp0qaszxJtmaPKiuTTTapWqpyrZVabbObpEWslTi1Ercsk3Vuu9jNVsw4W6nVS0Ob1ohWzxRWMpNSItrENjazKA3FrpKq4e4SVq0mVsuepgkrJSeuJZNrMiJrHGys1W12ti3tV6o0M4JNimYzrWoSR8nL7SxaSVPEltlIDFsyze1kNKlc2vVqZTacLaRUi9ZqxilpZSXRapomlSHxjM1SVBrZZuaUsdq2bGZL1+a6dJRSNnnbVg5emfTZOCWabBOZTMhNZDJ6REY4kanEVYlqUxu1UapNiTVVlgiVKYlKrS2mJqk6pmn5VGlslBIta93WSriWmhJKVabqstpZXUkazUxk2jMSG5PUyFWVE7ppZIa02HaaE7NkpVJOTUpsu1NTjVSTxa4yk1vr2qomMU0tWZNqEiifqeWlJVeqbi2Gl2FktJRcOSW1x2hYVVGqKCbNJl0nzY6qNnG3STamxkqbJRihVAqWpSdrEbOMnLqpEsNI85KnzGCpJixF05JWcAo9raFWlp3b0nmUsTDxiDKUDMO67tRKeZULlWRKTsv2xazkVK4"),
            (FilterType::Triangle, HashAlg::Blockhash, 8, "zcYPaHZw0Pg"),
            (FilterType::Triangle, HashAlg::Blockhash, 16, "lbH1ZDXhHHL3ke8AoJrlNl42nU8B3EwXeDpB08Cj2ts"),
            (FilterType::Triangle, HashAlg::Blockhash, 32, "I88CzyWTU+m6o7S8M7xAnDu7J3kRjgep2Kcq29ZaJAYq3RVjeS8ihhdtGEr3ZdWogMjtwSDWzRm1PjjLM/q9DTwiqIvHN2wU44duIdVq+RuDEtDz5jyJq+2fDhFxELfVRLdubZME6lsVMQdngqov85XgD0hFNhlPqAP5Y8z6bfk"),
            (FilterType::Triangle, HashAlg::Blockhash, 64, "H4yrlDSQvVNuFfTwjhlBdjcUHQNPcuq5aspvYys2Q/TMx+/s0C9Ex8KsGl9I77CJlwPW7Fgx1AeFjbX1Fgkq8sOr/uUFJMkvNgVKyvKMkiSbKPlNFmW1yExLPuJ3G8bdA3fqjmAq3ddY8i7s7FyGGxbf3gOQo38eHmGd+FIMoYCOGhGTXSWVtLlY9vYbSUVxVDteLkWaT5Dbrq6EbA56VQZKoizwG8Yguyf3JQXVnVFHtWIZM9Jjb321Vd97IYBYMOSw6ON8QoTTx8yvuf+n4IBMPuMC6OsTEwR7QfSV61cTUtmPZKvt+GC/RQbpnqliB2fFweKl46EKC9T1U9fiJOgYqQzDTc/Isu9W6hbk2WB59o0vcX2VBY+0PidRGHiGD2Zj6rSdZ4kl7tbIX5jAHBpXYJqCScXTouotPNn/CpanYAYNDdsOz5tyaAAit7s7HF6WN4dJa4mb/mlJKdUpnvK0tLfQWIMDl7bOUj0qRwNZrzBJH425Kws1Awh/d1uxGXC75nwffp4wGE+nnhDTOJpQOEy0/O5zrlkaJo1hY2R7WoFWPsB9MHcwRS3xFkmtWG70rr2ZCuwZAkzEPCbf31PDoPb+FJkZGh463TuWYuSw1HKCynNqand6+J2DQCexEIxHBOb7Cl3n+oj5g7AvmsH0x60mdOHOpWDNo9C1FfE"),
            (FilterType::Triangle, HashAlg::Gradient, 8, "ykcBEjMjDoo"),
            (FilterType::Triangle, HashAlg::Gradient, 16, "iKSqNJrwJhJTEpRKiE66oieGRmaURqctnCmgSWwopc0"),
            (FilterType::Triangle, HashAlg::Gradient, 32, "kEnqTurZWmxEkRSOzMkqS8zFkLpIQ0WpLFkuyylJEiepSkolPVGCgZlmpSloqlisRtTumNRC5pjIxoSqWM2UySuzluuxmDaWWWElNXQ0PTtQjRxZE8uMlDaLspyKrLGUctMjLkhT6ySqWNdyaNSkmapa1W2qqEhNdqxlOWbJcWw"),
            (FilterType::Triangle, HashAlg::Gradient, 64, "Y8KkQiZlzWg5WtFSxqhYNZhWk2tmU6qklfWmUQmrSbTg9BRFOaPJ5XFV12WzRZ0IykVad8gVxrLCZMppxqSqJPJUY/CUpGkmwrN1r7QiiibRIaVmrRKz6pIdpXJyreZs7DlJQ3SpZtIlucVWriZnWa1JZlBaswtbhZzkXVnlrMRXrchYzbW11FYsaVMcpRBVKR0pNzTpbJRlV1O2pmVDRaMlGTImxWJcndFVlLnEbFW7WpWESctybYbahorJJbNOqXJUzimtoubNcibTqNqgVnVmp9gM3iTToeI8VGvSJMGM4WhFKopsLJRrolFp7Gwq6rOiajN0Yk2otOyikHVjvhqEVcbQVuesmzVTDTZmTDMWzVLRmDVeZZVYVYtSJrlmpjOxNSaOM0WCMyt8ZVpNBJUtJpdWTc3MUbpiVlJLSdJRNqeFxUmGyy0Xk/KpUam5ByfLNulkKdt0C6zspMqsyynJisIeT7FK2ipVRBqjIU2uWLqlkmUZiYTa2a0id5mtpLPdcwZVWI5MrSazylZbqlUkViKdTmpi0SRFGuVka3QM7elTF3IclQmJMleR0s2qqS0yt9RNSuu2EW1zlpTASYxZVCuT0tmazc3JpBKScqvMatnEMjlyqKucpM7ubSOpCbeihqJZalVwOeSuU5phn6p64rCTNdle2jTCkRiWlDI"),
            (FilterType::Triangle, HashAlg::Mean, 8, "/95//P//8fg"),
            (FilterType::Triangle, HashAlg::Mean, 16, "d+395/Xz/Pbv8r8f8F/lv/6+/f7zfH57cXvB28H739s"),
            (FilterType::Triangle, HashAlg::Mean, 32, "L7vK3/eXM+3557e8M79T3hufB/gRnh670Pt8/9baNC9+3BX9eu4CA/fNOQv/f/WhmMv9gYHf77+THzzuM7q9C3wqpM/mf+S/8sd+ccNr+DsDEvHT5r65t/2/pplwMac9gTdmfJcezgnXsY9Cl6j/+wHxD2lHc9Ld7Wvf+/36Z/k"),
            (FilterType::Triangle, HashAlg::Mean, 64, "n4zvvXzA//v/lQ7FjPjxcHc/PsfN/4i9a+t/5zsC2/THw3/cdgfZh8PuHJ9mf7H7lZsS79oxjiOdjb7HHyG458er3uUnBcluDSfOyOgMmm4HQvhNPnWnzwRj+uLmA87NAHOyz+Cr7//Yco///H/v21Lz3eMQf38SOjOZe3KM+YS+GpHzGiH1/bhb0vZ563d/wjveZkHDa/Gb/7x1DAAOBQ5e46Tsj84Rf6fvMTOcS1VG5e0Z09vnbX+1n7IbZwDcUMXxuGP4BoSS502v+f8HxMDIfrd7uG2TAwB5cdD27887wtnK/YroeAn3bAPpjfhon2/MQ+ft5gkDD9H1E+9GoPAYiJzhXc/49O/20mzE32Z5uM+HMe7eRw+xvz/UbvjnDOZ/fXycM/0F7t/gxz/APGv7SH7gG92f7+DP/M//W5aHQAgPBfue3x8A7AOj1w8zPA6+fcPPb4Do/DnJqZ8vzvO3v4942IPD9f/u3H3g50HZp2DbP0/7iwM1Bwtv7DuoCUA75nz88pwbUGyGnFDSP7tBvEDw2OoGj0veJ8zBY0R72oNGfOQ5AHJyRez2Fgm7U3rk5rfZT+5tI0jGPjbP/xGjwf7+EYEaAxAD7T+WYzqRgROFSHPmKx5w359NQWbhEwzHDO//Tl/n+or9VrBvvPX1j+c/MMP8seGMr3i+ifc"),
            (FilterType::Triangle, HashAlg::Median, 8, "38wPdO52EJg"),
            (FilterType::Triangle, HashAlg::Median, 16, "F+X15fHj/PbuIL8AsB4lNn483U5xHH5rEWvBQ8Bz28k"),
            (FilterType::Triangle, HashAlg::Median, 32, "L7uCzfeXE+jZpze8M7pT3hubB/ARnh660Pp4/9LaNC5+2BT9eu4AAvdNOQv3R9GhiIr9gYHfzruRHTzuM5i9CXwgpIvmd+Se8sdqYMFqeDsDEvFTZp65l/23hhlQMac1ATZGfBcejAnVsYYAkKB/+QHxD2kBc9Id7WvbY9z6R+A"),
            (FilterType::Triangle, HashAlg::Median, 64, "H4zrnEzA/+v/kQ7FjLhxcHc9PsfN/4i9Y+s/5zsC2/THw1+cdgfZh8PuHI8mf7B7lYsS79oxjiOdjbzHHwG44ser3uUnBcFuDSPOyOAMGmYHQrhNPmWnzwQj+uLmA87NAHOyz+Cr7//Ico/9/H/u20Kz3eMQP38SOjOJenKM+YS+GpHjGiH1/bhb0vZx6Vd/wDveZkHDSbGb/7x1DAAOBQ5eo6TsD84Be6fvMSOcS1VG5egZU9vnbH+1n7IbZQBcQMHxsCPwBoSC502P+f8HxMDIfrc7uGmTAwBxcdDy7887gtnK/YroaAH3bAPpjfhoH2/MQ+fp5gEDD9HlE+9GoPAYiJzhXc/o9O/WEmzAX2J4uM2HMezeRw+wPj9UbvjnDGZ/cXycM30F7t9Axh+APCP7SD7gG90f7+DPvE/fC5aHQAgPAfse3x4A7AEj1w8zPA6+bcPJb4Do/DnJqZ8vzvK2P4d42IPD9f+u1H2g40HZp2DbP0/7iwM1Bwtv7BuoCEA75nz88pgbUGyGnFDSP7tBrEDw2OoGj0veB8zBY0R72gNGPMQ5AHJyReT2Bgm6QnrExrfZD+5tI0iGPDTP+xGjgf7+EYEaAwAD7DeWYzqQgBOBSHPiKx5w2Z9NQWbhEwzHDO//Dl/n8op5VrBvuMT1j6c/MML8seGMr3i8gfc"),
            (FilterType::Triangle, HashAlg::DoubleGradient, 8, "iVUagAI"),
            (FilterType::Triangle, HashAlg::DoubleGradient, 16, "ysZFIjUyKg6qEoqQAaBUlAmY"),
            (FilterType::Triangle, HashAlg::DoubleGradient, 32, "iKCKNJrwJpIzMJYSiE6aKrOSRidsRpUKpy2YKeJJbCmlzFqTiJSJpJWFMMFSFUOEjWOrpkCtVTK1oySWxkJESEOrQqU"),
            (FilterType::Triangle, HashAlg::DoubleGradient, 64, "kEnqTqrZWmxEkZSOzdkqS8zNgLpIQ0WpLFkuiylJGiOpagonLVXWcRlUpQloqLSsQvJUuFTN4pjIxoaqWM2tzAq7nOkjjfbKuRA3lVhkLSlkPTmbWcncWRfLspQOqbKNmpixJnLTIy5IS+NkqlyVMmjUpJmqWNVtqqhITXasZTlmyXFsGCdOU8RmGyPlpjGn6oUp5qtFZMqkQzRmYUEhZHNXJ+FrJqNUaVUT4VmlMilKMVUpZFQ5sibRqoWipG4U5tgm1o3cPIzJVsZcxBJr1LtyY9e0cpYrc6eKVCJSrkRUjItiKhW5QjDTGHpms4lkYnCrOLIyRKmyFCstmSSmTa2klt2Ztbqs"),
            (FilterType::Triangle, HashAlg::VertGradient, 8, "AoqEkGQUCZg"),
            (FilterType::Triangle, HashAlg::VertGradient, 16, "WpOIlJ2ElaEwxVMVxeGtIhmuRTy1IqSD1kZFTEOrQqU"),
            (FilterType::Triangle, HashAlg::VertGradient, 32, "WCZOU8RmGyPlpjnn6sVp4itFZMqkQzRycUEhZGNeZ+VoNqN0SVUz4ZGhMylOMVVrZVS5sjalahTihC4WLNgknM3GntxEEuNM2xRh1bJylkMz454uY9KqxDWcj2wKVSlieNUYSjaziWZicKswsnJEKbIQay2ZJKdNrCSWzZmluqw"),
            (FilterType::Triangle, HashAlg::VertGradient, 64, "opJVXiZZ3bGRcj5tppkmG2jjKm6ate0qQKtNWk5m1WphfVVIIgMVzdPUvZhhJJSsmRyyVGUMViyZmBOx6SwmNqlsUWmpfOzlpUwCUTkW3ThSmmUwmi5YW/bkTfYxp0oaMzxJtmeOKiuXTTapSqpyrZUbbbO7LGWtlTi1Eicsn3UmuVzNnti4U6mVS2KblYgSyxBWM5dTY1rWNnarKB2HrpIi4e4WVq1mRsqfhg0nJQauJZNqMiIrHGwoFU1yli1tV6o0M5JNim5zrWISR8nZ7WoaQ1PElllJDFtyzWxENKlM2nlCZTScLaRUi0Ju1ilpZSTRahpmlSH0jM1SVBzZZOfksdq2bmxb1ea6dJRSVnnZFg5WmfRZOSWSTBOZTMhFZDJoRUc8kenERYlKUxu1UapNqT0dli6VKY1OOT2GJpk7pij5VGEslRItS93WS7iSmhtKVabqvNoZTUk71ExkmjMSmYOUyFWXE6v5ZJa02HaaE7Ni4dBOT8pss0NTjVWTxao7k1uriqqkO00tSZNuEiyfLeXlJUeOZi0Gl2FklZRcOSW1x2hYVVUqKCbNJk0nxY6qNmE2STauxgqaJRrhVAqWpSdrEfOcvpqpAsdI89Kn5HCqZqxlUpLWaAo9rKE2l51Sin2UsTDxiTKUHdO65tTKcZUPlWRKTst2xazseK4"),
            (FilterType::CatmullRom, HashAlg::Blockhash, 8, "zcYPaHZw0Pg"),
            (FilterType::CatmullRom, HashAlg::Blockhash, 16, "lbH1ZDXhHHL3ke8AoJrlNl42nU8B3EwXeDpB08Cj2ts"),
            (FilterType::CatmullRom, HashAlg::Blockhash, 32, "I88CzyWTU+m6o7S8M7xAnDu7J3kRjgep2Kcq29ZaJAYq3RVjeS8ihhdtGEr3ZdWogMjtwSDWzRm1PjjLM/q9DTwiqIvHN2wU44duIdVq+RuDEtDz5jyJq+2fDhFxELfVRLdubZME6lsVMQdngqov85XgD0hFNhlPqAP5Y8z6bfk"),
            (FilterType::CatmullRom, HashAlg::Blockhash, 64, "H4yrlDSQvVNuFfTwjhlBdjcUHQNPcuq5aspvYys2Q/TMx+/s0C9Ex8KsGl9I77CJlwPW7Fgx1AeFjbX1Fgkq8sOr/uUFJMkvNgVKyvKMkiSbKPlNFmW1yExLPuJ3G8bdA3fqjmAq3ddY8i7s7FyGGxbf3gOQo38eHmGd+FIMoYCOGhGTXSWVtLlY9vYbSUVxVDteLkWaT5Dbrq6EbA56VQZKoizwG8Yguyf3JQXVnVFHtWIZM9Jjb321Vd97IYBYMOSw6ON8QoTTx8yvuf+n4IBMPuMC6OsTEwR7QfSV61cTUtmPZKvt+GC/RQbpnqliB2fFweKl46EKC9T1U9fiJOgYqQzDTc/Isu9W6hbk2WB59o0vcX2VBY+0PidRGHiGD2Zj6rSdZ4kl7tbIX5jAHBpXYJqCScXTouotPNn/CpanYAYNDdsOz5tyaAAit7s7HF6WN4dJa4mb/mlJKdUpnvK0tLfQWIMDl7bOUj0qRwNZrzBJH425Kws1Awh/d1uxGXC75nwffp4wGE+nnhDTOJpQOEy0/O5zrlkaJo1hY2R7WoFWPsB9MHcwRS3xFkmtWG70rr2ZCuwZAkzEPCbf31PDoPb+FJkZGh463TuWYuSw1HKCynNqand6+J2DQCexEIxHBOb7Cl3n+oj5g7AvmsH0x60mdOHOpWDNo9C1FfE"),
            (FilterType::CatmullRom, HashAlg::Gradient, 8, "ykchEjEiCoo"),
            (FilterType::CatmullRom, HashAlg::Gradient, 16, "iKCqNJr4JhJSEpRKikq6oiWcRmecTqMtnCmgSWwppe0"),
            (FilterType::CatmullRom, HashAlg::Gradient, 32, "kEjqTsrZWmxEsZSOjdlqS8zFkLJoQ0WpLlkuyylJEqerSkJlLVWKw9lkpQloqlCkTtRumNRC5pjKxqQqWM0c7QuzluuzmHaWWWElNWQ0PStQjVxZE8uMlGaLsp2KrJG2ctMjLkhJqyy6WNdyaNUkiepa122qqkhNdK1lOWbJcWw"),
            (FilterType::CatmullRom, HashAlg::Gradient, 64, "Y8akQiZlzWm5WtFSxqhZNZhak2tmU6qslfWmUAmrybbi9BRFOaPN5XFVl22yRZ1IykVaV0idxrLC5spoxoyoJPBUY/CUtGkmwrN1q7QqiiaRIYVmrRaz6pIVpXJyreJs7DlJQ3Sp5NYkudZWriZnWalJZFBaswtbhZykHVnnrMRXrdhYzbWVlFYsaVMcpVJVKR0pNXXJbJxlV9OypmVDRYMlGTImxeJcndFUlLnEbFW7WpWFScpybYbahhrJJbNOqXZUTjmtovTNcibXqNqgVnVmp9gM3CTToeIcFWvSJMGM4WhFKopsLpRrolVpbGwqarLiarN0Yk2o1OyimHVisl6FVcbQRsesmzVTLTZmTDMWz0LRmDXeZZVYVYtaJrlmJjO1NSbOM02CMyt8ZVpNJJUtJpXWTM3MUdpiVlpJSdNRNqeF1UnGy20Tk/qpUam5liVLNmlkKZl2m6yspNqsyynJisIaTbFKWipVRhqjIU2uWLqlkWUZi6Ta2a0id5mtJLPdcwZV2oxMrSazylZbqlUlViKZTiJy0WRNGuVka2Qs7elTF1IclQmZMleR0s2qqS0yt9RtS++2MWVzlrXFWYxZVCuT0tmazc7JtpLacqtMasnEIjlqqKucpMpubaOpCbeihqpZakVwOeQuU5thn6pq4rCTNNlO2jTC0RiWlDI"),
            (FilterType::CatmullRom, HashAlg::Mean, 8, "/95ffP//8fo"),
            (FilterType::CatmullRom, HashAlg::Mean, 16, "N+395fXz/Pbv8r8d8F/lv/6+3W7zXH57cWvD28H739s"),
            (FilterType::CatmullRom, HashAlg::Mean, 32, "L7vKz/eXE+3Z57e8M79T3hubB/QRnh672Pt8/9baNC9+3BX9eu4SA/fNORv/f9WhmIr9gYHfz7+VHzzuM5q9CXxqpMvmf+S+8sdqYclreDsDEvHT5p65t/2/pplQMac1AbdmfJcejgn3sa5C1ah/+xHxD2lHd9Lf7Wvb+936Z/k"),
            (FilterType::CatmullRom, HashAlg::Mean, 64, "H4zrnWzCv/v/tY7FjLhxcHc3PsfN/4i9a+t/5zsC2/TPw3/cdofZh8PuHJ9mf7F7lZsS79oxjiOdjbzXH6G448er3uUnJcFuHSbOyOhMGmYHRrhNPnWnzwRr+uLmA87NAHeyz+Cr7ffYdo/9/H/v21Kz3eMQf38SOjOJenKM+YSuGpHzGiH1vbhb0vZ563d/1jPeZlHD6bGb/7x1DAAeBQZeo6Tsj84Re6fvMTOcSVVG5WgZ09vnbT+1H7YbZQBcUMXxuGPwBoSS502v+f8HxsDIfrd/uG2TAwRxcdD278d7wtnK/YrIeCn3bAPJjfhqn2/MQ+7t5gkLD9H1E+9GoPAYiJzhXc/49O/22mzEX3J5sM2HMezeRS+xPj/UbvjnDGZ/dXycN30F7t/Axx/APGvbSD7gCd2f7+DP/M/fW5anQAgPBfue3xsg7AMj1wszPA62fcNMb4Do/DnJqZ8pzvO3P4942IPD9f/u1Hzg50HZp2DbP0/7iwM1Bwtv7BuoCUC75nz88pwbUGyGnFDSP7tDrESw2O5Gr0veZ83BY0R72gNWfOQ5AHIyZez2Fom7Qnrk5rfZX+5tI1iGPDbP+xGjwf7+FYEaCxgD7TeWYz6RgROBSHPqKx5w2Z9NQWbhEgzHDO//Tl/n+op51rBvuNT1j6c/MML8seGMq3C+ifc"),
            (FilterType::CatmullRom, HashAlg::Median, 8, "n9wPdO52EJg"),
            (FilterType::CatmullRom, HashAlg::Median, 16, "E+X15TXj/PbnIL8EsBolNl482U5xHH5rESvBS8BjW8k"),
            (FilterType::CatmullRom, HashAlg::Median, 32, "L7OKzdeXE+iZpzW8M7hT3huLB/ARnh670Pt439LaNC5+2BT9eu4CAvdNKQv/V9WhmIr9gYHfzj+RDSzuM5q5CXwgpMvGN+Se8sdqYcFoeDsDEvFTZp65t/23hhlQMac1ALdGbJcajAl1sYYAkKh/+xHxD2lGM9IN6Wvbc9z6R+A"),
            (FilterType::CatmullRom, HashAlg::Median, 64, "H4yrnWzAn+v/sQ7FjLhxYHc1PsfN9oi9Y+t95zsC2/THw1+cdAfZh8PsHI8mf7B7lYsS79gxjiOdjbzXH4G448er3uUnBcFuHSZGyOgMGmYHQrhNPnWnzwQj2uLmA8bNAHOiz+Cr7ffIco/t/FzOG1Kz3eMQL38SOjOJenKM+YSuGpHzGiH1vbhb0vZ56Vd30jNeZkHDSbGb/rx1DAAOBQZeoqTsj84Re6fvMTOcSVVG5WgZ09tnbT+1HbIbZQBcQMXxuCPwBoSS502P6f8HxMDILrc7uGmTAwBxcdC278c7wtmKdYrIaCHXbAPJifhqn27MQ+bp5gkDD9HlE+9GoPAYiJzhXc/otO/2UmzEX2J5sM2HMezeRQ+xPD9UbvjnDGZ/dXycM30F7t9Axx7APCvbSD6gCd2d5uDHvM9fS5aHQAgNBfse3xsA7AMj1wszPA62fMNIb4Do/DnJqZ8pzvKzP4942IND9f/K1Hyg50FZo2DbP0+5iwM1BwtvbBuoCEC75ny88pgZUGyGnFDSP7pDrECw2OoGj0veJ81BYkR72gNGfOQ5ADIyRezyBgm7QnrEprfZD+5tI0iGPDTP+xGjwf7+FYEaAxgD7TeWYzqQgBOBSHPqKx5w2Z9NQSbhEgzHBO//Dl/n8op5VrBvuNT1h6c/MML8seGMq3C8iec"),
            (FilterType::CatmullRom, HashAlg::DoubleGradient, 8, "CVUSgCI"),
            (FilterType::CatmullRom, HashAlg::DoubleGradient, 16, "ysdFolUyKg6qEoqUgaRMlAmR"),
            (FilterType::CatmullRom, HashAlg::DoubleGradient, 32, "iKiKNpr4JpIxsJISjE6aKrOaRiVMRpQKpy2cKeBJbCmtzFqTjJSZpJWFNMFSVUOUjWOrpkitVTK1oySWxEJFTEOrQqg"),
            (FilterType::CatmullRom, HashAlg::DoubleGradient, 64, "kEjqTqrZWmxEsZSOzdgqS8zNkDJIU0WpLFkuySlJEiOpagonLVXWURlGqQlopLysUrJGuETNppDIRoaqWM2lbAq7nOkjjdbKuRAllVhlLSlkPTmbGcncWTfLopROrbKNqpixJnJTIy5IS+MkulzXcmjXoImqWtdlq6hIzXStZTlmyXFsWCdOU8xmGivlpjGn6oVpYitFZMqESzRmcUEhZDNfZ+loJqNUaVUT4VmlMikKMVVpZFY5sibRqoWipG4WZtim1q3cPIzLVtZcRBpr1Rt7Y1e0UpYrc6eKViZSqsxVzItgShU5QjjXWHpms41kYnSrOLIyRKmyFSttmSSmTa1lls2ZpLqs"),
            (FilterType::CatmullRom, HashAlg::VertGradient, 8, "AoqUymQUKZk"),
            (FilterType::CatmullRom, HashAlg::VertGradient, 16, "WpOslImklaEwxVMVheGtIhqsRTnVIiST1lZFSUOrQqk"),
            (FilterType::CatmullRom, HashAlg::VertGradient, 32, "WCdOU8RmEivlpjGn6sVp4itFdMqkSzR2cUUhZGNeZ+VoJqNUSVUzoZGlMylOMVRrZVS5kjalahTihKZWLNg0nMnGnsxEEuNM2xxh1bJytksz4Z4ua9KqxDWcimxKVZliONVYWjazjWZiMKswsjJEKbIRay2ZJKdNrWWWzZmkuqw"),
            (FilterType::CatmullRom, HashAlg::VertGradient, 64, "4pJVXiZZzbGVcjZtZpkmO2ijKm6btO0qRKtNWk5m1WphfVVoMlsVzVfUvZhhJJSskRSiVOUMUiyZmDOz6SgmNqlsVWmpeszlp00CUTkS3ThSm2U0mi5YU9TmzfYxp0oaMzxJtmaOKiuXTTapSqpyrZVbbbO7rEWslTi1Eqcs23VmudzNztg4W6mVS2KblohWzzRWM5tTYlrWNjarKB2FrpIi4e4WVq1mVsqehg0rJS+uJZNrMiJrHGyqVU1yti3tV6o0M5JNimZzrWoSR8nZ7WoaQVPElllIDFsyzW1sNKlM2nVKZTScLaRUi8Zq1ClpZSXVahpmlSG0jM1SVBrZZOa0sdq2bG5L1ea6dBRSNnnZFg5WmfRZOSWabBPZTMhNZDJqREc8kanERYlKUxu1UapNqT1Vlq61KY1OOS2mJpk6pij5VGlslRIta93WSriWmhJKVabqvNpZTUkb1Uxk2jMSG5PUyVOXE6vpZJa02HaaE7NmpdJOT0pss0NTjVWTxaoyk1ur2qgkM00tSZNqEiifLeWlJVeqZi0Ol2FklZRcOSW1x+hYVVWqKCbNJk0nxY6qNmG3STY+xgqaJRrhVAqWpScrEfOcnLqpEsdI89KnzHCoZqxl2pLWZAo9raF2l53Tgn2UsTDxiTKUDNO67tRKUZUPlWRKTst2xazkWK4"),
            (FilterType::Nearest, HashAlg::Blockhash, 8, "zcYPaHZw0Pg"),
            (FilterType::Nearest, HashAlg::Blockhash, 16, "lbH1ZDXhHHL3ke8AoJrlNl42nU8B3EwXeDpB08Cj2ts"),
            (FilterType::Nearest, HashAlg::Blockhash, 32, "I88CzyWTU+m6o7S8M7xAnDu7J3kRjgep2Kcq29ZaJAYq3RVjeS8ihhdtGEr3ZdWogMjtwSDWzRm1PjjLM/q9DTwiqIvHN2wU44duIdVq+RuDEtDz5jyJq+2fDhFxELfVRLdubZME6lsVMQdngqov85XgD0hFNhlPqAP5Y8z6bfk"),
            (FilterType::Nearest, HashAlg::Blockhash, 64, "H4yrlDSQvVNuFfTwjhlBdjcUHQNPcuq5aspvYys2Q/TMx+/s0C9Ex8KsGl9I77CJlwPW7Fgx1AeFjbX1Fgkq8sOr/uUFJMkvNgVKyvKMkiSbKPlNFmW1yExLPuJ3G8bdA3fqjmAq3ddY8i7s7FyGGxbf3gOQo38eHmGd+FIMoYCOGhGTXSWVtLlY9vYbSUVxVDteLkWaT5Dbrq6EbA56VQZKoizwG8Yguyf3JQXVnVFHtWIZM9Jjb321Vd97IYBYMOSw6ON8QoTTx8yvuf+n4IBMPuMC6OsTEwR7QfSV61cTUtmPZKvt+GC/RQbpnqliB2fFweKl46EKC9T1U9fiJOgYqQzDTc/Isu9W6hbk2WB59o0vcX2VBY+0PidRGHiGD2Zj6rSdZ4kl7tbIX5jAHBpXYJqCScXTouotPNn/CpanYAYNDdsOz5tyaAAit7s7HF6WN4dJa4mb/mlJKdUpnvK0tLfQWIMDl7bOUj0qRwNZrzBJH425Kws1Awh/d1uxGXC75nwffp4wGE+nnhDTOJpQOEy0/O5zrlkaJo1hY2R7WoFWPsB9MHcwRS3xFkmtWG70rr2ZCuwZAkzEPCbf31PDoPb+FJkZGh463TuWYuSw1HKCynNqand6+J2DQCexEIxHBOb7Cl3n+oj5g7AvmsH0x60mdOHOpWDNo9C1FfE"),
            (FilterType::Nearest, HashAlg::Gradient, 8, "xiRGUnUpVZk"),
            (FilterType::Nearest, HashAlg::Gradient, 16, "tGiWidqojTTGCtDRCk0rk6cya1KhFvV6VVWjrqq22vo"),
            (FilterType::Nearest, HashAlg::Gradient, 32, "FGpyubXKCqWFb1UW5hNLm5llWOpr1YYs6JQmKSqtM6MqVNOJUtGKta+02ioqq2YrZlXalFqsVtWcnvBKSi7dtMxW0WqSmTKrTZMSNbNJKmmo7hhT1qrq0naqu6zJraRcSxuVq1vbqqTTiFRNUUSdlq2rlWpYrbrIsnKVStUppLg"),
            (FilterType::Nearest, HashAlg::Gradient, 64, "cmOlKuUl1SZWoslWZqsT1nNXZ2JrdMnsULWQU4oqTaWRkkXVSbKpJC0Vp3Apay3WTZmSDlpVwqZVckqt10qsZrLWw1Z1bVvKlBItq6Ss8yVUmyQvicqoq5EcrXJGLeesrKpUW9UMtmU1MZU2qiS0yTkXlfXWuwtRpV4GjZSkMdVhUdkVrTayLlGnamc9tancYzyqenGkULxFWWqbaiytmXMXKeJySytYndN6jrmlSIszsVRV0ZNmTZfcyoVKNLJqbfReSiuZNndNUyvNq+I2VVZni2o2STlVqjILqlXpYRRskkplyewqLddKdVoqZq0+JjtWKat00myqrlqzmU4ts71GTbPsYM0M2dUoTbWibNWWzkRUWRV1pVZJVUlVuSolpjSpKLoMt20iRepy815VzbStkZUhSUsldJUqNApblpJF1a1L00nmtCml1mZ9daVpR23LzGFINWoqTSbrVJuG9CWVqmprJtV0u6pN1nKaay0rY6qlh1Zbs8oW2aeSM5kvlLuYVLSJcswapYaVTLCxoUqlVWurWErOSaRRi6twS1k1bYljM5vZipwtKlWqeN2CKSV1tyxV57a0WFFaxriuTWh61W5rNVtdSVTbVnKnIqrSbFqt4ynT0hu2bZZrXdFMMeWjxaWZJVVWWpwsU9IjWSriorSxI3VS0rSZlVWyyrE"),
            (FilterType::Nearest, HashAlg::Mean, 8, "t4VUBIk+9zI"),
            (FilterType::Nearest, HashAlg::Mean, 16, "ToXa9i68DVUhVsvrqUM/q8XMn043DopUDhGMy5lFCPs"),
            (FilterType::Nearest, HashAlg::Mean, 32, "L6gnPaPBP+V5vsb2n+oMuxnso8q1CZZvWV8+6yHrcqS0ARAeiCpot7tMOmHzktMl6+1QkePLDdKP0F1cgpEyAXQhbuqXP9onspnPPskyDkN+FpXceEfJ1pTJbKJGOmRXfcEjrH1JuqoE5WnUBwZCn8Bj5OWzwZKJOwm/Sn2SMqk"),
            (FilterType::Nearest, HashAlg::Mean, 64, "T4MZmWDSlWRVyxZSiskwFNU5Fgex24jsPgIHSBmuSb3mQD9axvWvLNL0wzG1nWnUl/M3Tx9LjqQXAallL7G87/QCbu35kFPY3WJpzCDcxifLQvYWMBYgqoHlXNxCVY+pYSU3rT6i5kV4dMe54+WkyViX/cyHFn9TcmqZ5+YKYZeayheqCCWmPoB/GkaptIv4BfhpKVXU0LEz/+wtpdAoEzVqo9z4zmoYHkW9QhTnW56O0/XNe9pmXV030LeL5TBK8ZHgFPNwfuTY4zNrofsk1WnK7adM3HvBC4JxUEfF4xW/YtuGpZdqb983tolhHblwHBVBkd5Iw8wrOREls/cPorAkyqNxyI05tN+fsCzAeIXEYUXA8bcFhSqRNV6MMgpl5iUycW5XJm0cYdcoy91QHWYSw/67NN9nf9XiuJF/9hMFVSJDyV7GsJXoL8Po5YXrZsyact+p9c5A5GUruJuPhECTj6Ta0cX11lY9zH9gYz07H5hTYS9T4spzo9HJRDvsBsfK33iR5pheYUzV4jChpzvBtKnR8ciIhMtOHeeh2xNAyoJyu+/YgMaQ2WAREZ0Ca+2RJlLoDuZI7is+IQcuGUdX0r7v0RIRsMVZ+ow85qMS47znCHP30nz6njcYRP9IeDL1NLm+f8XAf8s43JVnUVkajD2WoMVWLxxHClS+G6M"),
            (FilterType::Nearest, HashAlg::Median, 8, "t4VUBIk+93I"),
            (FilterType::Nearest, HashAlg::Median, 16, "ToXa9i68DVUhVsvrqUM/q8XMn043DopUDhGMy5lFCPs"),
            (FilterType::Nearest, HashAlg::Median, 32, "L6gnPaPBP+V5vsb2n+oMuxnso8q1CZZvWV8+6yHrcqS0ARAeiCpot7tMOmHzktMl6+1QkePLDdKP0F1cgpEyAXQhbuqXP9onspnPPskyDkN+FpXceEfJ1pTJbKJGOmRXfcEjrH1JuqoE5WnUBwZCn8Bj5OWzwZKJOwm/Sn2SMqk"),
            (FilterType::Nearest, HashAlg::Median, 64, "T4MZmWDSlWRVyxZSiskwFNU5Fgex24jsPgIHSBmuSb3mQD9axvWvLNL0wzG1nWnUl/M3Tx9LjqQXAallL7G87/QCbu35kFPY3WJpzCDcxifLQvYWMBYgqoHlXNxCVY+pYSU3rT6i5kV4dMe54+WkyViX/cyHFn9TcmqZ5+YKYZeayheqCCWmPoB/GkaptIv4BfhpKVXU0LEz/+wtpdAoEzVqo9z4zmoYHkW9QhTnW56O0/XNe9pmXV030LeL5TBK8ZHgFPNwfuTY4zNrofsk1WnK7adM3HvBC4JxUEfF4xW/YtuGpZdqb983tolhHblwHBVBkd5Iw8wrOREls/cPorAkyqNxyI05tN+fsCzAeIXEYUXA8bcFhSqRNV6MMgpl5iUycW5XJm0cYdcoy91QHWYSw/67NN9nf9XiuJF/9hMFVSJDyV7GsJXoL8Po5YXrZsyact+p9c5A5GUruJuPhECTj6Ta0cX11lY9zH9gYz07H5hTYS9T4spzo9HJRDvsBsfK33iR5pheYUzV4jChpzvBtKnR8ciIhMtOHeeh2xNAyoJyu+/YgMaQ2WAREZ0Ca+2RJlLoDuZI7is+IQcuGUdX0r7v0RIRsMVZ+ow85qMS47znCHP30nz6njcYRP9IeDL1NLm+f8XAf8s43JVnUVkajD2WoMVWLxxHClS+G6M"),
            (FilterType::Nearest, HashAlg::DoubleGradient, 8, "tb9/VXo"),
            (FilterType::Nearest, HashAlg::DoubleGradient, 16, "vGZJtWq5QlXvKFatNapWlKm2"),
            (FilterType::Nearest, HashAlg::DoubleGradient, 32, "VPem9RZNt5FJzJRu2F6rR+pUbVeoKddJalKVUZMkuYza+rKqDBFpplOnaalqtklTrkysJmVSVItQKVtXtczViluJVMw"),
            (FilterType::Nearest, HashAlg::DoubleGradient, 64, "nqrVRlrFTMttVSXdqzEqUaWOxqpmdFsrlNPKqSznGJMUb2p2RllTkro2rSnKq3U5D9KUPVlJo7yqRnaimQhVkxtj3Upq56RI8lJOzVRmq6q1savado3WWtaxnJQ1pmSJLNqF4iXVCHtISZRdc1gZNhrVlCytq5VqWK26yLJylUrVKaS4qXSZamNRTVVFtxlF6oyX1XNEtCrhSiSuYapKVNGZVmaFY69WtdWoiSSFulJpulRJ6NRakitJusVWUipV05G0SnWteYlTVWxUlhRlNYo3UV41mmt1WKmqV0O7rbWhNFq5LJMtWjWndalVscRVVrmyYjerYmpXQarrXVe2x5TK0VNpmcOy"),
            (FilterType::Nearest, HashAlg::VertGradient, 8, "ylSVq6vaSlo"),
            (FilterType::Nearest, HashAlg::VertGradient, 16, "ShRCoioRTbN2admylRR6G13ZR+Ohs2sr+9ZR6VplVMw"),
            (FilterType::Nearest, HashAlg::VertGradient, 32, "xbbWdaRS9SnFiirTplSlbkmjpCLpy3bqppCY1cqaTpWq1uoaW9Uq02ujWk2yrVVz7syqlUqkVUpuS2O17towqsXYtXVVKa2q2SW7TKUqS0c1kxqtmtGl1UlKbBpQmaIVWVqarCpRWWp1yjoLkspEY1dBqutdV7bHlMrRU2mZw7I"),
            (FilterType::Nearest, HashAlg::VertGradient, 64, "kCp1ViszRVFFbUnLvJIktU3WJGqGtamtSiZ1bqRictgdjVRNa56iU7VSLSqK1FWbpXWSZbU4uimdqVeX3a0qsqdqUVIWVUk1tSSDkzRSiWVYKrY2NXpluu5UiXZbdc3qLVU5yWzuqK3VKhqrLrZapNVZ5cGpa9smtKkyM6adxQqUkVWVltE6uildpnq51o2po1Ohc2ySzk9VqTbbtVSrajNVaUqSWiXbs0KVxhVtlZSKpbKqcrarmQxiltVYUlV1Nko0zSpZy2QylXmWk2TRzEu7RG+mUmtVTNsczW5uxblV6WzKvE3ZSuZyqpvZtDZLcolUEpOiOVPVuKrS1G3V1QpLuiql7JaYFJMqLdXSWk3qUqdUc2xIu2e1zEcpRVmrFhWuyia9VKuUSeaSXMmI1cCqda1sSUu1pN2YlFuDilmmKiup2tWNtFqxke1UW9mWslq6KoTX3orJTWKrtSRVm6jWltVWhDOVSYgsJ0UVWlbSlpWqSbNWDatOrUnydVU5pJZqkVGqKs0gOe0Yp1NpqqqddL0gSWU+a628rIlklJyU2aI1y1i6xdRbaTNGVNMS5c6IvpM1RUeqkWpaZYo0Rg0VmSFTpMqaloxM0lbNKlOk5LRrZS9yVlSXb5emTsWqjJmSjcpgzTVTrbRdt41KslbbVNVo405cqmY0zqJKVpc"),
        ];
        let start_time = Instant::now();
        for (filter, alg, size, hash) in data {
            let current_hash = HasherConfig::new()
                .hash_alg(*alg)
                .hash_size(*size, *size)
                .resize_filter(*filter)
                .to_hasher()
                .hash_image(&image_buffer)
                .to_base64();

            expected_hashes.push((*filter, *alg, *size, (*hash).to_string(), current_hash));
        }
        println!("Time: {:?}", start_time.elapsed());

        // Helper to regenerate the expected hashes
        // for (filter, alg, size, _expected, current) in expected_hashes.iter() {
        //     println!("(FilterType::{filter:?}, HashAlg::{alg:?}, {size}, \"{current}\"),");
        // }

        let diff_hashes: Vec<_> = expected_hashes
            .into_iter()
            .filter(|(_, _, _, expected, current)| expected != current)
            .collect();

        if !diff_hashes.is_empty() {
            let diff_number = diff_hashes.len();
            let mut diff_str = String::new();
            for (filter, alg, size, expected, current) in diff_hashes {
                let expected_bytes = base64::engine::general_purpose::STANDARD_NO_PAD
                    .decode(&expected)
                    .expect("Invalid base64");
                let current_bytes = base64::engine::general_purpose::STANDARD_NO_PAD
                    .decode(&current)
                    .expect("Invalid base64");

                let distance = if expected_bytes.len() != current_bytes.len() {
                    -9999
                } else {
                    hamming_bitwise_fast(&expected_bytes, &current_bytes) as i32
                };

                diff_str.push_str(&format!(
                    "{filter:?} {alg:?} {size}x{size} with diff {distance}: expected {expected}, got {current} - \n"
                ));
            }
            panic!("{diff_number} hashes did not match:\n{diff_str}");
        }
    }
}
