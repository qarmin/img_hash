//! The image library used to hold, grayscale, blur and resize images, selected with cargo features.
//!
//! `imgalifier` takes precedence when both backends are enabled, e.g. by `--all-features`.

#[cfg(not(any(feature = "imagers", feature = "imgalifier")))]
compile_error!("enable one image backend feature: `imagers` (default) or `imgalifier`");

#[cfg(feature = "imgalifier")]
mod imgalifier;
#[cfg(feature = "imgalifier")]
pub use self::imgalifier::*;

#[cfg(all(feature = "imagers", not(feature = "imgalifier")))]
mod imagers;
#[cfg(all(feature = "imagers", not(feature = "imgalifier")))]
pub use self::imagers::*;
