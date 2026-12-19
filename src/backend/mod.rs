//! The image library used to hold, grayscale, blur and resize images, selected with cargo features.
//!
//! `unstable_imagia` takes precedence when both backends are enabled, e.g. by `--all-features`.

#[cfg(not(any(feature = "imagers", feature = "unstable_imagia")))]
compile_error!("enable one image backend feature: `imagers` (default) or `unstable_imagia`");

#[cfg(feature = "unstable_imagia")]
mod imagia;
#[cfg(feature = "unstable_imagia")]
pub use self::imagia::*;

#[cfg(all(feature = "imagers", not(feature = "unstable_imagia")))]
mod imagers;
#[cfg(all(feature = "imagers", not(feature = "unstable_imagia")))]
pub use self::imagers::*;
