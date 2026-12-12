//! The image library used to hold, grayscale, blur and resize images, selected with cargo features.
//!
//! `imagia` takes precedence when both backends are enabled, e.g. by `--all-features`.

#[cfg(not(any(feature = "imagers", feature = "imagia")))]
compile_error!("enable one image backend feature: `imagers` (default) or `imagia`");

#[cfg(feature = "imagia")]
mod imagia;
#[cfg(feature = "imagia")]
pub use self::imagia::*;

#[cfg(all(feature = "imagers", not(feature = "imagia")))]
mod imagers;
#[cfg(all(feature = "imagers", not(feature = "imagia")))]
pub use self::imagers::*;
