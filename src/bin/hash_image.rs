#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::print_stdout)]
#![allow(clippy::print_stderr)]
//! Hash images and print the hex values, or compare two images

use std::env;
use std::fmt::Write;
use std::process::ExitCode;

use image_hasher::{HashAlg, Hasher, HasherConfig, ImageHash};

#[cfg(not(feature = "imagia"))]
fn open_image(path: &str) -> Result<image::DynamicImage, String> {
    image::open(path).map_err(|e| format!("failed to open {path}: {e}"))
}

#[cfg(feature = "imagia")]
fn open_image(path: &str) -> Result<imagia::Image, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("failed to read {path}: {e}"))?;
    imagia::decode(&bytes).map_err(|e| format!("failed to open {path}: {e}"))
}

const USAGE: &str = "\
usage: hash_image [options] <image>...
       hash_image --compare [options] <image> <image>

Prints `<path>: <hash in hex>` for every image, or the Hamming distance of two images with --compare.

options:
  --hash-only        print only the hashes (or only the distance)
  --compare          print the Hamming distance of exactly two images
  --algo <name>      mean, median, gradient, vert-gradient, double-gradient or blockhash (default: gradient)
  --size <N|WxH>     hash size in bits (default: 8x8)
  --dct              preprocess with the Discrete Cosine Transform
  -h, --help         show this help";

struct Options {
    hash_only: bool,
    compare: bool,
    dct: bool,
    algo: HashAlg,
    size: (u32, u32),
    paths: Vec<String>,
}

fn parse_algo(name: &str) -> Result<HashAlg, String> {
    match name {
        "mean" => Ok(HashAlg::Mean),
        "median" => Ok(HashAlg::Median),
        "gradient" => Ok(HashAlg::Gradient),
        "vert-gradient" => Ok(HashAlg::VertGradient),
        "double-gradient" => Ok(HashAlg::DoubleGradient),
        "blockhash" => Ok(HashAlg::Blockhash),
        _ => Err(format!("unknown algorithm `{name}`")),
    }
}

fn parse_size(value: &str) -> Result<(u32, u32), String> {
    let invalid = || format!("invalid size `{value}`, expected N or WxH");
    let parse = |s: &str| s.parse::<u32>().ok().filter(|&n| n > 0).ok_or_else(invalid);
    match value.split_once('x') {
        Some((w, h)) => Ok((parse(w)?, parse(h)?)),
        None => parse(value).map(|n| (n, n)),
    }
}

fn parse_args(args: impl Iterator<Item = String>) -> Result<Option<Options>, String> {
    let mut options = Options {
        hash_only: false,
        compare: false,
        dct: false,
        algo: HashAlg::Gradient,
        size: (8, 8),
        paths: Vec::new(),
    };
    let mut args = args;
    while let Some(arg) = args.next() {
        let (name, inline_value) = match arg.split_once('=') {
            Some((name, value)) if name.starts_with("--") => {
                (name.to_string(), Some(value.to_string()))
            }
            _ => (arg.clone(), None),
        };
        let mut value = |name: &str| {
            inline_value
                .clone()
                .or_else(|| args.next())
                .ok_or_else(|| format!("{name} needs a value"))
        };
        match name.as_str() {
            "-h" | "--help" => return Ok(None),
            "--hash-only" => options.hash_only = true,
            "--compare" => options.compare = true,
            "--dct" => options.dct = true,
            "--algo" => options.algo = parse_algo(&value("--algo")?)?,
            "--size" => options.size = parse_size(&value("--size")?)?,
            _ if name.starts_with('-') => return Err(format!("unknown option `{arg}`")),
            _ => options.paths.push(arg),
        }
    }
    let expected_ok = if options.compare {
        options.paths.len() == 2
    } else {
        !options.paths.is_empty()
    };
    if !expected_ok {
        return Err("wrong number of images".to_string());
    }
    Ok(Some(options))
}

fn hash_path(hasher: &Hasher, path: &str) -> Result<ImageHash, String> {
    Ok(hasher.hash_image(&open_image(path)?))
}

fn to_hex(hash: &ImageHash) -> String {
    hash.as_bytes().iter().fold(String::new(), |mut out, b| {
        let _ = write!(out, "{b:02x}");
        out
    })
}

fn run(options: &Options) -> Result<(), String> {
    let mut config = HasherConfig::new()
        .hash_size(options.size.0, options.size.1)
        .hash_alg(options.algo);
    if options.dct {
        config = config.preproc_dct();
    }
    let hasher = config.to_hasher();

    if options.compare {
        let first = hash_path(&hasher, &options.paths[0])?;
        let second = hash_path(&hasher, &options.paths[1])?;
        let distance = first.dist(&second);
        if options.hash_only {
            println!("{distance}");
        } else {
            println!("{} {}: {distance}", options.paths[0], options.paths[1]);
        }
        return Ok(());
    }

    for path in &options.paths {
        let hash = to_hex(&hash_path(&hasher, path)?);
        if options.hash_only {
            println!("{hash}");
        } else {
            println!("{path}: {hash}");
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let options = match parse_args(env::args().skip(1)) {
        Ok(Some(options)) => options,
        Ok(None) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("error: {e}\n\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    match run(&options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
