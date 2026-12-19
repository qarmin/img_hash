# Comparisons

Versions are the newest stable release at the time of writing (crates.io, PyPI). "us" is image_hasher 4.0.0.

### img_hash 3.2.0

The crate image_hasher was forked from; last release May 2021. Same API and algorithms.

| Feature | us | img_hash |
|---|---|---|
| Algorithms: mean, median, gradient, vertical gradient, double gradient, Blockhash | yes | yes |
| Preprocessing: DCT (pHash), difference of Gaussians | yes | yes |
| Configurable hash size, resize filter, base64 encoding, Hamming distance | yes | yes |
| Current `image` crate | yes, 0.25 | no, an old release of `image` |
| Alternative image backend | yes, `unstable_imagia` feature | no |
| Faster resizing (`fast_image_resize`) | partial, feature `fast_resize_unstable`, hashes differ slightly | no |
| Command line tool | partial, `hash_image` test tool (imagia only) | no |
| Maintained | yes | no |

### blockhash 1.0.0

| Feature | us | blockhash |
|---|---|---|
| Blockhash algorithm | yes | yes, only this one |
| Hash sizes | yes, any width and height | partial, 16, 64, 144 and 256 bits |
| Other algorithms (mean, gradient, pHash) | yes | no |
| Integer-only arithmetic, no rounding differences | no | yes |
| Image types other than `image` | yes, `imagia::Image` | yes, trait for any image type |

### imghash 2.0.0

| Feature | us | imghash |
|---|---|---|
| Average (mean) hash | yes | yes |
| Median hash | yes | yes |
| Difference (gradient) hash | yes | yes |
| Perceptual hash (DCT) | yes, `preproc_dct` | yes |
| Blockhash, vertical and double gradient | yes | no |
| Hash from a file path | partial, the caller opens the image | yes |
| Encoding | yes, base64 | yes, hexadecimal, decodable |
| Compatible with the Python ImageHash | no | yes, documented |
| Custom hashers | partial, own `Image` backend | yes |

### ImageHash 4.3.2 (Python)

| Feature | us | ImageHash |
|---|---|---|
| Average, perceptual, difference hash | yes | yes |
| Wavelet hash | no | yes |
| HSV color hash | no | yes |
| Crop-resistant hash | no | yes |
| Blockhash | yes | no |
| Adjustable hash size | yes | yes |
| Hamming distance | yes, `dist` | yes, `a - b` |
| Speed | yes, native code with optional `fast_image_resize` | partial, NumPy and Pillow |
| Hashes comparable with ours | no | no, different resize and DCT implementations |
