# Micro Signature Engine (prototype)

A small Python/OpenCV command-line engine:

`input image + optional custom signature -> watermark engine -> output image`

If `--sign` is omitted, the default signature is `© IRFAN`.

## Install

Python 3.9+ recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Embed a signature

```bash
python micro_signature.py embed input.jpg output.png
```

Custom signature:

```bash
python micro_signature.py embed input.jpg output.png --sign "My Studio"
```

Stronger embedding (may be more visible):

```bash
python micro_signature.py embed input.jpg output.jpg --sign "My Studio" --strength 18
```

## Verify / extract

```bash
python micro_signature.py verify output.png
```

## How it works

The engine divides the image luminance channel into 8x8 blocks and encodes a repeated signature packet by changing the relative ordering of two mid-frequency DCT coefficients. It does not draw visible text or a logo over the image. The payload includes a short header and CRC so the verifier can detect many corrupted results.

## Important limitations

- This is an experimental prototype, not a secure or legally conclusive ownership system.
- It is not cryptographically signed. Anyone who knows the algorithm can potentially forge or remove a mark.
- JPEG recompression, resizing, cropping, screenshots, aggressive filters, and editing may damage or destroy the mark.
- It does not guarantee recovery after every transformation.
- For stronger ownership evidence, a production design should add a private-key digital signature, image-specific payloads, synchronization/error-correction, and testing against common editing pipelines.
- Use it only on images you own or have permission to watermark.
