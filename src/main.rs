use hmac_sha256::HMAC;
use image::codecs::jpeg::JpegEncoder;
use image::{ImageBuffer, Rgb, RgbImage};
use serde::Serialize;
use std::env;
use std::f32::consts::{FRAC_1_SQRT_2, PI};
use std::fs::{self, File};
use std::path::Path;
use std::process;

const MAGIC: &[u8; 4] = b"MSV4";
const VERSION: &str = "4.1-rust";
const DEFAULT_SIGNATURE: &str = "© IRFAN";

const BLOCK: usize = 8;
const MAX_SIGN_BYTES: usize = 12;
const AUTH_BYTES: usize = 8;
const DEFAULT_STRENGTH: f32 = 4.0;
const DEV_KEY: &str = "CHANGE-ME-use-a-private-random-key";

const PACKET_BYTES: usize = 4 + 1 + MAX_SIGN_BYTES + AUTH_BYTES;
const PACKET_BITS: usize = PACKET_BYTES * 8;
const NORMALIZED_SIZE: usize = 512;
const NORMALIZED_BLOCKS_PER_SIDE: usize = NORMALIZED_SIZE / BLOCK;
const WATERMARK_COEFFS: [(usize, usize); 4] = [(3, 3), (4, 4), (3, 4), (4, 3)];

#[derive(Serialize)]
struct EmbedResult {
    version: String,
    signature: String,
    output: String,
    tile_size: [usize; 2],
    independent_tiles: usize,
    minimum_region_pixels: usize,
    strength: f32,
}

#[derive(Serialize)]
struct VerifiedRegion {
    mode: String,
    scale: f32,
    region_xy: [i32; 2],
    region_size: [usize; 2],
    signature: String,
    confidence: f32,
}

#[derive(Serialize)]
struct VerifyResult {
    status: String,
    authenticated: bool,
    signatures: Vec<String>,
    verified_regions: Vec<VerifiedRegion>,
    regions_verified: usize,
    message: String,
}

#[derive(Serialize)]
struct ErrorResponse {
    status: String,
    message: String,
}

fn resolve_key(cli_key: Option<&str>) -> Result<Vec<u8>, String> {
    let raw_str = if let Some(k) = cli_key {
        k.to_string()
    } else if let Ok(k) = env::var("MICRO_SIGNATURE_KEY") {
        k
    } else {
        eprintln!("[WARNING] Using development key. Set MICRO_SIGNATURE_KEY or --key.");
        DEV_KEY.to_string()
    };
    let bytes = raw_str.into_bytes();
    if bytes.len() < 16 {
        return Err("Key must be at least 16 UTF-8 bytes.".to_string());
    }
    Ok(bytes)
}

fn build_packet(signature: &str, key: &[u8]) -> Result<[u8; PACKET_BYTES], String> {
    let raw = signature.as_bytes();
    if raw.is_empty() || raw.len() > MAX_SIGN_BYTES {
        return Err(format!(
            "Signature must be 1–{} UTF-8 bytes.",
            MAX_SIGN_BYTES
        ));
    }
    let mut body = Vec::with_capacity(5 + raw.len());
    body.extend_from_slice(MAGIC);
    body.push(raw.len() as u8);
    body.extend_from_slice(raw);

    let full_mac = HMAC::mac(&body, key);
    let mut packet = [0u8; PACKET_BYTES];
    let body_end = body.len();
    packet[..body_end].copy_from_slice(&body);
    packet[body_end..body_end + AUTH_BYTES].copy_from_slice(&full_mac[..AUTH_BYTES]);
    Ok(packet)
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn dct_matrix_8() -> [[f32; BLOCK]; BLOCK] {
    let mut c = [[0.0f32; BLOCK]; BLOCK];
    let n = BLOCK as f32;
    let scale = (2.0 / n).sqrt();
    for u in 0..BLOCK {
        let alpha = if u == 0 { FRAC_1_SQRT_2 } else { 1.0 };
        for x in 0..BLOCK {
            c[u][x] = scale * alpha * (((2 * x + 1) as f32 * u as f32 * PI) / (2.0 * n)).cos();
        }
    }
    c
}

fn dct2_8x8(block: &[[f32; BLOCK]; BLOCK], c: &[[f32; BLOCK]; BLOCK]) -> [[f32; BLOCK]; BLOCK] {
    let mut temp = [[0.0f32; BLOCK]; BLOCK];
    for i in 0..BLOCK {
        for j in 0..BLOCK {
            let mut sum = 0.0;
            for k in 0..BLOCK {
                sum += c[i][k] * block[k][j];
            }
            temp[i][j] = sum;
        }
    }
    let mut out = [[0.0f32; BLOCK]; BLOCK];
    for i in 0..BLOCK {
        for j in 0..BLOCK {
            let mut sum = 0.0;
            for k in 0..BLOCK {
                sum += temp[i][k] * c[j][k];
            }
            out[i][j] = sum;
        }
    }
    out
}

fn idct2_8x8(coeffs: &[[f32; BLOCK]; BLOCK], c: &[[f32; BLOCK]; BLOCK]) -> [[f32; BLOCK]; BLOCK] {
    let mut temp = [[0.0f32; BLOCK]; BLOCK];
    for i in 0..BLOCK {
        for j in 0..BLOCK {
            let mut sum = 0.0;
            for k in 0..BLOCK {
                sum += c[k][i] * coeffs[k][j];
            }
            temp[i][j] = sum;
        }
    }
    let mut out = [[0.0f32; BLOCK]; BLOCK];
    for i in 0..BLOCK {
        for j in 0..BLOCK {
            let mut sum = 0.0;
            for k in 0..BLOCK {
                sum += temp[i][k] * c[k][j];
            }
            out[i][j] = sum;
        }
    }
    out
}

fn rgb_to_y(r: f32, g: f32, b: f32) -> f32 {
    0.299 * r + 0.587 * g + 0.114 * b
}

fn rgb_to_ycrcb_planes(img: &RgbImage) -> (usize, usize, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (w, h) = img.dimensions();
    let (wu, hu) = (w as usize, h as usize);
    let len = wu * hu;
    let mut y_plane = vec![0.0f32; len];
    let mut cr_plane = vec![0.0f32; len];
    let mut cb_plane = vec![0.0f32; len];

    for (idx, p) in img.pixels().enumerate() {
        let r = p[0] as f32;
        let g = p[1] as f32;
        let b = p[2] as f32;
        let y = rgb_to_y(r, g, b);
        let cr = ((r - y) * 0.713 + 128.0).clamp(0.0, 255.0);
        let cb = ((b - y) * 0.564 + 128.0).clamp(0.0, 255.0);
        y_plane[idx] = y;
        cr_plane[idx] = cr;
        cb_plane[idx] = cb;
    }
    (wu, hu, y_plane, cr_plane, cb_plane)
}

fn ycrcb_planes_to_rgb(
    w: usize,
    h: usize,
    y_plane: &[f32],
    cr_plane: &[f32],
    cb_plane: &[f32],
) -> RgbImage {
    let mut out = ImageBuffer::new(w as u32, h as u32);
    for y_idx in 0..h {
        for x_idx in 0..w {
            let i = y_idx * w + x_idx;
            let y = y_plane[i];
            let cr = cr_plane[i] - 128.0;
            let cb = cb_plane[i] - 128.0;
            let r = (y + 1.403 * cr).round().clamp(0.0, 255.0) as u8;
            let g = (y - 0.714 * cr - 0.344 * cb).round().clamp(0.0, 255.0) as u8;
            let b = (y + 1.773 * cb).round().clamp(0.0, 255.0) as u8;
            out.put_pixel(x_idx as u32, y_idx as u32, Rgb([r, g, b]));
        }
    }
    out
}

fn save_image(img: &RgbImage, output_path: &str) -> Result<(), String> {
    let extension = Path::new(output_path)
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if extension == "jpg" || extension == "jpeg" {
        let file = File::create(output_path)
            .map_err(|e| format!("Could not write {}: {e}", output_path))?;
        JpegEncoder::new_with_quality(file, 95)
            .encode_image(img)
            .map_err(|e| format!("Could not write {}: {e}", output_path))?;
        Ok(())
    } else {
        img.save(output_path)
            .map_err(|e| format!("Could not write {}: {e}", output_path))
    }
}

fn pack_bits_msb(bits: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity((bits.len() + 7) / 8);
    for chunk in bits.chunks(8) {
        let mut byte = 0u8;
        for (i, &bit) in chunk.iter().enumerate() {
            if bit != 0 {
                byte |= 1 << (7 - i);
            }
        }
        out.push(byte);
    }
    out
}

fn unpack_bits_msb(bytes: &[u8]) -> Vec<u8> {
    let mut bits = Vec::with_capacity(bytes.len() * 8);
    for &b in bytes {
        for shift in (0..8).rev() {
            bits.push((b >> shift) & 1);
        }
    }
    bits
}

fn normalized_rgb(img: &RgbImage) -> RgbImage {
    image::imageops::resize(
        img,
        NORMALIZED_SIZE as u32,
        NORMALIZED_SIZE as u32,
        image::imageops::FilterType::Lanczos3,
    )
}

#[allow(dead_code)]
fn grayscale_f32(img: &RgbImage, width: u32, height: u32) -> Vec<f32> {
    let resized =
        image::imageops::resize(img, width, height, image::imageops::FilterType::Lanczos3);
    resized
        .pixels()
        .map(|p| 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32)
        .collect()
}

#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Point {
    x: f32,
    y: f32,
}

#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Affine {
    a: f32,
    b: f32,
    c: f32,
    d: f32,
    e: f32,
    f: f32,
}

#[allow(dead_code)]
fn harris_points(gray: &[f32], width: usize, height: usize) -> Vec<Point> {
    let mut response = vec![0.0f32; width * height];
    let mut max_response = 0.0f32;

    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let idx = y * width + x;
            let mut sum_xx = 0.0f32;
            let mut sum_yy = 0.0f32;
            let mut sum_xy = 0.0f32;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let nx = (x as isize + dx) as usize;
                    let ny = (y as isize + dy) as usize;
                    let left_x = nx.saturating_sub(1);
                    let right_x = (nx + 1).min(width - 1);
                    let top_y = ny.saturating_sub(1);
                    let bottom_y = (ny + 1).min(height - 1);
                    let nix = (gray[ny * width + right_x] - gray[ny * width + left_x]) * 0.5;
                    let niy = (gray[bottom_y * width + nx] - gray[top_y * width + nx]) * 0.5;
                    sum_xx += nix * nix;
                    sum_yy += niy * niy;
                    sum_xy += nix * niy;
                }
            }
            let determinant = sum_xx * sum_yy - sum_xy * sum_xy;
            let trace = sum_xx + sum_yy;
            let value = determinant - 0.04 * trace * trace;
            response[idx] = value;
            max_response = max_response.max(value);
        }
    }

    let threshold = max_response * 0.01;
    let mut candidates = Vec::new();
    for y in 8..height - 8 {
        for x in 8..width - 8 {
            let idx = y * width + x;
            let value = response[idx];
            if value <= threshold {
                continue;
            }
            let mut local_max = true;
            for dy in -4isize..=4 {
                for dx in -4isize..=4 {
                    let nx = (x as isize + dx) as usize;
                    let ny = (y as isize + dy) as usize;
                    if response[ny * width + nx] > value {
                        local_max = false;
                        break;
                    }
                }
                if !local_max {
                    break;
                }
            }
            if local_max {
                candidates.push((
                    value,
                    Point {
                        x: x as f32,
                        y: y as f32,
                    },
                ));
            }
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    candidates
        .into_iter()
        .take(600)
        .map(|(_, point)| point)
        .collect()
}

#[allow(dead_code)]
fn patch_descriptor(gray: &[f32], width: usize, height: usize, point: Point) -> Vec<f32> {
    const RADIUS: usize = 7;
    let mut descriptor = Vec::with_capacity(225);
    let cx = point.x.round() as isize;
    let cy = point.y.round() as isize;
    let radius = RADIUS as isize;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            let x = (cx + dx).clamp(0, width as isize - 1) as usize;
            let y = (cy + dy).clamp(0, height as isize - 1) as usize;
            descriptor.push(gray[y * width + x]);
        }
    }
    let mean = descriptor.iter().sum::<f32>() / descriptor.len() as f32;
    let mut norm = 0.0f32;
    for value in &mut descriptor {
        *value -= mean;
        norm += *value * *value;
    }
    if norm > f32::EPSILON {
        let factor = 1.0 / norm.sqrt();
        for value in &mut descriptor {
            *value *= factor;
        }
    }
    descriptor
}

#[allow(dead_code)]
fn solve_affine(points_a: &[Point; 3], points_b: &[Point; 3]) -> Option<Affine> {
    let matrix = [
        [points_a[0].x, points_a[0].y, 1.0],
        [points_a[1].x, points_a[1].y, 1.0],
        [points_a[2].x, points_a[2].y, 1.0],
    ];
    let determinant = matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0]);
    if determinant.abs() < 1e-6 {
        return None;
    }
    let inverse = [
        [
            (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1]) / determinant,
            (matrix[0][2] * matrix[2][1] - matrix[0][1] * matrix[2][2]) / determinant,
            (matrix[0][1] * matrix[1][2] - matrix[0][2] * matrix[1][1]) / determinant,
        ],
        [
            (matrix[1][2] * matrix[2][0] - matrix[1][0] * matrix[2][2]) / determinant,
            (matrix[0][0] * matrix[2][2] - matrix[0][2] * matrix[2][0]) / determinant,
            (matrix[0][2] * matrix[1][0] - matrix[0][0] * matrix[1][2]) / determinant,
        ],
        [
            (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0]) / determinant,
            (matrix[0][1] * matrix[2][0] - matrix[0][0] * matrix[2][1]) / determinant,
            (matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]) / determinant,
        ],
    ];
    let mut x = [0.0f32; 3];
    let mut y = [0.0f32; 3];
    for row in 0..3 {
        x[row] = inverse[row][0] * points_b[0].x
            + inverse[row][1] * points_b[1].x
            + inverse[row][2] * points_b[2].x;
        y[row] = inverse[row][0] * points_b[0].y
            + inverse[row][1] * points_b[1].y
            + inverse[row][2] * points_b[2].y;
    }
    Some(Affine {
        a: x[0],
        b: x[1],
        c: x[2],
        d: y[0],
        e: y[1],
        f: y[2],
    })
}

#[allow(dead_code)]
fn estimate_affine(
    screenshot_points: &[Point],
    reference_points: &[Point],
    screenshot_descriptors: &[Vec<f32>],
    reference_descriptors: &[Vec<f32>],
) -> Option<Affine> {
    let mut matches = Vec::new();
    for (shot_index, shot_descriptor) in screenshot_descriptors.iter().enumerate() {
        let mut nearest = (f32::INFINITY, usize::MAX);
        let mut second = f32::INFINITY;
        for (reference_index, reference_descriptor) in reference_descriptors.iter().enumerate() {
            let distance = shot_descriptor
                .iter()
                .zip(reference_descriptor)
                .map(|(left, right)| (left - right) * (left - right))
                .sum::<f32>();
            if distance < nearest.0 {
                second = nearest.0;
                nearest = (distance, reference_index);
            } else if distance < second {
                second = distance;
            }
        }
        if nearest.0 < 0.78 * 0.78 * second {
            matches.push((shot_index, nearest.1));
        }
    }
    if matches.len() < 3 {
        return None;
    }

    let mut state = 0x91e10da5u32;
    let mut best_affine = None;
    let mut best_inliers = 0usize;
    for _ in 0..1000 {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let first = state as usize % matches.len();
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let second = state as usize % matches.len();
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let third = state as usize % matches.len();
        if first == second || first == third || second == third {
            continue;
        }
        let points_a = [
            screenshot_points[matches[first].0],
            screenshot_points[matches[second].0],
            screenshot_points[matches[third].0],
        ];
        let points_b = [
            reference_points[matches[first].1],
            reference_points[matches[second].1],
            reference_points[matches[third].1],
        ];
        let Some(affine) = solve_affine(&points_a, &points_b) else {
            continue;
        };
        let mut inliers = 0usize;
        for &(shot_index, reference_index) in &matches {
            let source = screenshot_points[shot_index];
            let predicted = Point {
                x: affine.a * source.x + affine.b * source.y + affine.c,
                y: affine.d * source.x + affine.e * source.y + affine.f,
            };
            let target = reference_points[reference_index];
            let error =
                ((predicted.x - target.x).powi(2) + (predicted.y - target.y).powi(2)).sqrt();
            if error < 3.0 {
                inliers += 1;
            }
        }
        if inliers > best_inliers {
            best_inliers = inliers;
            best_affine = Some(affine);
        }
    }
    best_affine
}

#[allow(dead_code)]
fn register_reference(reference: &RgbImage, screenshot: &RgbImage) -> RgbImage {
    const WORK_WIDTH: u32 = 1024;
    let (reference_width, reference_height) = reference.dimensions();
    let (screenshot_width, screenshot_height) = screenshot.dimensions();
    let reference_work_height =
        ((reference_height as f32) * WORK_WIDTH as f32 / reference_width as f32).round() as u32;
    let screenshot_work_height =
        ((screenshot_height as f32) * WORK_WIDTH as f32 / screenshot_width as f32).round() as u32;
    let reference_work = image::imageops::resize(
        reference,
        WORK_WIDTH,
        reference_work_height,
        image::imageops::FilterType::Lanczos3,
    );
    let screenshot_work = image::imageops::resize(
        screenshot,
        WORK_WIDTH,
        screenshot_work_height,
        image::imageops::FilterType::Lanczos3,
    );
    let reference_gray = grayscale_f32(&reference_work, WORK_WIDTH, reference_work_height);
    let screenshot_gray = grayscale_f32(&screenshot_work, WORK_WIDTH, screenshot_work_height);
    let reference_points = harris_points(
        &reference_gray,
        WORK_WIDTH as usize,
        reference_work_height as usize,
    );
    let screenshot_points = harris_points(
        &screenshot_gray,
        WORK_WIDTH as usize,
        screenshot_work_height as usize,
    );
    let reference_descriptors = reference_points
        .iter()
        .map(|&point| {
            patch_descriptor(
                &reference_gray,
                WORK_WIDTH as usize,
                reference_work_height as usize,
                point,
            )
        })
        .collect::<Vec<_>>();
    let screenshot_descriptors = screenshot_points
        .iter()
        .map(|&point| {
            patch_descriptor(
                &screenshot_gray,
                WORK_WIDTH as usize,
                screenshot_work_height as usize,
                point,
            )
        })
        .collect::<Vec<_>>();
    let affine = estimate_affine(
        &screenshot_points,
        &reference_points,
        &screenshot_descriptors,
        &reference_descriptors,
    )
    .unwrap_or(Affine {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 0.0,
        e: 1.0,
        f: 0.0,
    });

    let mut registered =
        ImageBuffer::from_pixel(WORK_WIDTH, reference_work_height, Rgb([0u8, 0u8, 0u8]));
    for y in 0..reference_work_height {
        for x in 0..WORK_WIDTH {
            let source_x = affine.a * x as f32 + affine.b * y as f32 + affine.c;
            let source_y = affine.d * x as f32 + affine.e * y as f32 + affine.f;
            if source_x < 0.0
                || source_y < 0.0
                || source_x >= screenshot_work.width() as f32 - 1.0
                || source_y >= screenshot_work.height() as f32 - 1.0
            {
                continue;
            }
            let x0 = source_x.floor() as u32;
            let y0 = source_y.floor() as u32;
            let x_fraction = source_x - x0 as f32;
            let y_fraction = source_y - y0 as f32;
            let p00 = screenshot_work.get_pixel(x0, y0);
            let p10 = screenshot_work.get_pixel(x0 + 1, y0);
            let p01 = screenshot_work.get_pixel(x0, y0 + 1);
            let p11 = screenshot_work.get_pixel(x0 + 1, y0 + 1);
            let mut pixel = Rgb([0u8; 3]);
            for channel in 0..3 {
                let top =
                    p00[channel] as f32 * (1.0 - x_fraction) + p10[channel] as f32 * x_fraction;
                let bottom =
                    p01[channel] as f32 * (1.0 - x_fraction) + p11[channel] as f32 * x_fraction;
                pixel[channel] = (top * (1.0 - y_fraction) + bottom * y_fraction).round() as u8;
            }
            registered.put_pixel(x, y, pixel);
        }
    }
    registered
}

fn register_reference_with_opencv(
    reference_path: &str,
    screenshot_path: &str,
) -> Result<RgbImage, String> {
    let token = process::id();
    let temp_dir = env::temp_dir();
    let script_path = temp_dir.join(format!("micro_signature_register_{token}.py"));
    let output_path = temp_dir.join(format!("micro_signature_registered_{token}.png"));
    fs::write(&script_path, include_str!("../register_capture.py"))
        .map_err(|e| format!("Cannot create registration helper: {e}"))?;

    let result = process::Command::new("python")
        .arg(&script_path)
        .arg(reference_path)
        .arg(screenshot_path)
        .arg(&output_path)
        .output();

    let _ = fs::remove_file(&script_path);
    let output = match result {
        Ok(output) => output,
        Err(e) => {
            let _ = fs::remove_file(&output_path);
            return Err(format!(
                "Cannot run Python/OpenCV registration. Install Python with opencv-python: {e}"
            ));
        }
    };
    if !output.status.success() {
        let _ = fs::remove_file(&output_path);
        return Err(format!(
            "Reference registration failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }

    let registered = image::open(&output_path)
        .map_err(|e| format!("Cannot read registered capture: {e}"))?
        .to_rgb8();
    let _ = fs::remove_file(&output_path);
    Ok(registered)
}

fn carrier_for_block(block_index: usize) -> f32 {
    let mut state = 0x9e3779b9u32;
    for _ in 0..=block_index {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    }
    if state & 1 == 0 {
        -1.0
    } else {
        1.0
    }
}

fn embed_global_packet(
    y_plane: &mut [f32],
    packet_bits: &[u8],
    c: &[[f32; BLOCK]; BLOCK],
    strength: f32,
) {
    for by in 0..NORMALIZED_BLOCKS_PER_SIDE {
        for bx in 0..NORMALIZED_BLOCKS_PER_SIDE {
            let block_index = by * NORMALIZED_BLOCKS_PER_SIDE + bx;
            let bit_index = block_index % PACKET_BITS;
            let bit_sign = if packet_bits[bit_index] == 0 {
                -1.0
            } else {
                1.0
            };
            let mut patch = [[0.0f32; BLOCK]; BLOCK];
            for dy in 0..BLOCK {
                let row_offset = (by * BLOCK + dy) * NORMALIZED_SIZE + bx * BLOCK;
                for dx in 0..BLOCK {
                    patch[dy][dx] = y_plane[row_offset + dx];
                }
            }

            let mut d = dct2_8x8(&patch, c);
            for &(u, v) in &WATERMARK_COEFFS {
                d[u][v] += carrier_for_block(block_index) * bit_sign * strength;
            }
            let recon = idct2_8x8(&d, c);
            for dy in 0..BLOCK {
                let row_offset = (by * BLOCK + dy) * NORMALIZED_SIZE + bx * BLOCK;
                for dx in 0..BLOCK {
                    y_plane[row_offset + dx] = recon[dy][dx];
                }
            }
        }
    }
}

fn decode_global_packet(y_plane: &[f32], c: &[[f32; BLOCK]; BLOCK]) -> (Vec<u8>, f32) {
    let mut correlations = [0.0f32; PACKET_BITS];
    let mut counts = [0u32; PACKET_BITS];

    for by in 0..NORMALIZED_BLOCKS_PER_SIDE {
        for bx in 0..NORMALIZED_BLOCKS_PER_SIDE {
            let block_index = by * NORMALIZED_BLOCKS_PER_SIDE + bx;
            let bit_index = block_index % PACKET_BITS;
            let mut patch = [[0.0f32; BLOCK]; BLOCK];
            for dy in 0..BLOCK {
                let row_offset = (by * BLOCK + dy) * NORMALIZED_SIZE + bx * BLOCK;
                for dx in 0..BLOCK {
                    patch[dy][dx] = y_plane[row_offset + dx];
                }
            }
            let d = dct2_8x8(&patch, c);
            for &(u, v) in &WATERMARK_COEFFS {
                correlations[bit_index] += d[u][v] * carrier_for_block(block_index);
            }
            counts[bit_index] += 1;
        }
    }

    let mut bits = Vec::with_capacity(PACKET_BITS);
    let mut confidence_sum = 0.0f32;
    for (index, correlation) in correlations.iter().enumerate() {
        let average = *correlation / counts[index] as f32;
        bits.push(if average > 0.0 { 1 } else { 0 });
        confidence_sum += average.abs();
    }
    let confidence =
        (confidence_sum / (PACKET_BITS * WATERMARK_COEFFS.len()) as f32 / DEFAULT_STRENGTH)
            .clamp(0.0, 1.0);
    (bits, confidence)
}

fn authenticate_packet(bits: &[u8], key: &[u8]) -> Option<String> {
    let packet = pack_bits_msb(bits);
    if packet.len() < 5 || &packet[..4] != MAGIC {
        return None;
    }

    let n = packet[4] as usize;
    if n == 0 || n > MAX_SIGN_BYTES {
        return None;
    }

    let body_end = 5 + n;
    let tag_end = body_end + AUTH_BYTES;
    if packet.len() < tag_end {
        return None;
    }

    let body = &packet[..body_end];
    let tag = &packet[body_end..tag_end];
    let expected_full = HMAC::mac(body, key);
    if constant_time_eq(tag, &expected_full[..AUTH_BYTES]) {
        return String::from_utf8(packet[5..body_end].to_vec()).ok();
    }

    let mut corrected = bits.to_vec();
    for index in 0..corrected.len() {
        corrected[index] ^= 1;
        let packet = pack_bits_msb(&corrected);
        let body = &packet[..body_end];
        let tag = &packet[body_end..tag_end];
        let expected_full = HMAC::mac(body, key);
        if constant_time_eq(tag, &expected_full[..AUTH_BYTES]) {
            return String::from_utf8(packet[5..body_end].to_vec()).ok();
        }
        corrected[index] ^= 1;
    }

    for first in 0..corrected.len() {
        corrected[first] ^= 1;
        for second in (first + 1)..corrected.len() {
            corrected[second] ^= 1;
            let packet = pack_bits_msb(&corrected);
            let body = &packet[..body_end];
            let tag = &packet[body_end..tag_end];
            let expected_full = HMAC::mac(body, key);
            if constant_time_eq(tag, &expected_full[..AUTH_BYTES]) {
                return String::from_utf8(packet[5..body_end].to_vec()).ok();
            }
            corrected[second] ^= 1;
        }
        corrected[first] ^= 1;
    }

    for first in 0..corrected.len() {
        corrected[first] ^= 1;
        for second in (first + 1)..corrected.len() {
            corrected[second] ^= 1;
            for third in (second + 1)..corrected.len() {
                corrected[third] ^= 1;
                let packet = pack_bits_msb(&corrected);
                let body = &packet[..body_end];
                let tag = &packet[body_end..tag_end];
                let expected_full = HMAC::mac(body, key);
                if constant_time_eq(tag, &expected_full[..AUTH_BYTES]) {
                    return String::from_utf8(packet[5..body_end].to_vec()).ok();
                }
                corrected[third] ^= 1;
            }
            corrected[second] ^= 1;
        }
        corrected[first] ^= 1;
    }

    None
}

fn embed_image(
    input_path: &str,
    output_path: &str,
    signature: &str,
    strength: f32,
    cli_key: Option<&str>,
) -> Result<EmbedResult, String> {
    if !strength.is_finite() || strength <= 0.0 {
        return Err("Strength must be positive and finite.".to_string());
    }
    let secret = resolve_key(cli_key)?;
    let dyn_img = image::open(input_path).map_err(|e| format!("Cannot read image: {e}"))?;
    let rgb = dyn_img.to_rgb8();
    let (w, h) = rgb.dimensions();

    let packet = build_packet(signature, &secret)?;
    let packet_bits = unpack_bits_msb(&packet);
    let normalized = normalized_rgb(&rgb);
    let (_, _, mut y_plane, cr_plane, cb_plane) = rgb_to_ycrcb_planes(&normalized);
    let c = dct_matrix_8();
    embed_global_packet(&mut y_plane, &packet_bits, &c, strength);
    let normalized_rgb_out = ycrcb_planes_to_rgb(
        NORMALIZED_SIZE,
        NORMALIZED_SIZE,
        &y_plane,
        &cr_plane,
        &cb_plane,
    );
    let out_rgb = image::imageops::resize(
        &normalized_rgb_out,
        w,
        h,
        image::imageops::FilterType::Lanczos3,
    );
    if let Some(parent) = Path::new(output_path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("Cannot create output dir: {e}"))?;
        }
    }
    save_image(&out_rgb, output_path)?;

    Ok(EmbedResult {
        version: VERSION.to_string(),
        signature: signature.to_string(),
        output: output_path.to_string(),
        tile_size: [NORMALIZED_SIZE, NORMALIZED_SIZE],
        independent_tiles: 1,
        minimum_region_pixels: NORMALIZED_SIZE * NORMALIZED_SIZE,
        strength,
    })
}

fn verify_image(
    image_path: &str,
    cli_key: Option<&str>,
    reference_path: Option<&str>,
) -> Result<VerifyResult, String> {
    let secret = resolve_key(cli_key)?;
    let dyn_img = image::open(image_path).map_err(|e| format!("Cannot read image: {e}"))?;
    let captured_rgb = dyn_img.to_rgb8();
    let rgb = if let Some(reference_path) = reference_path {
        let registered = register_reference_with_opencv(reference_path, image_path)?;
        registered
    } else {
        captured_rgb
    };
    let (base_w, base_h) = rgb.dimensions();
    let normalized = normalized_rgb(&rgb);
    let (_, _, y_plane, _, _) = rgb_to_ycrcb_planes(&normalized);
    let c = dct_matrix_8();
    let (bits, confidence) = decode_global_packet(&y_plane, &c);
    if let Some(signature) = authenticate_packet(&bits, &secret) {
        let found = vec![VerifiedRegion {
            mode: "global_dct".to_string(),
            scale: 1.0,
            region_xy: [0, 0],
            region_size: [base_w as usize, base_h as usize],
            signature: signature.clone(),
            confidence,
        }];
        return Ok(VerifyResult {
            status: "VERIFIED".to_string(),
            authenticated: true,
            signatures: vec![signature],
            verified_regions: found,
            regions_verified: 1,
            message: "A global authenticated V4.1 watermark was found.".to_string(),
        });
    }

    Ok(VerifyResult {
        status: "NOT_VERIFIED".to_string(),
        authenticated: false,
        signatures: Vec::new(),
        verified_regions: Vec::new(),
        regions_verified: 0,
        message: "No authenticated global V4.1 watermark found.".to_string(),
    })
}

fn print_err_and_exit(msg: &str) -> ! {
    let err = ErrorResponse {
        status: "ERROR".to_string(),
        message: msg.to_string(),
    };
    println!("{}", serde_json::to_string_pretty(&err).unwrap());
    process::exit(2);
}

fn parse_arg_value(args: &[String], flag: &str) -> Result<Option<String>, String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag {
            if i + 1 >= args.len() {
                return Err(format!("Missing value after {}", flag));
            }
            return Ok(Some(args[i + 1].clone()));
        }
        if let Some(val) = args[i].strip_prefix(&format!("{}=", flag)) {
            return Ok(Some(val.to_string()));
        }
        i += 1;
    }
    Ok(None)
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_err_and_exit("Usage: micro_signature_v4 embed <in> <out> [--sign ...] [--strength ...] [--key ...] | verify <img> [--key ...] [--reference <original>]");
    }

    match args[0].as_str() {
        "embed" => {
            let pos: Vec<&String> = args[1..].iter().filter(|a| !a.starts_with('-')).collect();
            if pos.len() < 2 {
                print_err_and_exit("embed requires <input> and <output> paths.");
            }
            let sign = parse_arg_value(&args[1..], "--sign")
                .unwrap_or_else(|e| print_err_and_exit(&e))
                .unwrap_or_else(|| DEFAULT_SIGNATURE.to_string());
            let strength: f32 = match parse_arg_value(&args[1..], "--strength") {
                Ok(Some(s)) => s
                    .parse()
                    .unwrap_or_else(|_| print_err_and_exit("Invalid --strength value.")),
                Ok(None) => DEFAULT_STRENGTH,
                Err(e) => print_err_and_exit(&e),
            };
            let key =
                parse_arg_value(&args[1..], "--key").unwrap_or_else(|e| print_err_and_exit(&e));

            match embed_image(pos[0], pos[1], &sign, strength, key.as_deref()) {
                Ok(res) => println!("{}", serde_json::to_string_pretty(&res).unwrap()),
                Err(e) => print_err_and_exit(&e),
            }
        }

        "verify" => {
            let pos: Vec<&String> = args[1..].iter().filter(|a| !a.starts_with('-')).collect();
            if pos.is_empty() {
                print_err_and_exit("verify requires <image> path.");
            }
            let key =
                parse_arg_value(&args[1..], "--key").unwrap_or_else(|e| print_err_and_exit(&e));
            let reference = parse_arg_value(&args[1..], "--reference")
                .unwrap_or_else(|e| print_err_and_exit(&e));

            match verify_image(pos[0], key.as_deref(), reference.as_deref()) {
                Ok(res) => println!("{}", serde_json::to_string_pretty(&res).unwrap()),
                Err(e) => print_err_and_exit(&e),
            }
        }

        other => print_err_and_exit(&format!(
            "Unknown subcommand '{}'. Use 'embed' or 'verify'.",
            other
        )),
    }
}
