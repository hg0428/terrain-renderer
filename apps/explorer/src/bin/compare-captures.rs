//! Compare two PNG captures and write an amplified visual difference image.
//!
//! Metrics are computed on decoded RGBA8 channel values. They are exact encoded-channel
//! differences, not a perceptual metric such as FLIP. The difference image amplifies absolute
//! RGB channel error by a fixed factor. Alpha-channel error is blended into the difference as
//! magenta so transparent-pixel changes cannot disappear behind an opaque alpha channel.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use image::{Rgba, RgbaImage};
use serde::Serialize;

const USAGE: &str = concat!(
    "compare-captures --photo REFERENCE.png RENDER.png REGIONS.json SHEET.png\n",
    "compare-captures REFERENCE.png RENDER.png DIFF.png [--contact-sheet FILE] [--amplify FACTOR]\n",
    "Compares same-sized PNGs as decoded RGBA8 pixels and prints metrics as JSON on stdout.\n",
    "DIFF.png is black where pixels match. RGB absolute error is amplified by FACTOR (default 8);\n",
    "alpha error is shown as magenta. The optional contact sheet is reference | render | difference.",
);

const REPORT_SCHEMA: &str = "explorer.capture-compare/v1";
const DEFAULT_AMPLIFY: f64 = 8.0;

struct Options {
    reference: PathBuf,
    render: PathBuf,
    diff: PathBuf,
    contact_sheet: Option<PathBuf>,
    amplify: f64,
}

fn parse_args(arguments: &[String]) -> Result<Option<Options>, String> {
    if arguments.iter().any(|arg| arg == "-h" || arg == "--help") {
        println!("{USAGE}");
        return Ok(None);
    }
    if arguments.is_empty() {
        return Err(format!("missing arguments\n{USAGE}"));
    }
    let mut positional = Vec::new();
    let mut contact_sheet = None;
    let mut amplify = DEFAULT_AMPLIFY;
    let mut positional_only = false;
    let mut args = arguments.iter();
    while let Some(arg) = args.next() {
        if positional_only {
            positional.push(PathBuf::from(arg));
            continue;
        }
        match arg.as_str() {
            "--" => positional_only = true,
            "--contact-sheet" => {
                let value = args.next().ok_or("--contact-sheet needs a value")?;
                contact_sheet = Some(PathBuf::from(value));
            }
            "--amplify" => {
                let value = args.next().ok_or("--amplify needs a value")?;
                amplify = value
                    .parse::<f64>()
                    .map_err(|_| "--amplify needs a finite positive number".to_string())?;
                if !amplify.is_finite() || amplify <= 0.0 {
                    return Err("--amplify needs a finite positive number".into());
                }
            }
            _ if arg.starts_with('-') => {
                return Err(format!("unknown option {arg}\n{USAGE}"));
            }
            _ => positional.push(PathBuf::from(arg)),
        }
    }
    if positional.len() != 3 {
        return Err(format!(
            "expected REFERENCE.png RENDER.png DIFF.png, got {} positional arguments\n{USAGE}",
            positional.len()
        ));
    }
    Ok(Some(Options {
        reference: positional[0].clone(),
        render: positional[1].clone(),
        diff: positional[2].clone(),
        contact_sheet,
        amplify,
    }))
}

#[derive(Clone, Serialize)]
struct ImageMetadata {
    path: String,
    width: u32,
    height: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    capture_metadata_path: Option<String>,
}

#[derive(Clone, Copy, Serialize)]
struct ChannelMetrics {
    mean_absolute_error: f64,
    root_mean_square_error: f64,
    max_absolute_error: u8,
}

#[derive(Clone, Serialize)]
struct Metrics {
    width: u32,
    height: u32,
    pixels: u64,
    exact: bool,
    differing_pixels: u64,
    differing_pixel_fraction: f64,
    red: ChannelMetrics,
    green: ChannelMetrics,
    blue: ChannelMetrics,
    alpha: ChannelMetrics,
    rgb_combined: ChannelMetrics,
    rgba_combined: ChannelMetrics,
    rgb_psnr_db: Option<f64>,
}

#[derive(Clone, Serialize)]
struct OutputMetadata {
    diff_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    contact_sheet_path: Option<String>,
    diff_amplification: f64,
    diff_encoding: &'static str,
}

#[derive(Clone, Serialize)]
struct ComparisonReport {
    schema: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    working_directory: Option<String>,
    reference: ImageMetadata,
    render: ImageMetadata,
    metrics: Metrics,
    outputs: OutputMetadata,
}

struct Comparison {
    metrics: Metrics,
    diff: RgbaImage,
}

fn path_text(path: &Path) -> String {
    path.display().to_string()
}

fn load_rgba(path: &Path) -> Result<RgbaImage, String> {
    let image = image::open(path).map_err(|err| format!("Read {}: {err}", path.display()))?;
    let rgba = image.to_rgba8();
    if rgba.width() == 0 || rgba.height() == 0 {
        return Err(format!("{} has zero-sized image data", path.display()));
    }
    Ok(rgba)
}

fn write_png(path: &Path, image: &RgbaImage) -> Result<(), String> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)
            .map_err(|err| format!("Create {}: {err}", parent.display()))?;
    }
    image::save_buffer_with_format(
        path,
        image.as_raw(),
        image.width(),
        image.height(),
        image::ColorType::Rgba8,
        image::ImageFormat::Png,
    )
    .map_err(|err| format!("Write {}: {err}", path.display()))
}

fn amplified_delta(delta: u8, amplify: f64) -> u8 {
    if delta == 0 {
        return 0;
    }
    (f64::from(delta) * amplify).ceil().clamp(1.0, 255.0) as u8
}

fn apply_alpha_error_marker(output: &mut [u8; 4], alpha_delta: u8, amplify: f64) {
    if alpha_delta == 0 {
        return;
    }
    let strength = f64::from(amplified_delta(alpha_delta, amplify)) / 255.0;
    for (channel, output_channel) in output.iter_mut().enumerate().take(3) {
        let magenta = if channel == 1 { 0.0 } else { 255.0 };
        *output_channel =
            (f64::from(*output_channel) * (1.0 - strength) + magenta * strength).round() as u8;
    }
}

fn channel_metrics(sum: u128, sum_squares: u128, max: u8, count: u64) -> ChannelMetrics {
    let count = count as f64;
    let mean = sum as f64 / count;
    let mean_square = sum_squares as f64 / count;
    ChannelMetrics {
        mean_absolute_error: mean,
        root_mean_square_error: mean_square.sqrt(),
        max_absolute_error: max,
    }
}

fn compare_images(
    reference: &RgbaImage,
    render: &RgbaImage,
    amplify: f64,
) -> Result<Comparison, String> {
    let (width, height) = reference.dimensions();
    if reference.dimensions() != render.dimensions() {
        return Err(format!(
            "image dimensions differ: reference is {}×{}, render is {}×{}",
            width,
            height,
            render.width(),
            render.height()
        ));
    }
    if width == 0 || height == 0 {
        return Err("cannot compare zero-sized images".into());
    }
    let pixel_count = u64::from(width) * u64::from(height);
    let mut sums = [0u128; 4];
    let mut sum_squares = [0u128; 4];
    let mut maxima = [0u8; 4];
    let mut differing_pixels = 0u64;
    let mut diff = RgbaImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let a = reference.get_pixel(x, y).0;
            let b = render.get_pixel(x, y).0;
            let mut output = [0, 0, 0, 255];
            let mut different = false;
            let mut deltas = [0u8; 4];
            for channel in 0..4 {
                let delta = (i32::from(a[channel]) - i32::from(b[channel])).unsigned_abs() as u8;
                deltas[channel] = delta;
                sums[channel] += u128::from(delta);
                sum_squares[channel] += u128::from(delta) * u128::from(delta);
                maxima[channel] = maxima[channel].max(delta);
                different |= delta != 0;
            }
            for (output_channel, delta) in output.iter_mut().zip(deltas.iter().take(3)) {
                *output_channel = amplified_delta(*delta, amplify);
            }
            let alpha_delta = deltas[3];
            apply_alpha_error_marker(&mut output, alpha_delta, amplify);
            differing_pixels += if different { 1 } else { 0 };
            diff.put_pixel(x, y, Rgba(output));
        }
    }
    let channel =
        |index| channel_metrics(sums[index], sum_squares[index], maxima[index], pixel_count);
    let rgb_sum = sums[0] + sums[1] + sums[2];
    let rgb_squares = sum_squares[0] + sum_squares[1] + sum_squares[2];
    let rgb_max = maxima[0].max(maxima[1]).max(maxima[2]);
    let rgba_sum = rgb_sum + sums[3];
    let rgba_squares = rgb_squares + sum_squares[3];
    let rgba_max = rgb_max.max(maxima[3]);
    let rgb_combined = channel_metrics(rgb_sum, rgb_squares, rgb_max, pixel_count * 3);
    let rgba_combined = channel_metrics(rgba_sum, rgba_squares, rgba_max, pixel_count * 4);
    let rgb_psnr_db = (rgb_combined.root_mean_square_error > 0.0)
        .then(|| 20.0 * (255.0 / rgb_combined.root_mean_square_error).log10());
    Ok(Comparison {
        metrics: Metrics {
            width,
            height,
            pixels: pixel_count,
            exact: differing_pixels == 0,
            differing_pixels,
            differing_pixel_fraction: differing_pixels as f64 / pixel_count as f64,
            red: channel(0),
            green: channel(1),
            blue: channel(2),
            alpha: channel(3),
            rgb_combined,
            rgba_combined,
            rgb_psnr_db,
        },
        diff,
    })
}

fn blit(destination: &mut RgbaImage, source: &RgbaImage, x_offset: u32) {
    for y in 0..source.height() {
        for x in 0..source.width() {
            destination.put_pixel(x + x_offset, y, *source.get_pixel(x, y));
        }
    }
}

fn contact_sheet(
    reference: &RgbaImage,
    render: &RgbaImage,
    diff: &RgbaImage,
) -> Result<RgbaImage, String> {
    let (width, height) = reference.dimensions();
    if render.dimensions() != reference.dimensions() || diff.dimensions() != reference.dimensions()
    {
        return Err("contact sheet inputs must have identical dimensions".into());
    }
    let sheet_width = width
        .checked_mul(3)
        .and_then(|width| width.checked_add(2))
        .ok_or("contact sheet width overflows u32")?;
    usize::try_from(sheet_width)
        .ok()
        .and_then(|width| {
            usize::try_from(height)
                .ok()
                .and_then(|height| width.checked_mul(height))
        })
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or("contact sheet size overflows this platform")?;
    let mut sheet = RgbaImage::from_pixel(sheet_width, height, Rgba([128, 128, 128, 255]));
    blit(&mut sheet, reference, 0);
    blit(&mut sheet, render, width + 1);
    blit(&mut sheet, diff, width * 2 + 2);
    Ok(sheet)
}

// Explorer writes capture metadata beside an image by replacing the image extension with
// `.capture.json`; repeat that public artifact convention here so reports link the settings.
fn capture_metadata_path(path: &Path) -> PathBuf {
    path.with_extension("capture.json")
}

fn image_metadata(path: &Path, image: &RgbaImage) -> ImageMetadata {
    let capture_metadata = capture_metadata_path(path);
    ImageMetadata {
        path: path_text(path),
        width: image.width(),
        height: image.height(),
        capture_metadata_path: capture_metadata
            .is_file()
            .then(|| path_text(&capture_metadata)),
    }
}

// Manually annotated rectangles in the common-width images, before letterboxing.
// Depth here is ordinal. A photo does not supply camera-space metres.
type Rect = [u32; 4];

#[derive(serde::Deserialize)]
struct Snow {
    shadow: Rect,
    sun: Rect,
}

#[derive(serde::Deserialize)]
struct Regions {
    near: Rect,
    middle: Rect,
    far: Rect,
    snow: Option<Snow>,
}

#[derive(serde::Deserialize)]
struct Pair {
    reference: Regions,
    render: Regions,
}

fn measure(image: &RgbaImage, regions: Regions) -> Result<serde_json::Value, String> {
    let linear = |byte: u8| {
        let x = f64::from(byte) / 255.0;
        if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
    };
    let y: Vec<_> = image.pixels().map(|p| {
        0.2126 * linear(p[0]) + 0.7152 * linear(p[1]) + 0.0722 * linear(p[2])
    }).collect();
    let width = image.width() as usize;
    let stats = |[x, top, w, h]: Rect| {
        if w == 0 || h == 0 || x.checked_add(w).is_none_or(|r| r > image.width())
            || top.checked_add(h).is_none_or(|b| b > image.height())
        {
            return Err(format!("Invalid region {x},{top} {w}x{h}"));
        }
        let mut sum = 0.0;
        let mut squares = 0.0;
        for row in top..top + h {
            let start = row as usize * width + x as usize;
            for &v in &y[start..start + w as usize] {
                sum += v;
                squares += v * v;
            }
        }
        let count = f64::from(w) * f64::from(h);
        let mean = sum / count;
        Ok((mean, (squares / count - mean * mean).max(0.0).sqrt()))
    };
    let ratio = if let Some(snow) = regions.snow {
        let sun = stats(snow.sun)?.0;
        if sun == 0.0 { return Err("Sunlit snow region is black".into()); }
        Some(stats(snow.shadow)?.0 / sun)
    } else {
        None
    };
    let mut detail = std::collections::BTreeMap::new();
    for stride in [1, 4, 16, 64] {
        let mut sum = 0.0;
        let mut n = 0usize;
        for row in y.chunks_exact(width) {
            for (a, b) in row.iter().zip(row.iter().skip(stride)) {
                sum += (a - b).powi(2);
                n += 1;
            }
        }
        detail.insert(stride, (sum / n as f64).sqrt());
    }
    Ok(serde_json::json!({
        "ridge_luma_stddev": {
            "near": stats(regions.near)?.1, "middle": stats(regions.middle)?.1,
            "far": stats(regions.far)?.1
        },
        "snow_shadow_over_sun": ratio,
        "horizontal_rms_by_pixel_spacing": detail,
    }))
}

fn photo(args: &[String]) -> Result<(), String> {
    let [reference, render, regions, output] = args else { return Err(USAGE.into()) };
    let pair: Pair = serde_json::from_slice(&std::fs::read(regions).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let resize = |path: &String| -> Result<_, String> {
        let img = load_rgba(Path::new(path))?;
        let height = (1920.0 * f64::from(img.height()) / f64::from(img.width())).round() as u32;
        Ok(image::imageops::resize(&img, 1920, height.max(1), image::imageops::FilterType::Lanczos3))
    };
    let a = resize(reference)?;
    let b = resize(render)?;
    let report = serde_json::json!({
        "width": 1920, "reference": measure(&a, pair.reference)?, "render": measure(&b, pair.render)?,
    });
    let height = a.height().max(b.height());
    let mut sheet = RgbaImage::from_pixel(3840, height, Rgba([0, 0, 0, 255]));
    for (x, img) in [(0, &a), (1920, &b)] {
        image::imageops::replace(&mut sheet, img, x, i64::from((height - img.height()) / 2));
    }
    write_png(Path::new(output), &sheet)?;
    println!("{report:#}");
    Ok(())
}

fn run() -> Result<(), String> {
    let arguments = std::env::args().skip(1).collect::<Vec<_>>();
    if arguments.first().is_some_and(|s| s == "--photo") {
        return photo(&arguments[1..]);
    }
    let Some(options) = parse_args(&arguments)? else {
        return Ok(());
    };
    let reference = load_rgba(&options.reference)?;
    let render = load_rgba(&options.render)?;
    let comparison = compare_images(&reference, &render, options.amplify)?;
    write_png(&options.diff, &comparison.diff)?;
    if let Some(path) = &options.contact_sheet {
        let sheet = contact_sheet(&reference, &render, &comparison.diff)?;
        write_png(path, &sheet)?;
    }
    let report = ComparisonReport {
        schema: REPORT_SCHEMA,
        working_directory: std::env::current_dir().ok().map(|path| path_text(&path)),
        reference: image_metadata(&options.reference, &reference),
        render: image_metadata(&options.render, &render),
        metrics: comparison.metrics,
        outputs: OutputMetadata {
            diff_path: path_text(&options.diff),
            contact_sheet_path: options.contact_sheet.as_deref().map(path_text),
            diff_amplification: options.amplify,
            diff_encoding: "absolute RGB error amplified and clamped to u8; alpha error blended as magenta; output alpha is opaque",
        },
    };
    let json = serde_json::to_string_pretty(&report)
        .map_err(|err| format!("Serialize comparison report: {err}"))?;
    writeln!(std::io::stdout().lock(), "{json}")
        .map_err(|err| format!("Write comparison report to stdout: {err}"))?;
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("compare-captures: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A featureless image has zero detail, and missing snow must stay unscored.
    #[test]
    fn flat_terrain_does_not_invent_snow_or_edges() {
        let img = RgbaImage::from_pixel(1920, 2, Rgba([255, 255, 255, 255]));
        let region = [0, 0, 1920, 2];
        let report = measure(&img, Regions {
            near: region, middle: region, far: region, snow: None,
        }).unwrap();
        assert!(report["snow_shadow_over_sun"].is_null());
        assert_eq!(report["ridge_luma_stddev"]["near"], 0.0);
        assert_eq!(report["horizontal_rms_by_pixel_spacing"]["64"], 0.0);
    }

    fn strings(arguments: &[&str]) -> Vec<String> {
        arguments
            .iter()
            .map(|argument| (*argument).to_string())
            .collect()
    }

    fn rgba_image(width: u32, height: u32, pixels: Vec<u8>) -> RgbaImage {
        RgbaImage::from_raw(width, height, pixels).unwrap()
    }

    #[test]
    fn argument_parser_accepts_required_outputs_and_options() {
        let options = parse_args(&strings(&[
            "reference.png",
            "render.png",
            "diff.png",
            "--contact-sheet",
            "sheet.png",
            "--amplify",
            "12.5",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(options.reference, PathBuf::from("reference.png"));
        assert_eq!(options.render, PathBuf::from("render.png"));
        assert_eq!(options.diff, PathBuf::from("diff.png"));
        assert_eq!(options.contact_sheet, Some(PathBuf::from("sheet.png")));
        assert_eq!(options.amplify, 12.5);
    }

    #[test]
    fn argument_parser_rejects_bad_amplification() {
        for value in ["0", "-1", "NaN", "inf"] {
            assert!(
                parse_args(&strings(&["a.png", "b.png", "d.png", "--amplify", value])).is_err(),
                "amplification {value} should be rejected"
            );
        }
    }

    #[test]
    fn identical_images_have_zero_error_and_black_diff() {
        let image = rgba_image(2, 1, vec![10, 20, 30, 255, 0, 128, 255, 200]);
        let comparison = compare_images(&image, &image, 8.0).unwrap();
        assert!(comparison.metrics.exact);
        assert_eq!(comparison.metrics.differing_pixels, 0);
        assert_eq!(comparison.metrics.rgb_combined.root_mean_square_error, 0.0);
        assert_eq!(comparison.metrics.rgb_psnr_db, None);
        assert!(
            comparison
                .diff
                .as_raw()
                .chunks_exact(4)
                .all(|pixel| pixel == &[0, 0, 0, 255])
        );
    }

    #[test]
    fn channel_metrics_count_encoded_rgba_error() {
        let reference = rgba_image(1, 1, vec![10, 20, 30, 255]);
        let render = rgba_image(1, 1, vec![15, 10, 30, 250]);
        let comparison = compare_images(&reference, &render, 8.0).unwrap();
        let metrics = comparison.metrics;
        assert!(!metrics.exact);
        assert_eq!(metrics.differing_pixels, 1);
        assert_eq!(metrics.red.mean_absolute_error, 5.0);
        assert_eq!(metrics.green.mean_absolute_error, 10.0);
        assert_eq!(metrics.blue.mean_absolute_error, 0.0);
        assert_eq!(metrics.alpha.mean_absolute_error, 5.0);
        assert_eq!(metrics.rgb_combined.mean_absolute_error, 5.0);
        assert_eq!(metrics.rgba_combined.mean_absolute_error, 5.0);
        assert_eq!(metrics.rgb_combined.max_absolute_error, 10);
    }

    #[test]
    fn amplified_difference_ceils_nonzero_error_and_saturates() {
        assert_eq!(amplified_delta(0, 8.0), 0);
        assert_eq!(amplified_delta(1, 8.0), 8);
        assert_eq!(amplified_delta(1, 0.1), 1);
        assert_eq!(amplified_delta(32, 8.0), 255);
    }

    #[test]
    fn alpha_error_is_visible_as_magenta() {
        let reference = rgba_image(1, 1, vec![20, 40, 60, 255]);
        let render = rgba_image(1, 1, vec![20, 40, 60, 0]);
        let comparison = compare_images(&reference, &render, 8.0).unwrap();
        assert_eq!(comparison.diff.get_pixel(0, 0).0, [255, 0, 255, 255]);
    }

    #[test]
    fn dimension_mismatch_is_an_error() {
        let reference = rgba_image(1, 1, vec![0, 0, 0, 255]);
        let render = rgba_image(2, 1, vec![0, 0, 0, 255, 0, 0, 0, 255]);
        let error = compare_images(&reference, &render, 8.0).err().unwrap();
        assert!(error.contains("reference is 1×1, render is 2×1"));
    }

    #[test]
    fn contact_sheet_uses_reference_render_diff_order() {
        let reference = rgba_image(2, 1, vec![255, 0, 0, 255, 255, 0, 0, 255]);
        let render = rgba_image(2, 1, vec![0, 0, 255, 255, 0, 0, 255, 255]);
        let comparison = compare_images(&reference, &render, 8.0).unwrap();
        let sheet = contact_sheet(&reference, &render, &comparison.diff).unwrap();
        assert_eq!(sheet.dimensions(), (8, 1));
        assert_eq!(sheet.get_pixel(0, 0).0, [255, 0, 0, 255]);
        assert_eq!(sheet.get_pixel(2, 0).0, [128, 128, 128, 255]);
        assert_eq!(sheet.get_pixel(3, 0).0, [0, 0, 255, 255]);
        assert_eq!(sheet.get_pixel(5, 0).0, [128, 128, 128, 255]);
        assert_eq!(sheet.get_pixel(6, 0).0, comparison.diff.get_pixel(0, 0).0);
    }

    #[test]
    fn png_output_roundtrips_through_the_loader() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "compare-captures-test-{}-{unique}",
            std::process::id()
        ));
        let path = directory.join("roundtrip.png");
        let image = rgba_image(2, 1, vec![1, 2, 3, 4, 250, 251, 252, 255]);
        write_png(&path, &image).unwrap();
        let loaded = load_rgba(&path).unwrap();
        assert_eq!(loaded.as_raw(), image.as_raw());
        assert_eq!(image_metadata(&path, &loaded).capture_metadata_path, None);
        let sidecar = capture_metadata_path(&path);
        std::fs::write(&sidecar, "{}").unwrap();
        assert_eq!(
            image_metadata(&path, &loaded).capture_metadata_path,
            Some(path_text(&sidecar))
        );
        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn report_serializes_as_machine_readable_json() {
        let reference = rgba_image(1, 1, vec![1, 2, 3, 255]);
        let render = rgba_image(1, 1, vec![2, 2, 3, 255]);
        let comparison = compare_images(&reference, &render, 8.0).unwrap();
        let report = ComparisonReport {
            schema: REPORT_SCHEMA,
            working_directory: Some("test-workdir".into()),
            reference: image_metadata(Path::new("reference.png"), &reference),
            render: image_metadata(Path::new("render.png"), &render),
            metrics: comparison.metrics,
            outputs: OutputMetadata {
                diff_path: "diff.png".into(),
                contact_sheet_path: None,
                diff_amplification: 8.0,
                diff_encoding: "test encoding",
            },
        };
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["schema"], REPORT_SCHEMA);
        assert_eq!(json["working_directory"], "test-workdir");
        assert_eq!(json["metrics"]["pixels"], 1);
        assert_eq!(json["metrics"]["red"]["mean_absolute_error"], 1.0);
    }
}
