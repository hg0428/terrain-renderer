//! Grain-resolved snow reference renderer. See README.md.
// Numeric kernels index three-channel arrays and pass many scalars; these lints cost clarity here.
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
mod albedo;
mod calibrate;
mod camera;
mod common;
mod geom;
mod macro_img;
mod isolated;
mod pack;
mod patch;
mod photon_film;
mod photons;
mod relief;
mod rng;
mod scene;
mod stats;
mod transport;
mod walk;

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = argv.first() else {
        eprintln!("usage: snow-grains <albedo|transport|variance|glints|macro|calibrate|pack|patch|photon-film|relief> [--option value ...]");
        std::process::exit(2);
    };
    let args = common::Args::parse(&argv[1..]).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    });
    if let Some(n) = args.threads_cap() {
        rng::set_threads(n);
    }
    match cmd.as_str() {
        "albedo" => albedo::run(&args),
        "calibrate" => calibrate::run(&args),
        "transport" => transport::run(&args),
        "variance" => stats::variance(&args),
        "glints" => stats::glints(&args),
        "macro" => macro_img::run(&args),
        "patch" => patch::run(&args),
        "photon-film" => photon_film::run(&args),
        "pack" => {
            common::build(&args);
        }
        "relief" => relief::run(&args),
        other => {
            eprintln!("unknown subcommand {other}");
            std::process::exit(2);
        }
    }
}
