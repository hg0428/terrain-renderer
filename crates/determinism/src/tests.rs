use crate::*;

// Golden vectors, computed independently (Python, from the listing in Jarzynski & Olano 2020,
// p. 32, and the FNV-1a definition). They freeze HASH_VERSION 1: if one of these fails, the
// change breaks every saved world; make a new version instead (decision 0007 §3).

#[test]
fn pcg4d_matches_golden_vectors() {
    let cases: [([u32; 4], [u32; 4]); 4] = [
        ([0, 0, 0, 0], [0x0f02f829, 0x2d568769, 0x32b0c43b, 0xd32548ea]),
        ([1, 2, 3, 4], [0x3622cd16, 0xf11471d8, 0xe1109b3f, 0x02b94c2f]),
        ([u32::MAX; 4], [0x974ed892, 0xc015dc67, 0x9f955760, 0xa1bba208]),
        ([0xdeadbeef, 0x12345678, 0, 0x80000000], [0xd4a517d0, 0xff1e8f04, 0xced47dd1, 0x5c53fb63]),
    ];
    for (input, expected) in cases {
        assert_eq!(pcg4d(input), expected, "pcg4d({input:x?})");
    }
}

#[test]
fn tags_match_fnv1a_golden_vectors() {
    assert_eq!(tag(""), 0x811c9dc5);
    assert_eq!(tag("a"), 0xe40c292c); // the published FNV-1a 32-bit test vector
    assert_eq!(tag("terrain.height"), 0xd17f4b3b);
    const AT_COMPILE_TIME: u32 = tag("terrain.height");
    assert_eq!(AT_COMPILE_TIME, 0xd17f4b3b);
}

#[test]
fn derivation_matches_golden_vectors() {
    assert_eq!(Seed(0).mix(0, 0, 0), [0x25821ee0, 0x229f5a5c, 0x3226d116, 0xdd579329]);
    assert_eq!(Seed(0).derive(0, 0, 0), Seed(0x229f5a5c25821ee0));
    let t = tag("terrain.height");
    assert_eq!(Seed(0x5eed).derive(t, (2 << 8) | 14, 9123), Seed(0xf14d826164b416f2));
    assert_eq!(Seed(u64::MAX).derive(1, 2, 3), Seed(0xb1b52b33fd63d82f));
}

#[test]
fn words_round_trip() {
    for s in [0u64, 1, u64::MAX, 0x0123_4567_89ab_cdef] {
        assert_eq!(Seed::from_words(Seed(s).words()), Seed(s));
    }
    assert_eq!(Seed(0x0123_4567_89ab_cdef).words(), [0x89ab_cdef, 0x0123_4567]);
}

#[test]
fn swapped_key_words_and_tags_give_different_seeds() {
    // The collision XOR-combining would cause (decision 0007, alternatives).
    let s = Seed(42);
    assert_ne!(s.derive(1, 2, 0), s.derive(2, 1, 0));
    assert_ne!(s.derive(7, 1, 2), s.derive(7, 2, 1));
    assert_ne!(s.derive(7, 0, 0), s.derive64(7, 1 << 32));
}

#[test]
fn neighbouring_keys_are_uncorrelated() {
    // Coarse avalanche check over neighbouring tile keys: each output bit flips about half the
    // time when the key changes by one. (Quality is the paper's TestU01 result; this guards
    // against a broken implementation, not a weak hash.)
    let s = Seed(0x5eed);
    let mut flips = [0u32; 64];
    let n = 20_000u32;
    for k in 0..n {
        let d = s.derive(3, k, 0).0 ^ s.derive(3, k + 1, 0).0;
        for (bit, f) in flips.iter_mut().enumerate() {
            *f += ((d >> bit) & 1) as u32;
        }
    }
    for (bit, f) in flips.iter().enumerate() {
        let rate = *f as f64 / n as f64;
        assert!((0.47..0.53).contains(&rate), "bit {bit} flips {rate:.3} of the time");
    }
}

#[test]
fn unit_floats_are_in_range_and_exact() {
    assert_eq!(unit_f32(0), 0.0);
    assert!(unit_f32(u32::MAX) < 1.0);
    assert_eq!(unit_f32(u32::MAX), 16_777_215.0 / 16_777_216.0);
    assert_eq!(unit_f64(0, 0), 0.0);
    assert!(unit_f64(u32::MAX, u32::MAX) < 1.0);
    let r = Seed(9).random_unit(1, 2, 3);
    assert!(r.iter().all(|x| (0.0..1.0).contains(x)));
}

#[test]
fn phases_are_exact_far_into_a_session() {
    // 200 hours in, f32 seconds have a 0.06 s spacing (decision 0007 context); phases don't.
    let base = 11.0 * 65_454.0; // 720 h, a whole number of 11 s periods
    for k in 0..100 {
        let dt = k as f64 * 0.001;
        let p = SimTime(base + dt).phase(11.0) as f64;
        assert!((p - dt / 11.0).abs() < 1e-7, "phase at +{dt} s: {p}");
    }
    assert!(SimTime(-0.25).phase(1.0) == 0.75);
    assert!((0.0..1.0).contains(&SimTime(-1e-30).phase(1.0)));
    assert!((0.0..1.0).contains(&SimTime(1e15).phase(3.7)));
}

#[test]
fn local_time_and_offsets_wrap() {
    assert_eq!(SimTime(4096.0 * 3.0 + 1.5).local(), 1.5);
    assert_eq!(SimTime(4096.0).local(), 0.0);
    assert!((SimTime(10.0).wrapped_offset(3.0, 16.0) - 14.0).abs() < 1e-6);
    assert!((0.0..16.0).contains(&SimTime(-10.0).wrapped_offset(3.0, 16.0)));
    assert!((SimTime(10.5).since(SimTime(10.0)) - 0.5).abs() < 1e-9);
}
