"""Numerical controls for paired reconstruction. Run beside reconstruct.py."""
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image

from compare import INTERIOR, block_mean, by_illumination, scales, texture
from reconstruct import guided_sun, reconstruct, validate
from paths import connected_support, detail_power, filtered_pair, later


class PairedStudy(unittest.TestCase):
    # Shared structure contributes to cross power. Equal opposing deviations
    # cancel out of the mean and count wholly toward the uncertainty estimate.
    def test_repeated_detail_and_noise(self):
        rng = np.random.default_rng(543)
        a = rng.random((32, 32, 3))
        same = detail_power([a, a], .63)
        self.assertEqual(same['noise_power'], 0)
        self.assertGreater(same['repeatable_power'], 0)
        opposite = detail_power([a, 1-a], .63)
        self.assertAlmostEqual(opposite['noise_power'], same['repeatable_power'])
        self.assertAlmostEqual(opposite['repeatable_power'], -same['repeatable_power'])
        b = rng.random(a.shape)
        combined, _ = filtered_pair([a, b])
        np.testing.assert_allclose(combined.mean((0, 1)), ((a+b)/2).mean((0, 1)))

    # Multiple bright cores can be part of one irregular island. A similar
    # patch on the far edge must not be connected by array wraparound.
    def test_highlight_support(self):
        field = np.array([[.8, 0, 0, .2],
                          [0, .2, 0, 0],
                          [.7, .3, 0, .6]])
        result = connected_support(field)
        self.assertEqual(result['count'], 2)
        self.assertEqual(result['median_area'], 2.5)
        self.assertEqual(result['support_fraction'], 5/12)
        self.assertEqual(result['area_fraction_at_least']['4'], 4/12)
        self.assertEqual(result['core_fraction'], .25)
        for k in (1, 2, 3):
            self.assertEqual(result, connected_support(np.rot90(field, k)))
        self.assertIsNone(connected_support(field*.5)['median_area'])

    # The camera already sampled all early path classes. No first reflection
    # or two-interface transmission may be added to the remaining radiance.
    def test_path_partition(self):
        def film(events, other, seed=12):
            return SimpleNamespace(
                meta=dict(film_seed=seed, max_events=events, roulette_after=64,
                          sun=dict(launched=1000, cones=[dict(radius_degrees=7)])),
                read=lambda label: np.array([other if label.endswith('-other') else 2.]))
        np.testing.assert_array_equal(later(film(256, 7), film(9, 4), 0), [3.])
        for invalid in (film(9, 4, seed=13), film(128, 4), film(9, 8)):
            with self.assertRaises(ValueError):
                later(film(256, 7), invalid, 0)

    # Framing more of a bright slope cannot count as better texture in the shade.
    def test_luminance_groups_keep_shadow_and_sun_separate(self):
        im = Image.new('RGB', (504, 336), (96, 96, 96))
        im.paste((224, 224, 224), (252, 0, 504, 336))
        bands = by_illumination(im)
        x, y, right, bottom = INTERIOR
        self.assertEqual(sum(row['count'] for row in bands), (right-x)*(bottom-y))
        self.assertEqual(bands[0]['low'], .1)
        self.assertEqual(bands[-1]['low'], .7)

    # The reference comparison must average light, never the encoded bytes.
    def test_footprints_preserve_average_light_and_reject_partial_cells(self):
        values = np.random.default_rng(42).random((16, 24, 3))
        for stride in (1, 2, 4, 8):
            np.testing.assert_allclose(block_mean(values, stride).mean((0, 1)), values.mean((0, 1)))
        with self.assertRaisesRegex(ValueError, 'whole pixel footprints'):
            block_mean(values, 5)
        # A single alternating-pixel pattern has no structure at 2×2 and beyond.
        grid = np.indices((96, 96)).sum(axis=0) % 2
        im = Image.fromarray((grid*255).astype('uint8')).convert('RGB')
        result = scales(im, (24, 24, 72, 72))
        self.assertGreater(result['1']['rms'], .9)
        for stride in ('2', '4', '8'):
            self.assertLess(result[stride]['rms'], 1e-10)

    # A 90-degree turn of the same grain pattern must score identically for 09.
    def test_cluster_measurement_is_rotation_invariant(self):
        rng = np.random.default_rng(187)
        film = Image.fromarray(rng.integers(40, 240, (128, 128, 3), dtype=np.uint8))
        window = (24, 24, 104, 104)
        a = texture(film, window)
        b = texture(film.transpose(Image.Transpose.ROTATE_90), window)
        for key in ('rms', 'percentiles_1_50_99', 'autocorrelation_px_1_to_6'):
            np.testing.assert_allclose(a[key], b[key], atol=1e-12)

    # A visibility guide must not invent surface detail under uniform illumination.
    def test_guides_cannot_texture_a_uniform_measurement(self):
        rng = np.random.default_rng(26)
        flat = np.ones((48, 64, 3))
        target = flat * [0., .7, 1.2]
        for guide in (flat, rng.random(flat.shape)):
            result, _ = guided_sun(flat, target, guide, guide)
            np.testing.assert_allclose(result, target, atol=1e-10)
        dark, _ = guided_sun(flat, 0*flat, flat, flat)
        np.testing.assert_array_equal(dark, 0.)

    # The early linear fit produced negative radiance in shaded snow.
    def test_guided_film_positive_and_conservative(self):
        rng = np.random.default_rng(48)
        geometry = rng.random((48, 64, 3))
        escape = rng.random(geometry.shape)
        pilot = np.ones_like(geometry)
        target = rng.poisson(5*escape[..., :1]) * np.array([.6, .8, .9])
        result, _ = guided_sun(pilot, target, geometry, escape)
        np.testing.assert_allclose(result.sum((0, 1)), target.sum((0, 1)), rtol=1e-10)
        self.assertGreaterEqual(result.min(), 0.)
        # The predicted signal should track the underlying intensity, even
        # when individual pixels received no photons.
        self.assertGreater(np.corrcoef(result[..., 1].ravel(), escape[..., 0].ravel())[0, 1], .9)

    # Protect the repeatable bright-grain signal from double filtering.
    def test_identical_measurements_pass_through(self):
        rng = np.random.default_rng(45)
        film = rng.random((67, 99, 3))
        result, _ = reconstruct(film, film)
        np.testing.assert_allclose(result, film, atol=1e-12)

    # A flat surface exposed to independent count noise once acquired 9.6% false texture.
    def test_flat_photon_field(self):
        rng = np.random.default_rng(123)
        a, b = [np.repeat(rng.poisson(1, (112, 168, 1)).astype(float), 3, axis=-1)
                for _ in range(2)]
        result, _ = reconstruct(a, b)
        self.assertLess(result.std(), .04)
        self.assertLess(abs(result.mean() - (a + b).mean()/2), .002)
        self.assertGreaterEqual(result.min(), 0)

    # Mixing a different radius into the exact component invalidates the tuning comparison.
    def test_mismatched_grains_rejected(self):
        def capture(radius):
            return SimpleNamespace(meta={'medium': {'r_opt_m': radius}, 'pack': {}},
                                   directory='test', extent=[1., 1.])
        with self.assertRaisesRegex(ValueError, 'medium'):
            validate(capture(.00009), capture(.00009), capture(.00018), 2, [])


if __name__ == '__main__':
    unittest.main()
