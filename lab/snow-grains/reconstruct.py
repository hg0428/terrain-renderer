"""Reconstruct paired photon-film measurements for visual inspection.

The conditioned components replace exactly two classes of solar paths. Broad
films are independent repeats, filtered in linear radiance before resampling.
No photograph or image-space material masks enter the estimator.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/reference-study'))
from texture import gaussian_blur
from refstudy.color import LUMINANCE_WEIGHTS


class Capture:
    def __init__(self, directory):
        self.directory = directory
        self.meta = json.loads((directory / 'photon-film.json').read_text())
        im = self.meta['image']
        self.size = (im['width'], im['height'])
        self.extent = np.array(self.size) * im['pitch_mm']
        # Older ridge captures predate the optional compact support.
        self.meta['crest'].setdefault('mound_radius_mm', None)
        self.meta['crest'].setdefault('layer', None)

    def read(self, label, *, guide=False):
        suffix = 'f32' if guide else 'radiance.f32'
        data = np.fromfile(self.directory / f'{label}.{suffix}', '<f4')
        rgb = data.reshape(*self.size[::-1], 4)[..., :3].astype(np.float64)
        if not np.isfinite(rgb).all() or (not guide and rgb.min() < 0):
            raise ValueError(f'Invalid film in {self.directory}/{label}')
        return rgb

    def broad(self, source, cone):
        # The sky has no conditioned replacement. Include its entire path space.
        labels = ('other',) if source == 'sun' else ('first', 'single-transmission', 'other')
        return sum(self.read(f'{source}-cone{cone}-{label}') for label in labels)


def registered(a, captures):
    if 'medium' not in a.meta:
        raise ValueError('Re-render with pack seed and absorption metadata')
    for other in captures:
        for key in ('crest', 'camera', 'light', 'floor_mm', 'tail', 'medium'):
            if a.meta.get(key) != other.meta.get(key):
                raise ValueError(f'Mismatched {key} in {other.directory}')
        for key, value in a.meta['pack'].items():
            if key != 'seconds' and value != other.meta['pack'][key]:
                raise ValueError(f'Mismatched pack {key} in {other.directory}')
        if not np.allclose(a.extent, other.extent, rtol=1e-8, atol=0):
            raise ValueError('Pixel grids must cover the same physical rectangle')


def validate(a, b, disc, cone, eyes, guides=(), holdout=None):
    registered(a, (b, disc, *eyes, *guides, *([holdout] if holdout else [])))
    if a.size != b.size or a.meta['film_seed'] == b.meta['film_seed']:
        raise ValueError('Broad estimates require identical grids and independent seeds')
    if guides:
        if any(g.size != a.size for g in guides) or not guides[0].meta['guide_spp']:
            raise ValueError('Need geometry and escape guides at the solar resolution')
        if not guides[1].meta.get('escape_guide_deg') or not guides[1].meta.get('camera_sky'):
            raise ValueError('Missing camera escape probabilities')
        if len({c.meta['film_seed'] for c in (a, b, *guides)}) != 4:
            raise ValueError('Guides and solar estimates require independent seeds')
    if holdout:
        if holdout.size != a.size or not holdout.meta['sun']:
            raise ValueError('Holdout must be a registered solar trace')
        if holdout.meta['film_seed'] in {c.meta['film_seed'] for c in (a, b, *guides)}:
            raise ValueError('Holdout requires a fresh seed')
    if disc.meta['conditioned_disc_samples'] <= 0 or disc.meta['pack']['shape'] not in ('sphere', 'cluster'):
        raise ValueError('Missing conditioned sphere samples')
    for key in ('max_events', 'roulette_after', 'roulette_survival', 'roulette_event_step'):
        if a.meta[key] != b.meta[key] or (holdout and a.meta[key] != holdout.meta[key]):
            raise ValueError(f'Mismatched path limits for {key}')
    if eyes:
        # Sky and solar estimates can have different sampling densities.
        # Their world extents and projections must still agree (checked above).
        if eyes[0].size != eyes[1].size or any(not eye.meta.get('camera_sky') for eye in eyes):
            raise ValueError('Missing or misregistered eye-path sky')
        if eyes[0].meta['film_seed'] == eyes[1].meta['film_seed']:
            raise ValueError('Sky estimates need independent seeds')
        if eyes[0].meta['camera_sky']['spp'] != eyes[1].meta['camera_sky']['spp']:
            raise ValueError('Sky sample counts differ')
        if any(eye.meta['max_events'] != a.meta['max_events'] for eye in eyes):
            raise ValueError('Sky path limits differ')
    for source in (('sun',) if eyes else ('sun', 'sky')):
        x, y = a.meta[source], b.meta[source]
        if not x or not y or x['launched'] != y['launched']:
            raise ValueError(f'Need two equal-size {source} samples')
        if not 0 <= cone < min(len(x['cones']), len(y['cones'])):
            raise ValueError('Unknown cone')
        if x['cones'][cone]['radius_degrees'] != y['cones'][cone]['radius_degrees']:
            raise ValueError('Cone angles differ')


def smooth(x, step, axis):
    # Undecimated cubic B-spline. Increasing the stride keeps the grid registered.
    i = np.arange(x.shape[axis])
    period = 2 * len(i) - 2
    def shift(n):
        p = (i + n * step) % period
        return x.take(np.minimum(p, period - p), axis=axis)
    return (shift(-2) + 4 * shift(-1) + 6 * x + 4 * shift(1) + shift(2)) / 16


def null_error(step):
    """RMS of local cross-power per unit of single-film noise variance.

    Even unrelated samples correlate by chance. For two independent white
    noise inputs, covariance of their product at lag d is the square of the
    filtered autocorrelation. Sum over pairs of window taps at each lag.
    This is a stationary approximation away from reflected image edges.
    """
    def cascade(strides):
        kernel = np.ones(1)
        for stride in strides:
            taps = np.zeros(4*stride + 1)
            taps[::stride] = np.array([1, 4, 6, 4, 1]) / 16
            kernel = np.convolve(kernel, taps)
        return kernel

    previous = [1 << i for i in range(step.bit_length() - 1)]
    low = cascade(previous + [step])
    high = np.pad(cascade(previous), 2*step) - low
    pool = cascade(previous + [step, 2*step, 4*step])
    weights = np.correlate(pool, pool, 'full')

    def variance(kernel):
        corr = np.correlate(kernel, kernel, 'full') / np.dot(kernel, kernel)
        pad = len(pool) - len(kernel)
        return weights @ np.pad(corr**2, pad)

    return (np.sqrt(variance(low) * variance(high)), variance(high))


def reconstruct(a, b):
    """Select a positive spatial filter from independent measurements.

    Sum directional power at each scale before estimating confidence. The
    gains must increase with wavelength so the reconstruction is a convex
    combination of nonnegative low-pass estimates at each pixel.
    """
    measurements = []
    levels = []
    step = 1
    while 8 * step <= min(a.shape[:2]):
        def split(x):
            h = smooth(x, step, 1)
            v = smooth(x, step, 0)
            low = smooth(h, step, 0)
            return low, np.stack([c @ LUMINANCE_WEIGHTS
                                  for c in (v - low, h - low, x - h - v + low)], axis=-1)
        mean = (a + b)/2
        a, u = split(a)
        b, v = split(b)
        # Cross-power estimates repeatable detail. Half-differences
        # measure noise in the average, including roulette variance.
        cross = (u*v).sum(-1)
        noise = ((u-v)**2).sum(-1)/4
        stats = np.stack((cross, noise), axis=-1)
        for level in range(step.bit_length() + 2):
            stride = 1 << level
            stats = smooth(smooth(stats, stride, 0), stride, 1)
        # Use the largest per-band error as a conservative bound on the
        # combined standard deviation, allowing correlated orientations.
        # Single-film variance is twice the variance of the pair mean.
        signal = (stats[..., 0] - 3 * max(null_error(step)) * 2 * stats[..., 1]).clip(0)
        gain = np.divide(signal, signal + stats[..., 1], out=np.zeros_like(signal),
                         where=signal + stats[..., 1] > 0)
        levels.append((mean, gain, step, float(cross.mean()), float(noise.mean())))
        step *= 2

    result = np.zeros_like(a)
    remaining = np.ones(a.shape[:2])
    coarse = (a+b)/2
    for fine, gain, step, cross, noise in reversed(levels):
        keep = np.minimum(gain, remaining)
        result += (remaining - keep)[..., None] * coarse
        measurements.append(dict(step=step, mean_gain=float(keep.mean()),
                                 cross_power=cross, noise_power=noise))
        remaining, coarse = keep, fine
    return result + remaining[..., None] * coarse, measurements


def guided_sun(base, target, geometry, escape):
    """Fit positive residual radiance to measured photon counts.

    The pilot supplies large-scale transport. Learn only from deviations of
    geometry and short camera paths from their local means. The log link keeps
    the estimate positive and one set of coefficients serves all wavelengths.
    """
    totals = target.sum((0, 1))

    def normalize(rgb):
        sums = rgb.sum((0, 1))
        if np.any((sums == 0) & (totals > 0)):
            raise ValueError('Nonempty photon film with an empty pilot channel')
        return rgb * np.divide(totals, sums, out=np.zeros_like(sums), where=sums > 0)

    features = []
    for layer in (geometry, escape):
        for field in layer.transpose(2, 0, 1):
            near = gaussian_blur(field, 1)
            for band in (field - near, near - gaussian_blur(field, 4)):
                scale = band.std()
                if scale <= np.finfo(float).eps * max(1., np.abs(field).max()):
                    continue
                feature = np.arcsinh(band/scale)
                features.extend((feature.ravel(), np.abs(feature).ravel()))
    if not features or not target.any():
        return normalize(base), {}
    design = np.column_stack(features)
    design -= design.mean(axis=0)
    prior = (base @ LUMINANCE_WEIGHTS).ravel()
    measured = (target @ LUMINANCE_WEIGHTS).ravel()
    if not prior.any():
        raise ValueError('Nonempty photon film with an empty pilot')
    # Condition the Poisson fit on the measured total. The intercept then
    # has a closed form. Normalizing each channel below preserves its flux.
    measured /= measured.sum()
    rhs = design.T @ measured
    beta = np.zeros(design.shape[1])
    ridge = 1e-6
    for iteration in range(40):
        log_gain = design @ beta
        gain = np.exp(log_gain - log_gain.max())
        predicted = prior * gain
        predicted /= predicted.sum()
        moment = design.T @ predicted
        gradient = rhs - moment - ridge*beta
        if np.max(np.abs(gradient)) < 1e-7:
            break
        hessian = (design.T * predicted) @ design - np.outer(moment, moment)
        delta = np.linalg.solve(hessian + ridge*np.eye(len(beta)), gradient)
        beta += delta / max(1., np.max(np.abs(design @ delta)))
    else:
        raise ValueError('Photon regression did not converge')
    result = base * gain.reshape(*base.shape[:2], 1)
    return normalize(result), dict(iterations=iteration+1, coefficients=beta.tolist())


def resize(rgb, size):
    if size == rgb.shape[1::-1]:
        return rgb
    return np.stack([np.asarray(Image.fromarray(c.astype('f')).resize(size, Image.Resampling.BILINEAR))
                     for c in rgb.transpose(2, 0, 1)], axis=-1)


def display_image(linear):
    encoded = np.where(linear <= .0031308, 12.92*linear, 1.055*linear**(1/2.4)-.055)
    return Image.fromarray(np.rint(encoded*255).astype('uint8'))


def save(path, rgb, exposure):
    rgba = np.concatenate((rgb, np.ones_like(rgb[..., :1])), axis=-1)
    rgba.astype('<f4').tofile(path.with_suffix('.radiance.f32'))
    linear = -np.expm1(-rgb.clip(0) * exposure)
    display_image(linear).save(path.with_suffix('.png'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('first', 'second', 'conditioned', 'output'):
        p.add_argument(arg, type=Path)
    p.add_argument('--cone', type=int, default=2)
    p.add_argument('--eye-sky', nargs=2, type=Path,
                   help='Replace all forward sky paths with two independent camera films')
    p.add_argument('--guides', nargs=2, type=Path, metavar=('GEOMETRY', 'ESCAPE'))
    p.add_argument('--holdout', type=Path, help='Independent solar trace for scoring only')
    p.add_argument('--exposure', type=float, default=1.5)
    p.add_argument('--psf', type=float, default=.63, help='Gaussian sigma in output pixels')
    args = p.parse_args()
    if not (0 < args.exposure < np.inf and 0 <= args.psf < np.inf):
        p.error('Invalid exposure or PSF')
    a, b, disc = map(Capture, (args.first, args.second, args.conditioned))
    eyes = [Capture(path) for path in (args.eye_sky or [])]
    guides = [Capture(path) for path in (args.guides or [])]
    holdout = Capture(args.holdout) if args.holdout else None
    validate(a, b, disc, args.cone, eyes, guides, holdout)
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(vars(args), angle_deg=a.meta['sun']['cones'][args.cone]['radius_degrees'])
    exact = disc.read('conditioned-reflection') + disc.read('conditioned-transmission')
    broad = np.zeros_like(exact)
    for source in ('sky', 'sun'):
        if source == 'sky' and eyes:
            x, y = (capture.read('camera-sky') for capture in eyes)
        else:
            x, y = (capture.broad(source, args.cone) for capture in (a, b))
        result, bands = reconstruct(x, y)
        if source == 'sun' and guides:
            pilot = result
            result, report['fit'] = guided_sun(
                pilot, (x+y)/2, guides[0].read('geometry-guide', guide=True),
                guides[1].read('escape-guide', guide=True))
            save(args.output / 'pilot', pilot, args.exposure)
            if holdout:
                scores = []
                for index, cone in enumerate(holdout.meta['sun']['cones']):
                    truth = holdout.broad('sun', index) @ LUMINANCE_WEIGHTS
                    before = pilot @ LUMINANCE_WEIGHTS - truth
                    after = result @ LUMINANCE_WEIGHTS - truth
                    # Independent shot noise cancels in expectation in the difference.
                    scores.append(dict(degrees=cone['radius_degrees'],
                                       mse_reduction=float(np.mean(before**2-after**2))))
                report['holdout_scores'] = scores
        report[source] = dict(bands=bands, first=x.mean((0, 1)).tolist(),
                              second=y.mean((0, 1)).tolist(), filtered=result.mean((0, 1)).tolist(),
                              negative_fraction=float(np.mean(result < 0)))
        layer = resize(result, disc.size)
        save(args.output / source, layer, args.exposure)
        broad += layer
    sharp = broad + exact
    for name, data in [('broad', broad), ('broad-preview', gaussian_blur(broad, args.psf) if args.psf else broad),
                       ('conditioned', exact), ('sharp', sharp),
                       ('preview', gaussian_blur(sharp, args.psf) if args.psf else sharp)]:
        save(args.output / name, data, args.exposure)
    (args.output / 'report.json').write_text(json.dumps(report, default=str, indent=2) + '\n')


if __name__ == '__main__':
    main()
