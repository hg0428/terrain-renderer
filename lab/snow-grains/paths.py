"""Separate early solar exits from later ones and measure connected highlight support."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from compare import (PHOTO, SHOULDER, by_illumination, scale_board, scales,
                     linearize_srgb, block_mean)
from reconstruct import (Capture, LUMINANCE_WEIGHTS, gaussian_blur, reconstruct,
                         registered, resize, save)


def connected_support(relative, floor=.15, peak=.50):
    """Grow 8-connected islands from bright cores. Pixels can belong to only one island."""
    if not floor < peak:
        raise ValueError('Expected support threshold below the core')
    active = np.pad(relative >= floor, 1)
    bright = np.pad(relative >= peak, 1)
    areas = []
    for y, x in np.argwhere(bright):
        if not active[y, x]:
            continue
        active[y, x] = False
        pending = [(y, x)]
        area = 0
        while pending:
            i, j = pending.pop()
            area += 1
            for u in range(i-1, i+2):
                for v in range(j-1, j+2):
                    if active[u, v]:
                        active[u, v] = False
                        pending.append((u, v))
        areas.append(area)
    return dict(count=len(areas), core_fraction=float(bright.sum()/relative.size),
                support_fraction=sum(areas)/relative.size,
                # Fixed bin edges keep the full area distribution available
                # without selecting one preferred patch size from a photo.
                area_fraction_at_least={str(k): sum(a for a in areas if a >= k)/relative.size
                                        for k in (4, 8, 16, 32, 64)},
                median_area=float(np.median(areas)) if areas else None,
                p90_area=float(np.percentile(areas, 90)) if areas else None)


def describe(image):
    y = linearize_srgb(np.asarray(image)) @ LUMINANCE_WEIGHTS
    local = gaussian_blur(y, 6)
    # Use exactly the same central region as the footprint measurements.
    roi = np.s_[84:252, 128:376]
    residual = y[roi]/local[roi] - 1
    # Match the proportion of core and candidate pixels independently
    # of the amplitude distribution. Flat or tied fields lack useful ranks.
    lower, upper = np.percentile(residual, [80, 95])
    ranked = connected_support(residual, lower, upper) if lower < upper else None
    return dict(centre=scales(image, (128, 84, 376, 252)),
                rank_thresholds=[float(lower), float(upper)], rank_support=ranked,
                by_illumination=by_illumination(image),
                support={str(t): connected_support(residual, floor=t) for t in (.1, .15, .2)})


def later(full, early, index):
    """Subtract a deterministic prefix replay. Include all three disjoint exit classes."""
    m, n = full.meta, early.meta
    if (m['film_seed'] != n['film_seed'] or m['sun']['launched'] != n['sun']['launched']
            or not n['max_events'] < m['max_events']
            or n['max_events'] > min(m['roulette_after'], n['roulette_after'])):
        raise ValueError('Need the same launches truncated before roulette')
    if m['sun']['cones'][index]['radius_degrees'] != n['sun']['cones'][index]['radius_degrees']:
        raise ValueError('Prefix has a different angular detector')
    result = 0
    for label in ('first', 'single-transmission', 'other'):
        name = f'sun-cone{index}-{label}'
        delta = full.read(name) - early.read(name)
        if np.any(delta < 0) or (label != 'other' and delta.any()):
            raise ValueError('Prefix replay disagrees with the original launches')
        result += delta
    return result


def filtered_pair(shots):
    low, bands = reconstruct(*shots)
    mean = ((shots[0]+shots[1])/2).mean((0, 1))
    if np.any(low.mean((0, 1)) <= 0):
        raise ValueError('No light to reconstruct in path interval')
    return low * (mean / low.mean((0, 1))), bands


def detail_power(shots, psf):
    # The cross product measures repeatable AC power, including signal
    # rejected by the spatial estimator. Independent noise has zero expected
    # cross product. The individual films must not share random numbers.
    a, b = (gaussian_blur(s @ LUMINANCE_WEIGHTS, psf) for s in shots)
    a -= gaussian_blur(a, 6)
    b -= gaussian_blur(b, 6)
    noise = float(np.mean(((a-b)/2)**2))
    power = float(np.mean(((a+b)/2)**2))
    return dict(repeatable_power=float(np.mean(a*b)), noise_power=noise,
                high_frequency_noise_fraction=noise/power if power else None)


def inspect_middle(bank, full, early, cameras, eyes, low, sky, psf, exposure):
    prefix = [Capture(bank/('prefix-'+str(f.meta['film_seed']))) for f in full]
    mid = [Capture(bank/('middle-'+s)) for s in ('5717', '3061')]
    registered(full[0], prefix+mid)
    if (len({c.meta['film_seed'] for c in full+cameras+eyes+mid}) != 9
            or any(c.size != full[0].size for c in prefix+mid)
            or mid[0].meta['camera_sky']['spp'] != mid[1].meta['camera_sky']['spp']
            or any(c.meta['camera_sun_radii_deg'] != cameras[0].meta['camera_sun_radii_deg']
                   or c.meta['camera_sun_first'] != early[0].meta['max_events'] for c in mid)
            or len({c.meta['max_events'] for c in prefix+mid}) != 1):
        raise ValueError('Mismatched middle interval, grid or seeds')
    # Subtract every path sampled from the camera before adding the tail.
    tail, bands = filtered_pair([later(f, p, 1) for f, p in zip(full[:2], prefix[:2])])
    heldout = [later(full[2], early[2], i) @ LUMINANCE_WEIGHTS for i in range(3)]
    result = dict(tail_mean=tail.mean((0, 1)).tolist(), tail_bands=bands, sources={})
    for i, radius in enumerate(mid[0].meta['camera_sun_radii_deg']):
        name = f'camera-sun{i}'
        shots = [c.read(name) for c in mid]
        middle, gains = filtered_pair(shots)
        short = sum(c.read(name) for c in cameras)/2
        combined = short + middle + tail + sky
        tag = f'{radius:g}'
        save(bank/'paths'/f'middle-{tag}', gaussian_blur(combined, psf), exposure)
        baseline = low @ LUMINANCE_WEIGHTS
        revised = (middle+tail) @ LUMINANCE_WEIGHTS
        # Score all exits from event nine on. Both predictors share the same
        # early film, which cancels out of this comparison by construction.
        errors = {}
        for step in (1, 2, 4, 8):
            errors[step] = [float(np.mean(block_mean(t-baseline, step)**2 -
                                          block_mean(t-revised, step)**2)) for t in heldout]
        result['sources'][tag] = dict(mean=middle.mean((0, 1)).tolist(), bands=gains,
                                      mse_gain_over_unsplit=errors, **detail_power(shots, psf))
    return result


def trace_bank(bank, sky_rgb, psf, exposure, *, middle=False):
    seeds = ('1223', '9887', '29105')
    full = [Capture(bank/s) for s in seeds]
    early = [Capture(bank/('short-'+s)) for s in seeds]
    cameras = [Capture(bank/('camera-'+s)) for s in ('8571', '9163')]
    eyes = [Capture(bank/s) for s in ('207', '819')]
    registered(full[0], [*full[1:], *early, *cameras, *eyes])
    if len({c.meta['film_seed'] for c in full+cameras+eyes}) != 7:
        raise ValueError('Need independent forward, camera and sky seeds')
    if any(c.size != full[0].size for c in full+early+cameras) or eyes[0].size != eyes[1].size:
        raise ValueError('Incompatible grids')
    if any(c.meta.get('camera_sun_first', 0) for c in cameras):
        raise ValueError('Missing first solar interactions')
    if len({c.meta['max_events'] for c in full+eyes}) != 1 or len(
            {c.meta['max_events'] for c in early+cameras}) != 1:
        raise ValueError('Mismatched path lengths')
    if (full[0].meta['sun']['launched'] != full[1].meta['sun']['launched']
            or cameras[0].meta['camera_sun_radii_deg'] != cameras[1].meta['camera_sun_radii_deg']
            or any(pair[0].meta['camera_sky']['spp'] != pair[1].meta['camera_sky']['spp']
                   for pair in (eyes, cameras))):
        raise ValueError('Need matched sample pairs')
    output = bank/'paths'
    output.mkdir(exist_ok=True)
    sky, _ = reconstruct(*(c.read('camera-sky') for c in eyes))
    sky = resize(sky, full[0].size) * (np.asarray(sky_rgb)/full[0].meta['light']['sky_rgb'])
    # The two forward sets and the independent holdout are disjoint. Keep
    # the late estimate fixed throughout the camera angle sensitivity test.
    late = [later(f, e, 1) for f, e in zip(full, early)]
    low, bands = filtered_pair(late[:2])
    y = low @ LUMINANCE_WEIGHTS
    report = dict(late_mean=low.mean((0, 1)).tolist(), late_bands=bands, early={},
                  late_occupied_pixels=[int(np.count_nonzero(s[..., 1])) for s in late],
                  late_relative_detail=float((y-gaussian_blur(y, 6)).std()/y.mean()),
                  late_detector_deg=full[0].meta['sun']['cones'][1]['radius_degrees'],
                  heldout_late_mean=late[2].mean((0, 1)).tolist())
    if middle:
        report['middle'] = inspect_middle(bank, full, early, cameras, eyes, low, sky, psf, exposure)
    truth = sum(early[2].read('sun-cone0-'+name) for name in
                ('first', 'single-transmission', 'other')) @ LUMINANCE_WEIGHTS
    report['heldout_early_mean'] = float(truth.mean())
    # Finite angular averages at opposite ends of a light path differ.
    # Compare every source width to the same held-out narrow detector.
    for i, angle in enumerate(cameras[0].meta['camera_sun_radii_deg']):
        shots = [c.read(f'camera-sun{i}') for c in cameras]
        short = (shots[0]+shots[1])/2
        total = short + low + sky
        tag = f'{angle:g}'
        save(output/f'source-{tag}', gaussian_blur(total, psf), exposure)
        # Compare each separate repeat against a spatially constant predictor
        # of the same energy. The holdout never affects the render.
        gains = {}
        for step in (1, 2, 4, 8):
            obs = block_mean(truth, step)
            estimates = [block_mean(s @ LUMINANCE_WEIGHTS, step) for s in shots]
            gains[step] = [float(np.mean((obs-x.mean())**2 - (obs-x)**2)) for x in estimates]
        report['early'][tag] = dict(mean=short.mean((0, 1)).tolist(), **detail_power(shots, psf),
            narrow_mse_gain_over_uniform=gains)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, nargs='?', default=Path('lab/out/powder-pairs'))
    root = parser.parse_args().root
    parameters = json.loads((root/'deposited/guided1/report.json').read_text())
    sky = json.loads((root/'deposited/scales.json').read_text())['sky_rgb']
    report = dict(sky_rgb=sky, exposure=parameters['exposure'], psf=parameters['psf'])
    banks = ['deposited', 'facets', 'grazing']
    controls = [Capture(root/b/'1223').meta for b in banks]
    for key in ('image', 'light', 'crest', 'tail'):
        if any(c[key] != controls[0][key] for c in controls[1:]):
            raise ValueError(f'Uncontrolled change to {key}')
    if controls[0]['camera'] != controls[1]['camera']:
        raise ValueError('Camera changed between grain shapes')
    if dict(controls[0]['camera'], view_zenith=76.) != controls[2]['camera']:
        raise ValueError('Expected the same bank at 14° elevation')
    for bank in banks:
        report[bank] = trace_bank(root/bank, sky, report['psf'], report['exposure'],
                                  middle=bank == 'deposited')
    photo = Image.open(PHOTO).convert('RGB')
    near = photo.crop(SHOULDER)
    previous = Image.open(root/'deposited/guided1/open-shade.png')
    report['photo'] = describe(near)
    report['second_photo_crop'] = describe(photo.crop((2160, 1700, 2664, 2036)))
    report['previous'] = describe(previous)
    for tag in report['deposited']['early']:
        panels = [('Photograph 09', near)]
        for bank, name in zip(banks, ('Round clusters', 'Hexagonal prisms', 'Round clusters at 14°')):
            image = Image.open(root/bank/'paths'/f'source-{tag}.png')
            report[bank]['early'][tag]['display'] = describe(image)
            panels.append((name, image))
        title = f'Grain shape under a {tag}° radius source for short paths'
        scale_board(root/f'grains-{tag}.png', title, panels[:3])
        scale_board(root/f'angles-{tag}.png', f'Camera elevation, {tag}° radius source for short paths',
                    [panels[0], ('Round clusters at 20°', panels[1][1]), panels[3]])
        extended = Image.open(root/'deposited/paths'/f'middle-{tag}.png')
        report['deposited']['middle']['sources'][tag]['display'] = describe(extended)
        scale_board(root/f'paths-{tag}.png', f'Light between grains, {tag}° source radius on camera paths',
                    [panels[0], ('Previous reconstruction', previous), ('Camera through 32 interactions', extended)])
    (root/'paths.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
