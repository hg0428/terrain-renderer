"""Native 09 texture comparison. The reference is only read after reconstruction."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from reconstruct import Capture, LUMINANCE_WEIGHTS, display_image, gaussian_blur, save
from refstudy.color import linearize_srgb

PHOTO = Path(__file__).resolve().parents[2] / 'reference-images/real-snow/core-references/09-soft-fresh-drift-mounds.jpg'
BANK_BOX = (55, 120, 315, 240)
LIT_BOX = (55, 24, 315, 144)
PHOTO_BOX = (1600, 800, 1860, 920)
SHOULDER = (2560, 1400, 3064, 1736)
INTERIOR = (24, 24, 480, 312)


def texture(image, box):
    # Include a filter halo without processing the entire reference photograph.
    x, y, right, bottom = box
    halo = 24
    patch = image.crop((x-halo, y-halo, right+halo, bottom+halo))
    radiance = linearize_srgb(np.asarray(patch.convert('RGB'))) @ LUMINANCE_WEIGHTS
    residual = (radiance / gaussian_blur(radiance, 6) - 1)[halo:-halo, halo:-halo]
    # Measure the footprint of bright groups without fitting an orientation.
    # Average the covariance at equal radii. Padding prevents wraparound.
    h, w = residual.shape
    padded = (2*h, 2*w)
    spectrum = np.fft.rfft2(residual-residual.mean(), s=padded)
    corr = np.fft.irfft2(abs(spectrum)**2, s=padded)
    offsets = np.arange(-6, 7)
    dy, dx = np.meshgrid(offsets, offsets, indexing='ij')
    cov = corr[dy, dx] / ((h-abs(dy))*(w-abs(dx)))
    radius = np.rint(np.hypot(dy, dx))
    profile = [float(cov[radius == i].mean()/cov[6, 6]) if cov[6, 6] else None
               for i in range(1, 7)]
    return dict(box=box, mean_rgb=np.asarray(image.crop(box)).mean((0, 1)).tolist(),
                rms=float(np.sqrt(np.mean(residual**2))),
                percentiles_1_50_99=np.percentile(residual, [1, 50, 99]).tolist(),
                autocorrelation_px_1_to_6=profile)


def evaluate(root):
    holdout = Capture(root/'29105')
    truth = holdout.broad('sun', 0) @ LUMINANCE_WEIGHTS

    def film(folder, name):
        data = np.fromfile(folder/f'{name}.radiance.f32', '<f4')
        return data.reshape(*truth.shape, 4)[..., :3] @ LUMINANCE_WEIGHTS

    # All angles compete against the SAME narrow detector. The absolute MSE
    # contains shot noise, which cancels in expectation in these differences.
    anchor = film(root/'guided0', 'pilot')
    baseline = (truth-anchor)**2
    rows = []
    for i in range(3):
        a, b = root/f'guided{i}', root/f'repeat{i}'
        reports = [json.loads((p/'report.json').read_text()) for p in (a, b)]
        for key in ('first', 'second', 'eye_sky', 'conditioned', 'holdout', 'psf', 'exposure', 'cone'):
            if reports[0][key] != reports[1][key]:
                raise ValueError(f'Guide repeat has different {key}')
        if reports[0]['guides'][0] != reports[1]['guides'][0]:
            raise ValueError('Repeat changed the geometry guide')
        guides = [Capture(Path(r['guides'][1])).meta for r in reports]
        if guides[0]['film_seed'] == guides[1]['film_seed']:
            raise ValueError('Repeat requires independent escape rays')
        pilot = film(a, 'pilot')
        sun = [film(p, 'sun') for p in (a, b)]
        # Test only the added detail. Common forward and geometry measurements
        # make this a sensitivity check, not a full independent reproduction.
        diff = [s-pilot for s in sun]
        high = [d-gaussian_blur(d, 6) for d in diff]
        rows.append(dict(
            detector_deg=round(reports[0]['angle_deg'], 3),
            narrow_mse_gain_pilot=float(np.mean(baseline-(truth-pilot)**2)),
            narrow_mse_gain=[float(np.mean(baseline-(truth-s)**2)) for s in sun],
            narrow_gain_over_same_angle_pilot={
                str(step): [float(np.mean(block_mean(truth-pilot, step)**2 -
                                          block_mean(truth-s, step)**2)) for s in sun]
                for step in (1, 2, 4, 8)},
            guide_repeat_corr=float(np.corrcoef(high[0].ravel(), high[1].ravel())[0, 1]),
            preview=texture(Image.open(a/'preview.png'), BANK_BOX),
            interior=texture(Image.open(a/'preview.png'), INTERIOR),
            lit=texture(Image.open(a/'preview.png'), LIT_BOX),
            without_disc_terms=texture(Image.open(a/'broad-preview.png'), BANK_BOX)))
    return rows


def canvas(width, height):
    result = Image.new('RGB', (width, height), '#131c27')
    draw = ImageDraw.Draw(result)

    def label(x, y, text, size=18):
        try:
            font = ImageFont.truetype('/System/Library/Fonts/Avenir Next.ttc', size)
        except OSError:
            font = ImageFont.load_default()
        draw.text((x, y), text, font=font, fill='#ecf2fc')

    return result, label


def detail(im):
    return im.crop((126, 84, 378, 252)).resize((504, 336), Image.Resampling.NEAREST)


def board(output, panels, subtitle, caption):
    rows = (len(panels)+1)//2
    result, label = canvas(1080, 122+396*rows)
    label(24, 14, 'Powder 09   /   Light between grains', 29)
    label(24, 60, subtitle)
    for index, (title, panel) in enumerate(panels):
        x, y = 24 + 528*(index % 2), 106 + 396*(index // 2)
        label(x, y, title)
        if isinstance(panel, Path):
            panel = Image.open(panel)
        if panel.size != (504, 336):
            raise ValueError('Expected a native 504 by 336 panel')
        result.paste(panel, (x, y+34))
    label(24, result.height-30, caption, 16)
    result.save(output)


def lens_study(folder, near):
    # Only vary the optical response. Always start from the same linear
    # samples, never from a display preview or from a previous lens setting.
    settings = json.loads((folder/'report.json').read_text())
    sharp = np.fromfile(folder/'sharp.radiance.f32', '<f4').reshape(336, 504, 4)
    panels = [('Photograph 09   /   Shoulder', near)]
    metrics = {}
    for sigma in (settings['psf'], .85, 1.1):
        path = folder/f'lens-{sigma:g}px.png'
        save(path, gaussian_blur(sharp[..., :3].astype(float), sigma), settings['exposure'])
        metrics[str(sigma)] = texture(Image.open(path), INTERIOR)
        panels.append((f'Offline trace   /   Lens sigma {sigma:g} px', path))
    board(folder/'lens.png', panels,
          'Single mound at three optical widths. The photograph is shown at its original pixel size.',
          'All three renders use the same linear radiance and exposure. The photographic lens response is unknown.')
    return metrics


def open_shade(folder, photo, source_rgb=None):
    """Estimate one uniform sky source from a separate open-shadow region.

    Invert the lab display curve under the hypothesis that open shade sees
    sky alone. The unknown photographic response and bounced light limit
    this estimate. Retain the fixed-sky reconstruction for every comparison.
    """
    settings = json.loads((folder/'report.json').read_text())
    source = Capture(Path(settings['eye_sky'][0]))
    exposure = settings['exposure']
    sample = (900, 1500, 1300, 1700)
    shade = linearize_srgb(np.asarray(photo.crop(sample))).mean((0, 1))
    radiance = -np.log1p(-shade)/exposure

    def film(name):
        data = np.fromfile(folder/f'{name}.radiance.f32', '<f4')
        return data.reshape(336, 504, 4)[..., :3].astype(float)

    # Uniform sky is linear in the incident RGB. Reuse the eye path weights
    # with a single illumination vector. No position-dependent photo data.
    throughput = film('sky') / np.asarray(source.meta['light']['sky_rgb'])
    sky = radiance / throughput.mean((0, 1)) if source_rgb is None else np.asarray(source_rgb)
    light = film('sun') + film('conditioned') + throughput*sky
    path = folder/'open-shade.png'
    save(path, gaussian_blur(light, settings['psf']), exposure)
    return dict(shade_box=sample, source_rgb=sky.tolist(), interior=texture(Image.open(path), INTERIOR))


def block_mean(film, stride):
    h, w = film.shape[:2]
    if h % stride or w % stride:
        raise ValueError('Grid must contain whole pixel footprints')
    return film.reshape(h//stride, stride, w//stride, stride, *film.shape[2:]).mean((1, 3))


def scales(image, box):
    # Preserve the same broad illumination field at every reduction. A new
    # blur on the smaller grid would move the cutoff in world space.
    rgb = linearize_srgb(np.asarray(image))
    luminance = rgb @ LUMINANCE_WEIGHTS
    local = gaussian_blur(luminance, 6)
    x, y, right, bottom = box
    measurements = {}
    for stride in (1, 2, 4, 8):
        a, b = [block_mean(f[y:bottom, x:right], stride) for f in (luminance, local)]
        residual = a/b - 1
        p90, p99 = np.percentile(residual, [90, 99])
        # Separate clustering from brightness. Condition on a top-decile
        # centre, then sample its eight neighbours with equal probability.
        bright = residual >= p90
        centres = bright[1:-1, 1:-1]
        neighbours = np.lib.stride_tricks.sliding_window_view(bright, (3, 3))
        adjacent = (neighbours[centres].sum(axis=(1, 2)) - 1) / 8
        measurements[str(stride)] = dict(rms=float(np.sqrt(np.mean(residual**2))),
                                         p90=float(p90), p99=float(p99),
                                         bright_neighbour=float(adjacent.mean()) if adjacent.size else None)
    return measurements


def by_illumination(image):
    """Separate differences within shadow and light from a framing change."""
    y = linearize_srgb(np.asarray(image)) @ LUMINANCE_WEIGHTS
    x0, y0, x1, y1 = INTERIOR
    crop = np.s_[y0:y1, x0:x1]
    mean = gaussian_blur(y, 6)[crop]
    residual = y[crop]/mean - 1
    rows = []
    for i in range(10):
        band = residual[(mean >= i/10) & (mean < (i+1)/10)]
        if band.size:
            rows.append(dict(low=i/10, high=(i+1)/10, count=band.size,
                             rms=float(np.sqrt(np.mean(band**2))),
                             percentiles_10_50_90_99=np.percentile(band, [10, 50, 90, 99]).tolist()))
    return rows


def layer_study(root, photo, grazing=False):
    before, after = ('deposited', 'grazing') if grazing else ('mound', 'deposited')
    old = root/before/'guided1'
    new = root/after/'guided1'
    control = Capture(root/before/'1223')
    trial = Capture(root/after/'1223')
    for key in ('image', 'medium', 'light', 'floor_mm', 'tail'):
        if control.meta[key] != trial.meta[key]:
            raise ValueError(f'Mismatched {key} in deposition comparison')
    camera = trial.meta['camera'].copy()
    crest = trial.meta['crest'].copy()
    if not crest['layer']:
        raise ValueError('Missing deposited layer')
    if grazing:
        camera['view_zenith'] = control.meta['camera']['view_zenith']
    else:
        crest['layer'] = None
    if control.meta['crest'] != crest or control.meta['camera'] != camera:
        raise ValueError('Unexpected camera or mound change')
    previous, current = [json.loads((p/'report.json').read_text()) for p in (old, new)]
    for key in ('angle_deg', 'exposure', 'psf'):
        if previous[key] != current[key]:
            raise ValueError(f'Mismatched {key} in deposition comparison')
    source = open_shade(root/'mound/guided1', photo)['source_rgb']
    if grazing:
        open_shade(old, photo, source)
    open_shade(new, photo, source)
    views = [photo.crop(SHOULDER), Image.open(old/'open-shade.png'), Image.open(new/'open-shade.png')]
    angles = [90 - c.meta['camera']['view_zenith'] for c in (control, trial)]
    names = ['Photograph 09', 'Previous mound', 'Deposited layer']
    if grazing:
        names = ['Photograph 09'] + [f'Deposited layer at {a:g}° elevation' for a in angles]
    summary = dict(sky_rgb=source, layer=trial.meta['crest']['layer'], elevations_deg=angles)
    for name, im in zip(names, views):
        summary[name] = dict(interior=texture(im, INTERIOR), scales=scales(im, INTERIOR),
                             by_illumination=by_illumination(im),
                             centre=scales(im, (128, 84, 376, 252)))
    scale_board(new/'scales.png', 'Grain groups at different scales', list(zip(names, views)))
    board(new/'detail.png', [('Photograph 09', views[0]), (names[2], views[2]),
          ('Photograph 09   /   Centre at 2×', detail(views[0])),
          ('Deposited layer   /   Centre at 2×', detail(views[2]))],
          'Native photograph and offline grain trace. Both lower panels use nearest-neighbour magnification.',
          'The simulation uses the previous 30.2 mm field and the same sky estimate. The scale of the photograph is unknown.')
    return summary


def scale_board(output, title, panels):
    result, label = canvas(20 + 524*len(panels), 1034)
    label(20, 12, 'Powder 09   /   '+title, 27)
    for i, (name, im) in enumerate(panels):
        x = 20 + i*524
        label(x, 61, name, 20)
        result.paste(im, (x, 95))
        label(x, 447, 'Centre enlarged 2×')
        result.paste(detail(im), (x, 480))
        offset = x
        for stride in (2, 4, 8):
            reduced = display_image(block_mean(linearize_srgb(np.asarray(im)), stride))
            label(offset, 823, f'1/{stride}', 15)
            result.paste(reduced, (offset, 846))
            offset += reduced.width+24
    result.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, nargs='?', default=Path('lab/out/powder-pairs'))
    study = parser.add_mutually_exclusive_group()
    study.add_argument('--layer', action='store_true', help='Compare the mound before and after accumulation')
    study.add_argument('--grazing', action='store_true', help='Compare elevations on the same layer')
    args = parser.parse_args()
    root = args.root
    photo = Image.open(PHOTO).convert('RGB')
    if args.layer or args.grazing:
        folder = root/('grazing' if args.grazing else 'deposited')
        report = layer_study(root, photo, args.grazing)
        report['validation'] = evaluate(folder)
        (folder/'scales.json').write_text(json.dumps(report, indent=2)+'\n')
        return
    near = photo.crop(SHOULDER)
    report = dict(photo=texture(photo, PHOTO_BOX), near=texture(near, INTERIOR),
                  second_shoulder=texture(photo.crop((2160, 1700, 2664, 2036)), INTERIOR))
    for bank in ('variable', 'soft', 'plain', 'mound'):
        report[bank] = evaluate(root/bank)
    for i, row in enumerate(report['mound']):
        angle = row['detector_deg']
        row['lens'] = lens_study(root/f'mound/guided{i}', near)
        row['open_shade'] = open_shade(root/f'mound/guided{i}', photo)
        def preview(bank):
            return root/bank/f'guided{i}'/'preview.png'
        close = [('Photograph 09   /   Shoulder', near),
                 ('Offline trace   /   Single mound, 30.2 mm field', preview('mound'))]
        subtitle = f'Native pixels, fixed exposure and lens across renders. The {angle:g}° detector applies only to scattered sunlight.'
        board(root/f'shoulder-{angle:g}.png', close, subtitle,
              'The photograph has unknown scale and focus. The simulation uses clustered ice grains and no surface ripples.')
        # Identical crop coordinates and nearest-neighbour magnification make
        # pixel clusters inspectable without adding a reconstruction filter.
        board(root/f'grain-{angle:g}.png', [
            ('Photograph 09   /   Shoulder', near),
            ('Offline trace   /   Sky estimated from open shade', root/f'mound/guided{i}/open-shade.png'),
            ('Photograph   /   Centre at 2×', detail(near)),
            ('Offline trace   /   Centre at 2×', detail(Image.open(root/f'mound/guided{i}/open-shade.png')))],
            'The lower panels enlarge the same 252 × 168 pixel region in each image. No interpolation.',
            'Only the uniform sky colour is estimated from a separate shadow in 09. The simulation uses a 30.2 mm field.')
        board(root/f'native-{angle:g}.png', close + [
            ('A   /   Original ripple height, 0.52 mm', preview('variable')),
            ('B   /   Reduced ripple height, 0.30 mm', preview('soft')),
            ('C   /   No ripples, same underlying bank', preview('plain')),
            ('D   /   Mound without the two direct glint terms', root/f'mound/guided{i}/broad-preview.png')],
            subtitle, 'A–C cover the same 80.6 mm field. D uses the single mound and omits first reflection and single-sphere transmission.')
    (root/'native.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
