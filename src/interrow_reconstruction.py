"""Reconstruct complete interrows in coherent, approximately straight fields.

Input is planting-row centres, never interrows unless input_kind='interrows'.
That distinction changes the grid phase by half a spacing. Curved/mixed blocks
are explicitly declined, so the caller can keep the local curved-row method.
All geometry is clipped to the supplied field, including its holes.
"""
import math
from dataclasses import dataclass

import numpy as np
from shapely import get_coordinates, length as geometry_length, line_interpolate_point
from shapely.geometry import LineString


@dataclass(frozen=True)
class InterrowOptions:
    completion_mode: str = 'complete'
    spacing_m: float | None = None
    input_kind: str = 'rows'
    min_row_spacing: float = 4.
    max_row_spacing: float = 8.5
    boundary_margin_m: float = 1.65
    max_deviation_m: float = 1.25
    exclusion_margin_m: float = .3
    sample_step: float = .5
    tangent_window: float = 1.
    max_tangent_angle: float = 65.
    recovery_tangent_angle: float = 85.
    max_bridge_gap: float = .75
    max_spacing_jump: float | None = None
    min_points_per_segment: int = 6
    min_segment_length: float = 10.
    extend_to_boundary: bool = False


DEFAULTS = InterrowOptions()


def _observations(samples, across, max_deviation):
    observed = []
    for i, length, xy, _ in samples:
        normal = xy @ across
        position = float(np.median(normal))
        if np.quantile(abs(normal - position), .95) <= max_deviation:
            observed.append((position, length, i))
    return observed


def _fit_periodic_grid(centers, weights, theta, periods):
    """Search coarse bearings, then refine the three strongest neighbourhoods.

    All original spacing candidates and the original fine angular grid are
    retained. Long fields automatically use the fine grid to resolve narrow
    peaks. Arrays are bounded to one bearing at a time.
    """
    angles = np.linspace(theta - np.radians(2), theta + np.radians(2), 81)
    span = float(np.ptp(centers @ np.array([np.cos(theta), np.sin(theta)])))
    fine_step = angles[1] - angles[0]
    stride = max(1, min(4, int(float(np.min(periods)) / max(2 * span * fine_step, 1e-12))))
    scores = {}
    total = weights.sum()

    def evaluate(indices):
        for i in sorted(indices):
            if i in scores:
                continue
            normal = np.array([-np.sin(angles[i]), np.cos(angles[i])])
            values = centers @ normal
            phases = np.exp(2j * np.pi * (values[:, None] - values[0]) / periods)
            consensus = (phases * weights[:, None]).sum(axis=0) / total
            best = int(np.argmax(abs(consensus)))
            scores[i] = (float(abs(consensus[best])), float(periods[best]))

    coarse = sorted(set(range(0, len(angles), stride)) | {len(angles)-1})
    evaluate(coarse)
    peaks = sorted(coarse, key=lambda i: scores[i][0], reverse=True)[:3]
    evaluate({j for i in peaks for j in range(max(0, i-stride+1), min(len(angles), i+stride))})
    if max(score for score, _ in scores.values()) < .55:
        evaluate(range(len(angles)))
    # Preserve the exhaustive search's tie-breaking order.
    best = max(sorted(scores), key=lambda i: scores[i][0])
    return scores[best][0], angles[best], scores[best][1]


def line_parts(geometry):
    if geometry is None or geometry.is_empty:
        return []
    if geometry.geom_type == 'LineString':
        return [geometry]
    return [part for child in getattr(geometry, 'geoms', []) for part in line_parts(child)]


def reconstruct_block(lines, domain, *, min_spacing=DEFAULTS.min_row_spacing, max_spacing=DEFAULTS.max_row_spacing,
                      spacing_m=DEFAULTS.spacing_m, input_kind=DEFAULTS.input_kind, boundary_margin_m=DEFAULTS.boundary_margin_m,
                      min_length_m=DEFAULTS.min_segment_length, angle_tolerance_deg=12., max_deviation_m=DEFAULTS.max_deviation_m,
                      max_output_lines=10000):
    """Return (records, diagnostics); records=None requests curved fallback.

    Each record carries source indices relative to ``lines``. Missing rows are
    interpolated between supported row positions; boundary positions continue
    the measured spacing. A single reference requires an explicit spacing.
    """
    if input_kind not in ('rows', 'interrows'):
        raise ValueError('input_kind deve ser rows ou interrows.')
    if not 0 < min_spacing < max_spacing:
        raise ValueError('Espaçamento exige 0 < mínimo < máximo.')
    if spacing_m is not None and (not np.isfinite(spacing_m) or not min_spacing <= spacing_m <= max_spacing):
        raise ValueError('spacing_m deve estar dentro da faixa de espaçamento.')
    for name, value in [('boundary_margin_m', boundary_margin_m), ('min_length_m', min_length_m),
                        ('max_deviation_m', max_deviation_m)]:
        if not np.isfinite(value) or value < 0 or (name != 'boundary_margin_m' and value == 0):
            raise ValueError(f'{name} inválido.')
    if not 0 < angle_tolerance_deg < 45 or max_output_lines < 1:
        raise ValueError('Ângulo ou limite de linhas inválido.')
    diagnostic = {'method': 'reconstruction', 'input_kind': input_kind}

    def decline(reason):
        diagnostic.update(method='local_fallback', reason=reason)
        return None, diagnostic

    if domain is None or domain.is_empty:
        return decline('Reconstrução exige limite do talhão.')
    if not domain.is_valid:
        raise ValueError('Limite do talhão inválido.')
    if domain.geom_type != 'Polygon':
        return decline('Processar separadamente cada componente do talhão.')
    lengths = geometry_length(np.asarray(lines, dtype=object))
    valid = [(i, lines[i], float(lengths[i])) for i in np.flatnonzero(lengths >= min_length_m)]
    if not valid:
        return decline('Nenhuma linha de referência utilizável.')
    origin = np.array(domain.centroid.coords[0])
    samples = []
    for i, line, length in valid:
        distances = np.linspace(0, length, min(128, max(8, math.ceil(length / 4))))
        xy = get_coordinates(line_interpolate_point(line, distances)) - origin
        centered = xy - xy.mean(axis=0)
        _, vectors = np.linalg.eigh(centered.T @ centered)
        direction = vectors[:, -1]
        angle = math.atan2(direction[1], direction[0])
        samples.append((i, length, xy, angle))
    # Axial angles ignore digitizing direction. Seed on the longest reference
    # to avoid averaging two different planting directions into a false one.
    seed = max(samples, key=lambda item: item[1])[3]
    delta = lambda a, b: abs((a - b + np.pi / 2) % np.pi - np.pi / 2)
    compatible = [item for item in samples if delta(item[3], seed) <= np.radians(angle_tolerance_deg)]
    total_support = sum(item[1] for item in samples)
    if sum(item[1] for item in compatible) < .85 * total_support:
        return decline('Direções conflitantes; separar o plantio antes de reconstruir.')
    # Short skeleton fragments often lean toward individual tree crowns. Use
    # the sustained references for bearing, while keeping all compatible
    # fragments as evidence for row positions and measured spacing.
    longest = max(item[1] for item in compatible)
    bearing_references = [item for item in compatible if item[1] >= .6 * longest]
    z = sum(item[1] * np.exp(2j * item[3]) for item in bearing_references)
    theta = np.angle(z) / 2
    along = np.array([np.cos(theta), np.sin(theta)])
    across = np.array([-along[1], along[0]])
    observed = _observations(compatible, across, max_deviation_m)
    support = sum(item[1] for item in observed)
    diagnostic['straight_support_fraction'] = support / total_support
    if support < .8 * total_support:
        return decline('Curvatura ou divergência acima da tolerância de reconstrução.')
    # Fragments from the same row are grouped, not counted as extra rows.
    observed.sort()
    clusters = []
    for position, weight, source in observed:
        if clusters and position - clusters[-1]['position'] < min_spacing * .45:
            cluster = clusters[-1]
            cluster['position'] = (cluster['position'] * cluster['weight'] + position * weight) / (cluster['weight'] + weight)
            cluster['weight'] += weight
            if weight > cluster['longest']:
                cluster.update(source=source, longest=weight)
        else:
            clusters.append(dict(position=position, weight=weight, source=source, longest=weight))
    if len(clusters) > 1:
        # Discard isolated tiny fragments that cannot establish another row.
        threshold = .2 * float(np.median([c['weight'] for c in clusters]))
        clusters = [c for c in clusters if c['weight'] >= threshold]
    positions = np.array([c['position'] for c in clusters])
    gaps = np.diff(positions)
    if len(gaps) and (gaps < min_spacing * .9).any():
        # Jagged detections can leave two apparent row positions for one
        # physical row. Fit a periodic consensus, weighted by actual support,
        # rather than interpreting every fragment as an independent row.
        weights = np.array([w for _, w, _ in observed])
        trial = (np.array([spacing_m], dtype=float) if spacing_m is not None
                 else np.linspace(min_spacing, max_spacing, max(2, math.ceil((max_spacing-min_spacing)/.01)+1)))
        # Refine bearing and spacing jointly. A fraction of a degree of bias
        # in short fragments otherwise destroys periodicity over a long field.
        xy_by_source = {i: xy for i, _, xy, _ in compatible}
        centers = np.array([np.median(xy_by_source[i], axis=0) for _, _, i in observed])
        score, theta, period = _fit_periodic_grid(centers, weights, theta, trial)
        diagnostic['periodic_support'] = score
        if score < .55:
            return decline('Fileiras ambíguas sem consenso de espaçamento suficiente.')
        along = np.array([np.cos(theta), np.sin(theta)])
        across = np.array([-along[1], along[0]])
        observed = _observations(compatible, across, max_deviation_m)
        if sum(w for _, w, _ in observed) < .8 * total_support:
            return decline('Referências curvas após refinamento da direção.')
        values = np.array([p for p, _, _ in observed])
        weights = np.array([w for _, w, _ in observed])
        consensus = np.sum(weights * np.exp(2j*np.pi*(values-values[0])/period)) / weights.sum()
        phase = values[0] + float(np.angle(consensus)) * period / (2*np.pi)
        ids = np.rint((values - phase) / period).astype(int)
        residual = abs(values - (phase + ids * period))
        good = residual <= period * .25
        if weights[good].sum() < .75 * weights.sum():
            return decline('Excesso de fragmentos fora da sequência de plantio.')
        clusters = []
        for row_id in sorted(set(ids[good])):
            selected = np.flatnonzero(good & (ids == row_id))
            longest = max(selected, key=lambda k: observed[k][1])
            clusters.append(dict(position=float(np.average(values[selected], weights=weights[selected])),
                                 weight=float(weights[selected].sum()), source=observed[longest][2],
                                 longest=observed[longest][1]))
        positions = np.array([c['position'] for c in clusters])
        gaps = np.diff(positions)
    plausible = gaps[(gaps >= min_spacing) & (gaps <= max_spacing)]
    if spacing_m is None:
        if not len(plausible):
            return decline('Sem vizinhas para medir espaçamento; informe spacing_m para uma referência única.')
        spacing = float(np.median(plausible))
    else:
        spacing = float(spacing_m)
    diagnostic.update(spacing_m=spacing, reference_rows=len(clusters), angle_deg=float(np.degrees(theta)))
    if len(gaps) and (gaps < min_spacing * .75).any():
        return decline('Fileiras ambíguas ou duplicadas após agrupamento.')
    # Preserve measured local variation; only insert missing positions between
    # supported rows. Merely enlarging a neighbour radius would yield one
    # misplaced midpoint over a gap that needs several separate interrows.
    grid = [(c['position'], c['source'], False) for c in clusters[:1]]
    for a, b in zip(clusters, clusters[1:]):
        gap = b['position'] - a['position']
        intervals = max(1, int(round(gap / spacing)))
        local_spacing = gap / intervals
        if not min_spacing * .85 <= local_spacing <= max_spacing * 1.15:
            return decline('Espaçamento local incompatível com as referências.')
        if intervals > max_output_lines:
            raise ValueError('Reconstrução excede max_output_lines.')
        for k in range(1, intervals):
            grid.append((a['position'] + gap * k / intervals, a['source'], True))
        grid.append((b['position'], b['source'], False))
    allowed = domain.buffer(-boundary_margin_m) if boundary_margin_m else domain
    if allowed.is_empty:
        return [], dict(diagnostic, generated=0)
    # Polygon rings bound the search, not endpoints of truncated detections.
    ring = np.array(domain.exterior.coords)[:, :2] - origin
    lower, upper = float((ring @ across).min()), float((ring @ across).max())
    low_along, high_along = float((ring @ along).min()), float((ring @ along).max())
    if (upper - lower) / spacing > max_output_lines:
        raise ValueError('Reconstrução excede max_output_lines; confira CRS e espaçamento.')
    first, last = grid[0], grid[-1]
    # One extra virtual planting row supports the outermost interrow. Only
    # interrows inside the permitted polygon survive clipping below.
    before = [(first[0]-spacing*k, first[1], True)
              for k in range(int(math.ceil((first[0]-lower)/spacing))+1, 0, -1)]
    after = [(last[0]+spacing*k, last[1], True)
             for k in range(1, int(math.ceil((upper-last[0])/spacing))+2)]
    grid = before + grid + after
    candidates = []
    if input_kind == 'rows':
        for a, b in zip(grid, grid[1:]):
            candidates.append(((a[0] + b[0]) / 2, a[1], b[1], a[2] or b[2]))
    else:
        candidates = [(a[0], a[1], a[1], a[2]) for a in grid]
    records = []
    for position, source_a, source_b, inferred in candidates:
        if position < lower or position > upper:
            continue
        line = LineString([origin + along * (low_along - spacing) + across * position,
                           origin + along * (high_along + spacing) + across * position])
        for part in line_parts(line.intersection(allowed)):
            if part.length < min_length_m:
                continue
            if len(records) >= max_output_lines:
                raise ValueError('Reconstrução excede max_output_lines.')
            records.append(dict(geometry=part, source_a=int(source_a), source_b=int(source_b),
                                spacing_m=spacing, method='INFERRED' if inferred else 'REFERENCE'))
    diagnostic.update(generated=len(records), inferred=sum(r['method'] == 'INFERRED' for r in records))
    return records, diagnostic
