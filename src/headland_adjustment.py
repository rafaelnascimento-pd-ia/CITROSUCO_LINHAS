"""Adjust the ends of a single mission and validate against the JAV Inspector."""

import importlib
from itertools import product

import geopandas as gpd
import numpy as np
from shapely import get_coordinates
from shapely.geometry import LineString
from shapely.strtree import STRtree

from src.interrows import _load_turn_inspector, _trim_row, _turn_statuses


def adjust_headlands(rows, border, route, logger=print):
    """Return final rows and a report. Commit only improvements on the same turns."""
    api, error = _load_turn_inspector()
    if api is None:
        raise RuntimeError(error)
    inspection = importlib.import_module('plan_inspector.inspection')
    source_type = importlib.import_module('plan_inspector.plot').SourceInfo
    extra_layer = importlib.import_module('plan_inspector.extras').ExtraLayer
    profile = api['load_profile']('arbus_4000')
    polygon = border.geometry.iloc[0] if len(border) == 1 else None
    if polygon is not None and polygon.geom_type == 'MultiPolygon' and len(polygon.geoms) == 1:
        polygon = polygon.geoms[0]
    if (polygon is None or polygon.geom_type != 'Polygon' or not polygon.is_valid
            or len(rows) < 3 or not rows.geom_type.eq('LineString').all()
            or route.empty or not route.geom_type.eq('LineString').all()):
        return rows, ['Ajuste indisponível: requer uma bordadura válida e linhas e rota contínuas.']

    def span(geometries):
        z = get_coordinates(geometries, include_z=True)[:, 2]
        return (float(z.min()), float(z.max())) if len(z) and np.isfinite(z).all() else None

    border_z = span([polygon])
    route_z = span(list(route.geometry))
    if any(value is None for value in (border_z, route_z, span(list(rows.geometry)))):
        return rows, ['Ajuste indisponível: camada com altitude ausente ou não finita.']

    rings = [np.asarray(ring.coords)[:, :2] for ring in (polygon.exterior, *polygon.interiors)]
    orders = rows['line_order'].tolist()
    plot_type, row_type = api['Plot'], api['Row']
    initial = plot_type.from_lonlat(rings, [
        row_type(fid=i, coords=np.asarray(line.coords)[:, :2], line_order=orders[i])
        for i, line in enumerate(rows.geometry)
    ])
    epsg = (32700 if initial.is_south else 32600) + initial.utm_zone
    metric = rows.to_crs(epsg)
    domain = gpd.GeoSeries([polygon], crs=border.crs).to_crs(epsg).iloc[0].buffer(0.00001)
    route_info = extra_layer(
        tuple(np.asarray(line.coords)[:, :2] for line in route.to_crs(epsg).geometry),
        4326, 'WGS 84', False, True, route_z, encoding='utf-8',
    )
    fids = [row.fid for row in initial.rows]
    rank_by_fid = {fid: rank for rank, fid in enumerate(fids)}
    originals = [metric.geometry.iloc[fid] for fid in fids]
    reversed_rows = [
        (np.asarray(line.coords[-1][:2]) - line.coords[0][:2]) @ initial.axis < 0
        for line in originals
    ]
    originals = [line.reverse() if reverse else line
                 for line, reverse in zip(originals, reversed_rows)]

    def as_lonlat(lines):
        return gpd.GeoSeries(lines, crs=epsg).to_crs(rows.crs)

    def build_plot(lines):
        source = source_type(4326, 4326, 'WGS 84', 'WGS 84', True, True,
                             border_z, span(lines), border_encoding='utf-8', rows_encoding='utf-8')
        return plot_type.from_lonlat(rings, [
            row_type(fid=fid, coords=np.asarray(line.coords)[:, :2], line_order=orders[fid])
            for fid, line in zip(fids, as_lonlat(lines))
        ], source=source)

    def turn_key(plot, turn):
        return plot.rows[turn.from_rank].fid, plot.rows[turn.to_rank].fid, turn.headland

    def statuses(result):
        return {turn_key(result.plot, t.realignment.turn): t for t in result.results}

    def good(turn):
        return turn.status is api['TurnStatus'].SAFE and not turn.body_outside

    def valid(lines):
        if any(not line.has_z or line.is_empty or not line.is_simple or line.length < 20.0
               or len(line.coords) > 80 or not domain.covers(line)
               for line in lines):
            return False
        pairs = STRtree(lines).query(lines, predicate='intersects')
        return not np.any(pairs[0] != pairs[1])

    def evaluate(lines, plot=None):
        return inspection.run_inspection(plot if plot is not None else build_plot(lines),
                                         profile, route=route_info)

    def findings(result):
        return {(item.code, item.rows, item.severity) for item in result.findings}

    def improves(before, after):
        old, new = statuses(before), statuses(after)
        if not old or old.keys() != new.keys() or not findings(after) <= findings(before):
            return False
        if any((good(old[key]) and not good(item)) or
               (old[key].status is not api['TurnStatus'].UNSAFE
                and item.status is api['TurnStatus'].UNSAFE)
               or (not old[key].body_outside and item.body_outside)
               for key, item in new.items()):
            return False
        return (sum(map(good, new.values())) > sum(map(good, old.values()))
                or findings(after) < findings(before))

    logger('[Cabeceiras] Validando a geometria original com o Inspector.')
    baseline = evaluate(originals)
    accepted, result = originals, baseline
    start_values = np.array([r.coords[0] @ initial.axis for r in initial.rows])
    end_values = np.array([r.coords[-1] @ initial.axis for r in initial.rows])
    offsets = initial.offsets

    def slopes(values):
        return [
            np.polyfit(offsets[max(i-1, 0):i+2], values[max(i-1, 0):i+2], 1)[0]
            if np.ptp(offsets[max(i-1, 0):i+2]) > 1e-6 else 0.
            for i in range(len(values))
        ]

    logger('[Cabeceiras] Testando recuo e ajuste da direção com todas as manobras.')
    start_slopes, end_slopes = slopes(start_values), slopes(end_values)
    candidate = []
    for original, slope_start, slope_end in zip(originals, start_slopes, end_slopes):
        cut = _trim_row(original, 4., original.length - 4.) if original.length >= 28.05 else original
        if cut.length <= 20.05 or cut is original:
            candidate.append(cut)
            continue
        coords = np.asarray(cut.coords)
        middle = _trim_row(cut, 10., cut.length - 10.)
        first = np.array(cut.interpolate(4.5).coords[0])
        last = np.array(cut.interpolate(cut.length - 4.5).coords[0])
        first[:2] -= initial.across * np.clip(slope_start * 4.5 * 1.35, -1.25, 1.25)
        last[:2] += initial.across * np.clip(slope_end * 4.5 * 1.35, -1.25, 1.25)
        candidate.append(LineString([coords[0], first, *middle.coords, last, coords[-1]]))

    if valid(candidate):
        checked = evaluate(candidate)
        if improves(result, checked):
            accepted, result = candidate, checked
            logger(f'[Cabeceiras] Ajuste geral aceito: {sum(map(good, statuses(result).values()))} '
                   f'de {len(result.results)} manobras aprovadas.')

    # Refine the few remaining skips. Try shifting one end first, then move
    # all three ends together. The full Inspector confirms every accepted move.
    if accepted is not originals:
        for _ in range(8):
            active = statuses(result)
            pairs = sorted({(min(a, b), max(a, b), side) for (a, b, side), turn in active.items()
                            if not good(turn) and turn.realignment.turn.skip == 1})
            changed = False
            for a, b, side in pairs:
                lo, hi = sorted((rank_by_fid[a], rank_by_fid[b]))
                if hi - lo != 2:
                    continue
                # The outward test stays behind the original tip.
                options = [((i,), distance) for i in (lo+1, lo, hi)
                           for distance in (-2., -1., 1., 2., 3., 4.)]
                options += [(tuple(range(lo, hi+1)), distance) for distance in (1., 2., 3., 4.)]
                needed = [key for key in ((a, b, side), (b, a, side))
                          if key in active and not good(active[key])]
                for ranks, distance in options:
                    trial = accepted.copy()
                    for rank in ranks:
                        coords = np.asarray(trial[rank].coords).copy()
                        end = 0 if side == 0 else -1
                        coords[end, :2] += distance * initial.axis * (1 if side == 0 else -1)
                        advance = (coords[end, :2] - originals[rank].coords[end][:2]) @ initial.axis
                        if (advance if side == 0 else -advance) < -0.01:
                            break
                        trial[rank] = LineString(coords)
                    else:
                        if not valid(trial):
                            continue
                        plot = build_plot(trial)
                        subset, _, _ = _turn_statuses(
                            api, plot, profile, only_keys=set(needed),
                        )
                        if not all(key in subset and good(subset[key]) for key in needed):
                            continue
                        checked = evaluate(trial, plot)
                        if improves(result, checked):
                            accepted, result = trial, checked
                            changed = True
                            logger(f'[Cabeceiras] Ajuste local aceito na cabeceira {side}.')
                            break
                if changed:
                    break
            if not changed:
                break

    # For isolated skips, the intermediate row can block the turn even if
    # neither of the two rows used by the turn needs a large adjustment.
    pending = {key: turn for key, turn in statuses(result).items() if not good(turn)}
    pairs = sorted({(min(a, b), max(a, b), side) for (a, b, side), turn in pending.items()
                    if turn.status is api['TurnStatus'].UNSURE
                    and turn.realignment.turn.skip == 1
                    and turn.reason == 'a trajetória passa pela área das linhas'})
    if pairs and len(pending) <= 4:
        # Check up to 3 m per endpoint in order of total cut. This keeps
        # the search local and prefers retaining the most line length.
        cuts = sorted(product(np.arange(0., 3.01, .5), repeat=3), key=sum)[1:]
        for a, b, side in pairs:
            active = statuses(result)
            needed = {key for key in ((a, b, side), (b, a, side)) if key in active}
            if not any(not good(active[key]) for key in needed):
                continue
            ranks = {row.fid: index for index, row in enumerate(result.plot.rows)}
            left, right = sorted((ranks[a], ranks[b]))
            if right - left != 2:
                continue
            original_ranks = [rank_by_fid[row.fid] for row in result.plot.rows[left:right+1]]
            for distances in cuts:
                trial = accepted.copy()
                for rank, distance in zip(original_ranks, distances):
                    line = accepted[rank]
                    if not distance:
                        continue
                    if line.length - distance < 20.0:
                        break
                    trial[rank] = (_trim_row(line, distance, line.length) if side == 0
                                   else _trim_row(line, 0., line.length - distance))
                else:
                    if not valid(trial):
                        continue
                    plot = build_plot(trial)
                    subset, _, _ = _turn_statuses(api, plot, profile, only_keys=needed)
                    if not all(key in subset and good(subset[key]) for key in needed):
                        continue
                    checked = evaluate(trial, plot)
                    if improves(result, checked):
                        accepted, result = trial, checked
                        description = ', '.join(
                            f'linha {fids[rank] + 1}: {distance:.2f} m'
                            for rank, distance in zip(original_ranks, distances) if distance
                        )
                        logger(f'[Cabeceiras] Recuos aceitos na cabeceira {side}: {description}.')
                        break

    before, after = statuses(baseline), statuses(result)
    summary = (f'Manobras aprovadas: {sum(map(good, before.values()))} → '
               f'{sum(map(good, after.values()))} de {len(after)}. '
               f'Achados nos dados e no realinhamento: {len(baseline.findings)} → {len(result.findings)}.')
    logger(f'[Cabeceiras] {summary}')
    messages = [summary]
    messages.extend(f'{a + 1} → {b + 1}, cabeceira {side}: {item.status.value}; {item.reason}.'
                    for (a, b, side), item in after.items() if not good(item))
    messages.extend(f'{item.code}: {item.message}' for item in result.findings)
    if accepted is originals:
        return rows, messages
    output = rows.copy()
    final = [None] * len(rows)
    for fid, geometry, reverse in zip(fids, as_lonlat(accepted), reversed_rows):
        final[fid] = geometry.reverse() if reverse else geometry
    output.geometry = gpd.GeoSeries(final, index=rows.index, crs=rows.crs)
    for index, column in enumerate(('X', 'Y', 'Z')):
        output[column] = [geometry.coords[0][index] for geometry in output.geometry]
    return output, messages
