"""Separate missions at transitions that cannot be safely validated."""

from collections import Counter
from dataclasses import replace
import importlib

import geopandas as gpd
import numpy as np
from shapely import get_coordinates
from shapely.geometry import LineString
from shapely.strtree import STRtree

from src.border_route import smooth_border_route
from src.interrows import _load_turn_inspector, _trim_row


def _aligned_sector_plan(rows, border, axis, epsg, headlands, max_trim, validate):
    """Find contiguous validated groups with the fewest missions, then least cut."""
    domain = border.to_crs(epsg).geometry.iloc[0].buffer(0.00001)
    source = list(rows.to_crs(epsg).geometry)
    reversed_lines = [(np.asarray(line.coords[-1][:2]) - line.coords[0][:2]) @ axis < 0
                      for line in source]
    chords = [LineString([line.coords[-1], line.coords[0]] if reverse
                         else [line.coords[0], line.coords[-1]])
              for line, reverse in zip(source, reversed_lines)]
    starts = np.array([np.asarray(line.coords[0][:2]) @ axis for line in chords])
    ends = np.array([np.asarray(line.coords[-1][:2]) @ axis for line in chords])
    if np.any(ends <= starts):
        return None
    n = len(rows)
    # For every suffix, keep only the best approved plan covering it.
    best = {n: (0, 0.0, [])}
    for first in range(n-2, -1, -1):
        for last in range(first+2, n+1):
            if last not in best:
                continue
            a, b = starts[first:last], ends[first:last]
            low = np.full(len(a), a.max()) if 0 in headlands else a
            high = np.full(len(b), b.min()) if 1 in headlands else b
            if np.any(high - low < 20.0):
                continue
            section = chords[first:last]
            lengths = np.array([line.length for line in section])
            start_cuts = lengths * (low - a) / (b - a)
            end_cuts = lengths * (b - high) / (b - a)
            if np.any(np.maximum(start_cuts, end_cuts) > max_trim):
                continue
            loss = float(sum(line.length for line in source[first:last])
                         - np.sum(lengths - start_cuts - end_cuts))
            count, suffix_loss, suffix_frames = best[last]
            score = (count + 1, loss + suffix_loss)
            if first in best and score >= best[first][:2]:
                continue
            lines = [_trim_row(line, start, line.length - end)
                     for line, start, end in zip(section, start_cuts, end_cuts)]
            if any(not domain.covers(line) for line in lines):
                continue
            pairs = STRtree(lines).query(lines, predicate='intersects')
            if np.any(pairs[0] != pairs[1]):
                continue
            frame = rows.iloc[first:last].copy().reset_index(drop=True)
            frame.geometry = gpd.GeoSeries([
                line.reverse() if reverse else line
                for line, reverse in zip(lines, reversed_lines[first:last])
            ], crs=epsg).to_crs(rows.crs)
            frame['line_order'] = range(1, len(frame)+1)
            for idx, column in enumerate(('X', 'Y', 'Z')):
                if column in frame:
                    frame[column] = [line.coords[0][idx] for line in frame.geometry]
            approved, count_turns, _ = validate(frame, first)
            if approved:
                best[first] = (*score, [(first, last, frame, count_turns, loss), *suffix_frames])
    return best[0][2] if 0 in best else None


def plan_distance_sectors(rows, border, route, max_route_vertices=80, alignment_max_trim_m=None):
    """Return audited sector frames and a common route, plus a diagnostic."""
    api, error = _load_turn_inspector()
    if api is None:
        raise RuntimeError(error)
    inspect = importlib.import_module('plan_inspector.inspection').run_inspection
    plot_module = importlib.import_module('plan_inspector.plot')
    extras = importlib.import_module('plan_inspector.extras')
    profile = api['load_profile']('arbus_4000')

    polygon = border.geometry.iloc[0] if len(border) == 1 else None
    if polygon is not None and polygon.geom_type == 'MultiPolygon' and len(polygon.geoms) == 1:
        polygon = polygon.geoms[0]
    if (polygon is None or polygon.geom_type != 'Polygon' or not polygon.is_valid
            or len(rows) < 4 or not rows.geom_type.eq('LineString').all()
            or route.empty or not route.geom_type.eq('LineString').all()):
        return None, ['Setorização indisponível para estas camadas.']

    def z_range(geometries):
        z = get_coordinates(geometries.array, include_z=True)[:, 2]
        return (float(z.min()), float(z.max())) if len(z) and np.isfinite(z).all() else None

    border_z, rows_z, route_z = (z_range(frame.geometry) for frame in (border, rows, route))
    if any(z is None for z in (border_z, rows_z, route_z)):
        return None, ['Setorização indisponível: altitude ausente ou não finita.']

    rings = [np.asarray(ring.coords)[:, :2] for ring in (polygon.exterior, *polygon.interiors)]
    source = replace(plot_module.SourceInfo.delivery_standard(), border_z_range=border_z,
                     rows_z_range=rows_z, border_encoding='utf-8', rows_encoding='utf-8')

    def plot_for(frame, first=0):
        return api['Plot'].from_lonlat(rings, [
            api['Row'](fid=first+i, coords=np.asarray(line.coords)[:, :2], line_order=int(order))
            for i, (line, order) in enumerate(zip(frame.geometry, frame['line_order']))
        ], source=replace(source, rows_z_range=z_range(frame.geometry)))

    original = plot_for(rows)
    epsg = (32700 if original.is_south else 32600) + original.utm_zone

    def layer_for(frame):
        return extras.ExtraLayer(
            tuple(np.asarray(g.coords)[:, :2] for g in frame.to_crs(epsg).geometry),
            4326, 'WGS 84', False, True, z_range(frame.geometry), encoding='utf-8',
        )

    def key(plot, turn):
        return plot.rows[turn.from_rank].fid, plot.rows[turn.to_rank].fid, turn.headland

    route_layer = layer_for(route)
    baseline = inspect(original, profile, route=route_layer)
    old_turns = {key(original, result.realignment.turn): result for result in baseline.results}
    windows, headlands = set(), set()
    distance_turns = area_turns = 0
    for (a, b, side), result in old_turns.items():
        distance_limited = (
            result.status is api['TurnStatus'].UNSAFE
            and result.reason == 'pontas longe demais para a busca do planner'
        )
        crosses_work_area = (
            result.status is api['TurnStatus'].UNSURE
            and result.reason == 'a trajetória passa pela área das linhas'
            and result.realignment.turn.skip == 1
        )
        if distance_limited or crosses_work_area:
            windows.add(tuple(sorted((a, b))))
            headlands.add(side)
            distance_turns += int(distance_limited)
            area_turns += int(crosses_work_area)
    if not windows:
        return None, ['Nenhuma transição insegura ou incerta exige dividir a missão.']

    # Each interval needs a cut between its endpoint features. Taking the
    # rightmost cut of the interval that ends first covers the most intervals.
    cuts = []
    for lower, upper in sorted(windows, key=lambda pair: (pair[1], -pair[0])):
        if not cuts or not lower < cuts[-1] <= upper:
            cuts.append(upper)
    original_route = route
    route, route_message = smooth_border_route(
        border, route, profile=profile, max_vertices=min(80, max_route_vertices),
    )
    if route is not original_route:
        route_layer = layer_for(route)

    messages = [
        f'Janela de busca do perfil {profile.name}: {profile.search_window_m:g} m.',
        f'Manobras inviáveis por distância antes do corte: {distance_turns}.',
        f'Manobras incertas por cruzar a área de plantio antes do corte: {area_turns}.',
    ]

    def validate(frame, first):
        plot = plot_for(frame, first)
        result = inspect(plot, profile, route=route_layer)
        current = {key(plot, item.realignment.turn): item for item in result.results}
        counts = Counter(item.status.name for item in current.values())
        ids = {row.fid for row in plot.rows}
        expected = {k for k in old_turns if k[0] in ids and k[1] in ids}
        accepted = not (result.findings or result.zones or not current
                or current.keys() != expected
                or any(item.status is not api['TurnStatus'].SAFE or item.body_outside
                       for item in current.values()))
        detail = ', '.join(sorted({f.code for f in result.findings})) or str(dict(counts))
        return accepted, len(current), detail

    boundaries = [0, *cuts, len(rows)]
    plans = []
    for first, last in zip(boundaries, boundaries[1:]):
        if last-first < 2:
            reason = 'o corte geraria uma missão com menos de duas linhas'
            break
        frame = rows.iloc[first:last].copy().reset_index(drop=True)
        frame['line_order'] = range(1, len(frame)+1)
        approved, count, reason = validate(frame, first)
        if not approved:
            break
        plans.append((first, last, frame, count, 0.0))
    else:
        reason = None

    if reason is not None:
        if alignment_max_trim_m is None:
            return None, messages + [f'Setorização simples rejeitada: {reason}.']
        max_trim = float(alignment_max_trim_m)
        if not np.isfinite(max_trim) or max_trim <= 0:
            raise ValueError('O limite de recuo para alinhar setores deve ser positivo e finito.')
        plans = _aligned_sector_plan(rows, border, original.axis, epsg, headlands, max_trim, validate)
        if plans is None:
            return None, messages + [f'Nenhuma divisão alinhada passou com até {max_trim:g} m por ponta.']
        messages.append(f'Pontas alinhadas nas cabeceiras afetadas, com limite de {max_trim:g} m por ponta.')
    messages.append('Cortes após as linhas da entrega original: ' + ', '.join(
        str(last) for _, last, _, _, _ in plans[:-1]) + '.')
    for number, (first, last, frame, count, loss) in enumerate(plans, 1):
        messages.append(f'Setor {number:02d}: linhas {first+1}–{last}, {count} manobras seguras, '
                        f'sem achados. Comprimento retirado: {loss:.2f} m.')
    messages.append(route_message)
    return ([frame for _, _, frame, _, _ in plans], route), messages
