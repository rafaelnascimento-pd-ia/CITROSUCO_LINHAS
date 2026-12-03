# -*- coding: utf-8 -*-

"""
Shared generation of complete and curved interrows.
-------------------------------------------------------------------------------
Gera entrelinhas completas em talhões coerentes e preserva fileiras curvas.

O modo padrão ``complete`` reconstrói o espaçamento e a direção de referências
retilíneas, preenche posições ausentes e recorta as entrelinhas nos limites e
exclusões. Se o ajuste não encontrar consenso, uma referência longa guia
uma grade estimada. ``--completion_mode local`` seleciona o pareamento local.

A rotina foi desenhada para dados em que:
- as fileiras podem ter lacunas ou estar divididas em vários trechos;
- linhas próximas podem cruzar, mudar de direção ou ficar momentaneamente
  mais próximas umas das outras;
- a entrelinha não deve ser desenhada atravessando uma lacuna nem saltando de
  uma fileira para outra.

Regras principais:
1. A fileira mais longa do par é sempre a referência.
2. O vizinho precisa estar na normal local e ter direção compatível.
3. O vizinho escolhido é mantido enquanto sua distância variar de forma
   plausível; uma troca de vizinho inicia outro par, nunca uma continuação.
4. Lacunas maiores que --max_bridge_gap dividem a saída em feições separadas.
5. Nenhuma simplificação é aplicada à curva reconstruída.
-------------------------------------------------------------------------------
"""

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

from dataclasses import fields
from shapely import length as geometry_length
from src.interrow_reconstruction import DEFAULTS, InterrowOptions, reconstruct_block, line_parts

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString, Point, box
from shapely.affinity import rotate as rotate_geometry
from shapely.strtree import STRtree
from shapely.ops import unary_union, linemerge


EPS = 1e-12


def _load_turn_inspector():
    """Load the Inspector's pure-Python maneuver core without importing QGIS."""
    configured = os.environ.get('JAV_PLAN_INSPECTOR_PATH')
    candidates = [Path(configured)] if configured else []
    candidates.extend((
        Path.home() / 'Transferências/jav_plan_inspector-0.2.0/jav_plan_inspector',
        Path.home() / '.local/share/QGIS/QGIS3/profiles/default/python/plugins/jav_plan_inspector',
    ))
    root = next((path for path in candidates if (path / 'plan_inspector').is_dir()), None)
    if root is None:
        return None, 'código-fonte jav_plan_inspector não encontrado'
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        api = {
            'Plot': importlib.import_module('plan_inspector.plot').Plot,
            'Row': importlib.import_module('plan_inspector.plot').Row,
            'load_profile': importlib.import_module('plan_inspector.profile').load_profile,
            'enumerate_turns': importlib.import_module('plan_inspector.turns').enumerate_turns,
            'realign': importlib.import_module('plan_inspector.realign').realign,
            'triage_plot': importlib.import_module('plan_inspector.triage').triage_plot,
            'triage_turn': importlib.import_module('plan_inspector.triage').triage_turn,
            'TurnStatus': importlib.import_module('plan_inspector.triage').TurnStatus,
            'build_work_area': importlib.import_module('plan_inspector.work_area').build_work_area,
        }
        return api, None
    except Exception as exc:
        return None, f'núcleo do Inspector indisponível: {type(exc).__name__}: {exc}'


def _turn_plot(api, geometries, field_indices, field_boundary, source_crs, buffer_m):
    """Build the Inspector's plot model for one field from generated lines."""
    border = field_boundary
    if buffer_m:
        # Buffer around holes as in the delivery border generator.
        from scripts.gerar_bordaduras_lote.gerar_bordaduras_lote import simplify_border_to_limit
        from shapely.geometry import Polygon
        polygons = border.geoms if border.geom_type == 'MultiPolygon' else (border,)
        holes = [Polygon(ring) for poly in polygons if poly.geom_type == 'Polygon'
                 for ring in poly.interiors]
        border = border.buffer(float(buffer_m)).difference(unary_union(holes))
        border = simplify_border_to_limit(border)
    line_gdf = gpd.GeoDataFrame(
        geometry=[geometries[index] for index in field_indices], crs=source_crs
    ).to_crs('EPSG:4326')
    border_gdf = gpd.GeoDataFrame(
        geometry=[border], crs=source_crs
    ).to_crs('EPSG:4326')
    rings, pending = [], [border_gdf.geometry.iloc[0]]
    while pending:
        geom = pending.pop()
        if geom is None or geom.is_empty:
            continue
        if geom.geom_type == 'Polygon':
            rings.append(np.asarray(geom.exterior.coords, dtype=float)[:, :2])
            rings.extend(np.asarray(ring.coords, dtype=float)[:, :2] for ring in geom.interiors)
        elif hasattr(geom, 'geoms'):
            pending.extend(geom.geoms)
    rows = [
        api['Row'](fid=index, coords=np.asarray(geom.coords, dtype=float)[:, :2])
        for index, geom in zip(field_indices, line_gdf.geometry)
        if geom is not None and not geom.is_empty and geom.geom_type == 'LineString'
    ]
    if len(rows) < 2 or not rings:
        return None
    return api['Plot'].from_lonlat(rings, rows)


def _turn_statuses(api, plot, profile=None, area=None, only_keys=None):
    """Evaluate all turns or only selected pairs, with Inspector criteria."""
    if plot is None:
        return {}, area, profile
    profile = profile or api['load_profile']('arbus_4000')
    area = area or api['build_work_area'](plot, profile)
    turns = api['enumerate_turns'](plot, max_skip=1)
    selected = []
    for turn in turns:
        key = (plot.rows[turn.from_rank].fid, plot.rows[turn.to_rank].fid, turn.headland)
        if only_keys is None or key in only_keys:
            selected.append((key, turn))
    if only_keys is None:
        realignments = [api['realign'](turn, plot, profile) for _, turn in selected]
        results = api['triage_plot'](plot, profile, realignments, area=area)
    else:
        results = [
            api['triage_turn'](api['realign'](turn, plot, profile), plot, profile, area)
            for _, turn in selected
        ]
    statuses = {}
    for (key, _), result in zip(selected, results):
        statuses[key] = result
    return statuses, area, profile


def _trim_row(line, start, end):
    """Cut by XY distance and interpolate the existing Z at each new end."""
    coords = np.asarray(line.coords, dtype=float)
    lengths = np.concatenate(([0.0], np.cumsum(np.linalg.norm(
        np.diff(coords[:, :2], axis=0), axis=1
    ))))
    inside = (lengths > start) & (lengths < end)
    endpoints = np.array([np.interp([start, end], lengths, column)
                          for column in coords.T]).T
    return LineString(np.vstack((endpoints[0], coords[inside], endpoints[1])))


def _correct_uncertain_turns(features, geometries, field_boundaries, source_crs,
                             border_buffer_m=7.0, filename='predicao_entrelinhas.shp',
                             logger=print):
    """Try minimal endpoint trims, accepting only exact Inspector improvements."""
    logger(f'[Manobras] Iniciando validação de TurnStatus.UNSURE: {filename}.')
    api, load_error = _load_turn_inspector()
    if api is None:
        logger(f'[AVISO] Validação de manobras indisponível: {load_error}.')
        return [f'{filename}: revalidação não executada; {load_error}.']
    issues = []

    def preserves_existing_results(before, after, profile, before_plot, after_plot):
        preserves_old = all(
            after.get(old_key) is not None
            and after[old_key].status is old_result.status
            for old_key, old_result in before.items()
            if old_result.status is api['TurnStatus'].SAFE
        ) and all(
            after.get(old_key) is not None
            and after[old_key].status is not api['TurnStatus'].UNSAFE
            for old_key, old_result in before.items()
            if old_result.status is api['TurnStatus'].UNSURE
        )
        avoids_new_unsafe = all(
            result.status is not api['TurnStatus'].UNSAFE
            for key, result in after.items()
            if key not in before
        )
        before_short = reported_shortenings(before, profile, before_plot)
        after_short = reported_shortenings(after, profile, after_plot)
        preserves_shortening = not any(
            after_short.get(key, 0.0) > amount + 0.05
            for key, amount in before_short.items()
        ) and all(key in before_short for key in after_short)
        return preserves_old and avoids_new_unsafe and preserves_shortening

    def reported_shortenings(results, profile, plot):
        """Mirror ROW_SHORTENED grouping and threshold from Inspection."""
        impossible = set()
        shortened = {}
        for result in results.values():
            realignment = result.realignment
            rank = realignment.shortened_rank
            if rank is None:
                continue
            key = (plot.rows[rank].fid, realignment.turn.headland)
            if not realignment.is_possible:
                impossible.add(key)
            else:
                shortened[key] = max(shortened.get(key, 0.0), realignment.shortened_m)
        return {
            key: distance for key, distance in shortened.items()
            if key not in impossible and distance >= profile.shortening_report_min_m
        }

    def evaluate_candidate(fid, candidate_source, key, previous_plot, previous_area,
                           profile, indices, boundary, shortening_target=None):
        """Test one changed turn first; run full validation only if it improves."""
        previous_geometry = geometries[fid]
        geometries[fid] = candidate_source
        try:
            candidate_plot = _turn_plot(
                api, geometries, indices, boundary, source_crs, border_buffer_m
            )
            if candidate_plot is None:
                geometries[fid] = previous_geometry
                return None, 'projeto sem linhas suficientes após o recorte'
            same_order = (
                [row.fid for row in candidate_plot.rows]
                == [row.fid for row in previous_plot.rows]
            )
            if same_order:
                rank = next(i for i, row in enumerate(candidate_plot.rows) if row.fid == fid)
                candidate_area = previous_area.with_rows(
                    {rank: candidate_plot.rows[rank].coords}
                )
            else:
                candidate_area = api['build_work_area'](candidate_plot, profile)

            target, _, _ = _turn_statuses(
                api, candidate_plot, profile, candidate_area, only_keys={key}
            )
            target_result = target.get(key)
            if target_result is None or target_result.status is not api['TurnStatus'].SAFE:
                geometries[fid] = previous_geometry
                return None, (target_result.reason if target_result else 'manobra não foi reavaliada')

            # Full regression check happens only for a locally successful trim.
            full_results, _, _ = _turn_statuses(
                api, candidate_plot, profile, candidate_area
            )
            if not preserves_existing_results(baseline, full_results, profile, previous_plot, candidate_plot):
                geometries[fid] = previous_geometry
                return None, 'revalidação completa detectou regressão em outra manobra'
            if shortening_target in reported_shortenings(full_results, profile, candidate_plot):
                geometries[fid] = previous_geometry
                return None, 'ROW_SHORTENED permaneceu acima do limite do perfil'
            return (candidate_plot, candidate_area, full_results), None
        except Exception as exc:
            geometries[fid] = previous_geometry
            return None, f'revalidação falhou: {type(exc).__name__}: {exc}'

    for field_id, boundary_parts in field_boundaries.items():
        boundary = unary_union(boundary_parts)
        indices = [i for i, feature in enumerate(features)
                   if feature['field_id'] == field_id
                   and geometries[i] is not None and geometries[i].geom_type == 'LineString']
        if len(indices) < 2:
            continue
        try:
            plot = _turn_plot(
                api, geometries, indices, boundary, source_crs, border_buffer_m
            )
            baseline, area, profile = _turn_statuses(api, plot)
        except Exception as exc:
            issues.append(f'{filename}: talhão {field_id}; revalidação falhou: {type(exc).__name__}: {exc}.')
            logger(f'[AVISO] Talhão {field_id}: revalidação falhou: {type(exc).__name__}: {exc}.')
            continue
        if plot is None:
            continue

        # Adjacent rows can share the same clearance constraint. Test a
        # coordinated setback before trying isolated endpoint changes.
        initial_shortenings = reported_shortenings(baseline, profile, plot)
        initial_unsure = sum(r.status is api['TurnStatus'].UNSURE for r in baseline.values())
        systematic = len(initial_shortenings) >= len(indices) or initial_unsure >= len(indices)
        if systematic:
            epsg = (32700 if plot.is_south else 32600) + plot.utm_zone
            metric = gpd.GeoSeries([geometries[i] for i in indices], crs=source_crs).to_crs(epsg)
            accepted = None
            # Try up to a moderate setback, keeping every row at least 20 m.
            for trim in (3.0, 4.0):
                if (metric.length < 20.0 + 2 * trim).any():
                    continue
                shortened = gpd.GeoSeries(
                    [_trim_row(line, trim, line.length - trim) for line in metric],
                    crs=metric.crs,
                )
                candidates = shortened.to_crs(source_crs)
                if any(not boundary.covers(candidate) or original.has_z != candidate.has_z
                       for original, candidate in zip(metric, candidates)):
                    continue
                trial = list(geometries)
                for fid, candidate in zip(indices, candidates):
                    trial[fid] = candidate
                candidate_plot = _turn_plot(api, trial, indices, boundary, source_crs, border_buffer_m)
                if candidate_plot is None:
                    continue
                candidate_results, candidate_area, _ = _turn_statuses(api, candidate_plot, profile)
                if not preserves_existing_results(baseline, candidate_results, profile, plot, candidate_plot):
                    continue
                score = (
                    len(reported_shortenings(candidate_results, profile, candidate_plot)),
                    sum(r.status is api['TurnStatus'].UNSURE for r in candidate_results.values()),
                )
                if score[0] > len(initial_shortenings) or score[1] > initial_unsure:
                    continue
                if score == (len(initial_shortenings), initial_unsure):
                    continue
                if accepted is None or score < accepted[0]:
                    accepted = score, trim, candidates, candidate_plot, candidate_results, candidate_area
            if accepted is not None:
                score, trim, candidates, plot, baseline, area = accepted
                for fid, candidate in zip(indices, candidates):
                    geometries[fid] = features[fid]['geometry'] = candidate
                logger(f'[Manobras] Talhão {field_id}: recuo coordenado de {trim:.1f} m por ponta; '
                       f'ROW_SHORTENED {len(initial_shortenings)} → {score[0]}; '
                       f'incertas {initial_unsure} → {score[1]}.')
        # Remove planner-reported end trims before handling uncertain turns.
        # The Inspector reports the maximum possible trim per row/headland;
        # cutting only that row's affected endpoint avoids changing other rows.
        shortening_targets = reported_shortenings(baseline, profile, plot)
        for shortening_key in shortening_targets:
            fid, headland = shortening_key
            required_trim = reported_shortenings(baseline, profile, plot).get(shortening_key)
            if required_trim is None:
                continue
            rank = next(i for i, row in enumerate(plot.rows) if row.fid == fid)
            row_turn_key = next((key for key, result in baseline.items()
                                 if result.realignment.shortened_rank == rank
                                 and result.realignment.turn.headland == headland
                                 and result.realignment.is_possible
                                 and result.realignment.shortened_m >= required_trim), None)
            if row_turn_key is None or fid not in indices:
                continue
            geom = geometries[fid]
            epsg = (32700 if plot.is_south else 32600) + plot.utm_zone
            metric = gpd.GeoSeries([geom], crs=source_crs).to_crs(f'EPSG:{epsg}').iloc[0]
            row_obj = next(row for row in plot.rows if row.fid == fid)
            target_metric = row_obj.coords[0 if headland == 0 else -1]
            endpoints = [np.asarray(metric.coords[0][:2]), np.asarray(metric.coords[-1][:2])]
            endpoint_index = int(np.argmin([
                np.linalg.norm(point - np.asarray(target_metric[:2])) for point in endpoints
            ]))
            threshold = float(profile.shortening_report_min_m)
            first_trim = max(0.25, required_trim - threshold + 0.25)
            max_trim = min(15.0, float(metric.length) - 20.0)
            if max_trim < first_trim:
                continue
            steps = sorted({first_trim, *(
                first_trim + extra for extra in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
                if first_trim + extra <= max_trim
            )})
            for trim in steps:
                candidate = (_trim_row(metric, trim, metric.length) if endpoint_index == 0
                             else _trim_row(metric, 0, metric.length - trim))
                if candidate.is_empty or candidate.geom_type != 'LineString' or candidate.length < 20.0:
                    continue
                candidate_source = gpd.GeoSeries([candidate], crs=f'EPSG:{epsg}').to_crs(source_crs).iloc[0]
                if not boundary.covers(candidate_source):
                    continue
                evaluation, _ = evaluate_candidate(
                    fid, candidate_source, row_turn_key, plot, area, profile, indices,
                    boundary, shortening_target=shortening_key,
                )
                if evaluation is None:
                    continue
                accepted_plot, accepted_area, accepted_results = evaluation
                geometries[fid] = candidate_source
                features[fid]['geometry'] = candidate_source
                baseline, plot, area = accepted_results, accepted_plot, accepted_area
                logger(f'[Manobras] Talhão {field_id}: ROW_SHORTENED corrigido na '
                       f'linha {fid}, cabeceira {headland}, recorte {trim:.2f} m.')
                break

        unsure_keys = [key for key, result in baseline.items()
                       if result.status is api['TurnStatus'].UNSURE]
        logger(f'[Manobras] Talhão {field_id}: {len(indices)} entrelinhas; '
               f'{len(baseline)} manobras avaliadas; {len(unsure_keys)} incertas.')
        unsure_total = len(unsure_keys)
        failed_attempts = {}
        # Bound the cost of isolated retries when an entire headland is affected.
        retry_keys = unsure_keys[:16] if systematic else unsure_keys
        for unsure_index, key in enumerate(retry_keys, 1):
            initial = baseline.get(key)
            if initial is None or initial.status is not api['TurnStatus'].UNSURE:
                continue
            from_fid, to_fid, headland = key
            preferred_fid = (
                plot.rows[initial.realignment.shortened_rank].fid
                if initial.realignment.shortened_rank is not None else None
            )
            candidates = [preferred_fid] if preferred_fid in (from_fid, to_fid) else []
            candidates.extend(fid for fid in (from_fid, to_fid) if fid not in candidates)
            last_reason = initial.reason
            last_attempt = 'nenhum recorte seguro encontrado'
            corrected = False
            attempts = 0
            logger(f'[Manobras] Talhão {field_id}: manobra {unsure_index}/{unsure_total}, '
                   f'cabeceira {headland}; tentando ajuste local.')
            for fid in candidates:
                geom = geometries[fid]
                epsg = (32700 if plot.is_south else 32600) + plot.utm_zone
                metric = gpd.GeoSeries([geom], crs=source_crs).to_crs(f'EPSG:{epsg}').iloc[0]
                endpoints = [np.asarray(metric.coords[0][:2]), np.asarray(metric.coords[-1][:2])]
                row_obj = next(row for row in plot.rows if row.fid == fid)
                target_metric = row_obj.coords[0 if headland == 0 else -1]
                endpoint_index = int(np.argmin([
                    np.linalg.norm(point - np.asarray(target_metric[:2])) for point in endpoints
                ]))
                max_trim = min(15.0, float(metric.length) - 20.0)
                if max_trim <= 0:
                    continue
                steps = [v for v in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0,
                                     5.0, 7.5, 10.0, 12.5, 15.0) if v <= max_trim]
                last_failed_trim = 0.0
                for trim in steps:
                    candidate = (_trim_row(metric, trim, metric.length) if endpoint_index == 0
                                 else _trim_row(metric, 0, metric.length - trim))
                    if candidate.is_empty or candidate.geom_type != 'LineString' or candidate.length < 20.0:
                        continue
                    candidate_source = gpd.GeoSeries([candidate], crs=f'EPSG:{epsg}').to_crs(source_crs).iloc[0]
                    if not boundary.covers(candidate_source):
                        continue
                    previous = geometries[fid]
                    evaluation, reason = evaluate_candidate(
                        fid, candidate_source, key, plot, area, profile, indices, boundary
                    )
                    attempts += 1
                    if evaluation is not None:
                        accepted_geometry = candidate_source
                        accepted_plot, accepted_area, accepted_results = evaluation
                        low, high = last_failed_trim, trim
                        # Refine the first successful cut; this keeps the
                        # endpoint change close to the smallest working value.
                        for _ in range(3):
                            refined_trim = 0.5 * (low + high)
                            refined = (_trim_row(metric, refined_trim, metric.length) if endpoint_index == 0
                                       else _trim_row(metric, 0, metric.length - refined_trim))
                            if refined.is_empty or refined.length < 20.0:
                                low = refined_trim
                                continue
                            refined_source = gpd.GeoSeries(
                                [refined], crs=f'EPSG:{epsg}'
                            ).to_crs(source_crs).iloc[0]
                            if not boundary.covers(refined_source):
                                low = refined_trim
                                continue
                            refined_evaluation, _ = evaluate_candidate(
                                fid, refined_source, key, plot, area, profile, indices, boundary
                            )
                            if refined_evaluation is not None:
                                high = refined_trim
                                accepted_geometry = refined_source
                                accepted_plot, accepted_area, accepted_results = refined_evaluation
                            else:
                                low = refined_trim
                            geometries[fid] = accepted_geometry
                        geometries[fid] = accepted_geometry
                        features[fid]['geometry'] = accepted_geometry
                        baseline, plot, area = accepted_results, accepted_plot, accepted_area
                        corrected = True
                        last_attempt = f'recorte mínimo aceito de {high:.2f} m na extremidade'
                        logger(f'[Manobras] Talhão {field_id}: corrigida com recorte de '
                               f'{high:.2f} m; revalidação completa aprovada.')
                        break
                    geometries[fid] = previous
                    last_reason = reason or 'manobra não foi reavaliada'
                    last_attempt = f'recortes de 0,25 a {trim:.2f} m tentados'
                    last_failed_trim = trim
                    if attempts == 1 or attempts % 5 == 0:
                        logger(f'[Manobras] Talhão {field_id}: {attempts} tentativas; '
                               f'último recorte {trim:.2f} m; {last_reason}.')
                if corrected:
                    break
            if not corrected:
                failed_attempts[key] = (last_attempt, last_reason)
        for (from_fid, to_fid, headland), result in baseline.items():
            if result.status is api['TurnStatus'].UNSURE:
                a, b = features[from_fid], features[to_fid]
                last_attempt, last_reason = failed_attempts.get(
                    (from_fid, to_fid, headland),
                    ('sem novo recorte isolado', result.reason),
                )
                issues.append(
                    f'{filename}: entrelinhas {a["row_a"]}–{a["row_b"]} e '
                    f'{b["row_a"]}–{b["row_b"]} ({field_id}, cabeceira {headland}); '
                    f'incerta: {result.reason}; tentativa: {last_attempt}; '
                    f'revalidação: permaneceu incerta ({last_reason}).'
                )
        for (fid, headland), distance in sorted(reported_shortenings(baseline, profile, plot).items()):
            feature = features[fid]
            issues.append(
                f'{filename}: ROW_SHORTENED; talhão {field_id}; entrelinha '
                f'{feature["row_a"]}–{feature["row_b"]}; cabeceira {headland}; '
                f'encurtamento remanescente de {distance:.2f} m.'
            )
    return issues


def as_index(value, geometries):
    """Converte o retorno do STRtree em índice, compatível com Shapely 1 e 2."""
    if isinstance(value, (int, np.integer)):
        return int(value)

    # Shapely 1.x pode retornar a própria geometria no STRtree.
    for idx, geom in enumerate(geometries):
        if value is geom or value.equals(geom):
            return idx
    return None


def geometry_points(geom):
    """Extrai os pontos relevantes de uma interseção geométrica."""
    if geom is None or geom.is_empty:
        return []

    if geom.geom_type == "Point":
        return [geom]
    if geom.geom_type == "MultiPoint":
        return [part for part in geom.geoms if not part.is_empty]
    if geom.geom_type == "LineString":
        coords = list(geom.coords)
        if len(coords) == 1:
            return [Point(coords[0])]
        if len(coords) >= 2:
            return [Point(coords[0]), Point(coords[-1])]
        return []
    if hasattr(geom, "geoms"):
        points = []
        for part in geom.geoms:
            points.extend(geometry_points(part))
        return points
    return []


def local_tangent(line, distance, window):
    """Calcula uma tangente por diferença centrada ao longo da linha."""
    if line is None or line.is_empty or line.length <= EPS:
        return None

    half_window = max(float(window), 0.05)
    half_window = min(half_window, max(line.length / 2.0, 0.05))
    d0 = max(0.0, float(distance) - half_window)
    d1 = min(float(line.length), float(distance) + half_window)

    p0 = line.interpolate(d0)
    p1 = line.interpolate(d1)
    vector = np.array([p1.x - p0.x, p1.y - p0.y], dtype=float)
    norm = np.linalg.norm(vector)
    if norm <= EPS:
        return None
    return vector / norm


def sample_distances(length, step):
    """Gera amostras uniformes incluindo exatamente as duas extremidades."""
    if length <= EPS:
        return np.array([], dtype=float)
    count = max(2, int(np.ceil(length / max(step, 0.05))) + 1)
    return np.linspace(0.0, float(length), count)


def angle_between_parallel_directions(a, b):
    """Retorna o menor ângulo entre duas direções, ignorando o sentido."""
    if a is None or b is None:
        return 180.0
    cosine = float(np.clip(abs(np.dot(a, b)), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def endpoint_and_inside_direction(line, at_start, tangent_window):
    """Retorna ponto terminal e direção apontando para dentro da fileira."""
    distance = 0.0 if at_start else line.length
    point = line.interpolate(distance)
    tangent = local_tangent(line, distance, tangent_window)
    if tangent is None:
        return point, None
    inside = tangent if at_start else -tangent
    return point, inside


def extend_line_to_boundary(line, block_geom):
    """Estende as extremidades pelas tangentes terminais e recorta no talhão."""
    if block_geom is None or block_geom.is_empty or line is None or line.is_empty:
        return line

    coords = list(line.coords)
    if len(coords) < 2:
        return line

    minx, miny, maxx, maxy = block_geom.bounds
    extension = max(np.hypot(maxx - minx, maxy - miny) * 2.0, line.length * 2.0, 1.0)

    p0 = np.array(coords[0], dtype=float)
    p1 = np.array(coords[1], dtype=float)
    start_vector = p0 - p1
    start_norm = np.linalg.norm(start_vector)
    if start_norm > EPS:
        p0 = p0 + extension * start_vector / start_norm

    pn = np.array(coords[-1], dtype=float)
    pn1 = np.array(coords[-2], dtype=float)
    end_vector = pn - pn1
    end_norm = np.linalg.norm(end_vector)
    if end_norm > EPS:
        pn = pn + extension * end_vector / end_norm

    extended = LineString([tuple(p0)] + coords + [tuple(pn)])
    clipped = extended.intersection(block_geom)
    if clipped.is_empty:
        return line
    if clipped.geom_type == "LineString":
        return clipped
    if clipped.geom_type == "MultiLineString":
        parts = [part for part in clipped.geoms if not part.is_empty]
        if parts:
            return max(parts, key=lambda part: part.length)
    return line


def find_neighbor_candidates(
    anchor_idx,
    anchor_point,
    anchor_tangent,
    normal,
    block_lines,
    tree,
    min_spacing,
    max_spacing,
    tangent_window,
    max_tangent_angle,
    eligible_indices,
    preferred_indices=None,
    recovery_tangent_angle=85.0,
):
    """Encontra candidatos válidos nos dois lados da normal local.

    ``preferred_indices`` contém os vizinhos que já estavam sendo usados na
    amostra anterior. Eles recebem uma recuperação controlada para curvas
    críticas: se a interseção exata com a normal falhar, o ponto mais próximo
    da mesma linha pode ser usado, desde que ainda esteja na faixa lateral e
    dentro do ângulo máximo de recuperação. Uma linha nova nunca recebe essa
    tolerância.
    """
    preferred_indices = set(preferred_indices or set())
    p_start = Point(
        anchor_point.x - max_spacing * normal[0],
        anchor_point.y - max_spacing * normal[1],
    )
    p_end = Point(
        anchor_point.x + max_spacing * normal[0],
        anchor_point.y + max_spacing * normal[1],
    )
    probe = LineString([p_start, p_end])

    try:
        query_result = tree.query(probe, predicate="intersects")
    except TypeError:
        query_result = tree.query(probe)

    left_candidates = []
    right_candidates = []
    cosine_limit = np.cos(np.radians(max_tangent_angle))
    recovery_cosine_limit = np.cos(np.radians(recovery_tangent_angle))

    # O índice espacial normalmente devolve apenas linhas que cruzam a normal.
    # Incluímos também os vizinhos anteriores para permitir a recuperação
    # controlada quando a normal falhar exatamente em um ângulo crítico.
    candidate_indices = []
    for candidate in query_result:
        idx_j = as_index(candidate, block_lines)
        if idx_j is not None and idx_j not in candidate_indices:
            candidate_indices.append(idx_j)
    for idx_j in preferred_indices:
        if idx_j not in candidate_indices:
            candidate_indices.append(idx_j)

    for idx_j in candidate_indices:
        if idx_j == anchor_idx or idx_j not in eligible_indices:
            continue

        line_j = block_lines[idx_j]
        hits = [(hit, False) for hit in geometry_points(probe.intersection(line_j))]

        # Em uma curva muito fechada a normal pode deixar de cruzar a linha
        # vizinha por uma amostra. Só a mesma linha anterior pode ser
        # recuperada pelo ponto mais próximo; isso evita saltos para outra
        # fileira.
        if not hits and idx_j in preferred_indices:
            target_distance = line_j.project(anchor_point)
            nearest_hit = line_j.interpolate(target_distance)
            nearest_distance = anchor_point.distance(nearest_hit)
            if min_spacing <= nearest_distance <= max_spacing:
                hits = [(nearest_hit, True)]

        for hit, is_recovery in hits:
            distance = anchor_point.distance(hit)
            if distance < min_spacing or distance > max_spacing:
                continue

            vector = np.array([hit.x - anchor_point.x, hit.y - anchor_point.y], dtype=float)
            signed_side = float(np.dot(vector, normal))
            if abs(signed_side) <= EPS:
                continue

            # Uma recuperação por ponto mais próximo não pode ser uma ligação
            # predominantemente longitudinal. Ela ainda precisa estar de lado
            # da referência, e não na frente ou atrás dela.
            if is_recovery and abs(signed_side) < max(min_spacing * 0.5, distance * 0.25):
                continue

            target_distance = line_j.project(hit)
            target_tangent = local_tangent(line_j, target_distance, tangent_window)
            if target_tangent is None:
                continue

            parallel_cosine = abs(float(np.dot(anchor_tangent, target_tangent)))
            if parallel_cosine < cosine_limit:
                # A tolerância maior só é permitida para o vizinho que já
                # estava selecionado; candidatos novos continuam estritos.
                if idx_j not in preferred_indices or parallel_cosine < recovery_cosine_limit:
                    continue

            candidate_item = (idx_j, hit, float(distance), target_tangent)
            if signed_side > 0:
                right_candidates.append(candidate_item)
            else:
                left_candidates.append(candidate_item)

    left_candidates.sort(key=lambda item: item[2])
    right_candidates.sort(key=lambda item: item[2])
    return left_candidates, right_candidates


def choose_stable_candidate(candidates, previous_idx, previous_distance, max_spacing_jump):
    """Mantém o vizinho e nunca troca de linha no meio de um trecho."""
    if previous_idx is not None:
        same_line = [item for item in candidates if item[0] == previous_idx]
        if same_line:
            candidate = same_line[0]
            if previous_distance is None or abs(candidate[2] - previous_distance) <= max_spacing_jump:
                return candidate
        # Se o vizinho anterior não passou nos testes, encerra o trecho atual.
        # A aquisição de outro vizinho só pode começar como um novo trecho,
        # evitando que a geometria salte silenciosamente para outra fileira.
        return None

    return candidates[0] if candidates else None


def split_contiguous_samples(
    samples,
    max_bridge_gap,
    max_midpoint_jump,
    min_points,
    max_direction_angle=45.0,
):
    """Divide amostras quando há lacuna, salto ou mudança brusca de direção."""
    if not samples:
        return []

    ordered = sorted(samples, key=lambda item: item[0])
    runs = []
    current = [ordered[0]]

    for item in ordered[1:]:
        previous = current[-1]
        reference_gap = item[0] - previous[0]
        midpoint_gap = previous[1].distance(item[1])
        midpoint_vector = np.array(
            [item[1].x - previous[1].x, item[1].y - previous[1].y],
            dtype=float,
        )
        midpoint_length = np.linalg.norm(midpoint_vector)
        expected_tangent = previous[3] + item[3]
        tangent_length = np.linalg.norm(expected_tangent)
        follows_reference = False
        if midpoint_length > EPS and tangent_length > EPS:
            direction_cosine = float(
                np.dot(midpoint_vector / midpoint_length, expected_tangent / tangent_length)
            )
            follows_reference = direction_cosine >= np.cos(np.radians(max_direction_angle))

        if (
            reference_gap > max_bridge_gap
            or midpoint_gap > max_midpoint_jump
            or not follows_reference
        ):
            if len(current) >= min_points:
                runs.append(current)
            current = [item]
        else:
            current.append(item)

    if len(current) >= min_points:
        runs.append(current)
    return runs


def load_lines(path):
    """Carrega e explode todas as geometrias em LineStrings individuais."""
    gdf = gpd.read_file(path)
    if gdf.empty:
        return gdf, []

    # Final altitude normalization may split one continuous reference into
    # touching parts. Join those parts before applying per-line length/support
    # checks; disconnected parts still remain independent after explode.
    gdf.geometry = gdf.geometry.map(lambda geom: linemerge(geom)
        if geom is not None and geom.geom_type == 'MultiLineString' else geom)
    exploded = gdf.explode(index_parts=False).reset_index(drop=True)
    exploded = exploded[exploded.geometry.notna() & ~exploded.geometry.is_empty &
                        (exploded.geom_type == "LineString")].reset_index(drop=True)
    return exploded, list(exploded.geometry)


class NoDetectedLinesError(ValueError):
    """No usable planting rows were supplied."""


def generate_interrows(input_lines, talhao_path, output_dir, *, options=DEFAULTS,
                       exclusion_paths=(), maneuver_border_buffer_m=7.0,
                       adjust_maneuvers=True, logger=print):
    """Generate and export interrows once; return their path and feature count."""
    args = options
    if args.completion_mode not in ('complete', 'local'):
        raise ValueError('completion_mode deve ser complete ou local.')
    if args.input_kind not in ('rows', 'interrows'):
        raise ValueError('input_kind deve ser rows ou interrows.')
    if args.input_kind == 'interrows' and args.completion_mode != 'complete':
        raise ValueError('input_kind=interrows exige completion_mode=complete para preservar a posição das entrelinhas.')
    if not np.isfinite(args.exclusion_margin_m) or args.exclusion_margin_m < 0:
        raise ValueError('exclusion_margin_m deve ser não negativo.')
    if args.min_row_spacing <= 0 or args.max_row_spacing <= args.min_row_spacing:
        raise ValueError("É necessário max_row_spacing > min_row_spacing > 0.")
    if not np.isfinite(maneuver_border_buffer_m) or maneuver_border_buffer_m <= 0:
        raise ValueError('maneuver_border_buffer_m deve ser positivo.')
    if args.sample_step <= 0 or args.tangent_window <= 0:
        raise ValueError("sample_step e tangent_window devem ser maiores que zero.")
    if not 0 < args.max_tangent_angle < 90:
        raise ValueError("max_tangent_angle deve estar entre 0 e 90 graus.")
    if not args.max_tangent_angle <= args.recovery_tangent_angle < 90:
        raise ValueError("recovery_tangent_angle deve ser >= max_tangent_angle e < 90 graus.")
    if args.max_bridge_gap <= 0 or args.min_points_per_segment < 2 or args.min_segment_length <= 0:
        raise ValueError("max_bridge_gap deve ser positivo e min_points_per_segment >= 2.")

    if not os.path.isfile(input_lines):
        raise FileNotFoundError(f'Arquivo de linhas não encontrado: {input_lines}')
    original_gdf, lines = load_lines(input_lines)
    if not lines:
        raise NoDetectedLinesError('Nenhuma LineString válida foi detectada para gerar entrelinhas.')
    spacing_jump = args.max_spacing_jump
    if spacing_jump is None:
        spacing_jump = max(0.75, args.max_row_spacing * 0.35)
    logger(f'Gerando entrelinhas [modo: {args.completion_mode}; entrada: {args.input_kind}]')
    original_crs = original_gdf.crs
    gdf_crs = original_crs
    # Distâncias e ângulos precisam ser calculados em coordenadas métricas.
    lines_gdf = gpd.GeoDataFrame({"geometry": lines}, crs=original_crs)
    if original_crs is None:
        raise ValueError('Linhas de entrada precisam de CRS definido.')
    if not original_crs.is_projected or any(abs(a.unit_conversion_factor - 1) > 1e-9 for a in original_crs.axis_info[:2]):
        try:
            metric_crs = lines_gdf.estimate_utm_crs()
            lines_gdf = lines_gdf.to_crs(metric_crs)
            lines = list(lines_gdf.geometry)
            gdf_crs = metric_crs
            logger(f"[INFO] CRS geográfico detectado; cálculos em UTM: {metric_crs}.")
        except Exception as exc:
            lines_gdf = lines_gdf.to_crs("EPSG:3857")
            lines = list(lines_gdf.geometry)
            gdf_crs = lines_gdf.crs
            logger(f"[WARN] Falha ao estimar UTM ({exc}); cálculos em EPSG:3857.")
    else:
        logger(f"[INFO] CRS das linhas: {original_crs or 'não informado'}.")

    # Talhões são reprojetados para o mesmo CRS métrico das linhas.
    blocks_to_process = []
    if talhao_path:
        if not os.path.exists(talhao_path):
            logger(f"[WARN] Limite não encontrado; processamento global: {talhao_path}")
        else:
            try:
                blocks = gpd.read_file(talhao_path)
                if gdf_crs is not None:
                    blocks = blocks.to_crs(gdf_crs)
                for idx, row in blocks.iterrows():
                    geom = row.geometry
                    if geom is not None and not geom.is_empty:
                        blocks_to_process.append((f"Bloco {idx + 1}", geom,
                                                  str(row.get("parent_id", f"P{idx + 1:05d}")),
                                                  str(row.get("field_id", f"P{idx + 1:05d}_001"))))
            except Exception as exc:
                logger(f"[WARN] Falha ao abrir o limite ({exc}); processamento global: {exc}")

    if not blocks_to_process:
        blocks_to_process = [("Global", None, "P00001", "P00001_001")]

    if exclusion_paths:
        exclusions = []
        for path in exclusion_paths:
            restricted = gpd.read_file(path)
            if restricted.crs is None:
                raise ValueError(f'Área restrita sem CRS: {path}')
            exclusions.extend(restricted.to_crs(gdf_crs).geometry.dropna())
        mask = unary_union(exclusions).buffer(args.exclusion_margin_m)
        if any(geom is None for _, geom, _, _ in blocks_to_process):
            raise ValueError('Áreas restritas exigem limite de talhão definido.')
        blocks_to_process = [(name, geom.difference(mask), parent, field)
                             for name, geom, parent, field in blocks_to_process]

    features = []
    reconstruction_diagnostics = []
    row_vertex_limit_issues = []
    row_misalignment_issues = []
    spacing_gap_issues = []
    spacing_tight_issues = []
    maneuver_uncertainty_issues = []
    gap_reference_candidates = {}
    processed_interrows = []
    short_interrows_removed = 0
    field_boundaries = {}
    lengths = geometry_length(np.asarray(lines, dtype=object))
    row_ids = original_gdf['row_id'].astype(str).to_numpy() if 'row_id' in original_gdf else np.arange(len(lines)).astype(str)

    def vertex_count(line):
        return sum(len(part.coords) for part in line_parts(line))

    def simplify_interrow(line):
        """Reduce vertices adaptively while bounding shape and length changes."""
        original_count = vertex_count(line)
        if original_count <= 80:
            return line, None

        parts = line_parts(line)
        original_vertices = [tuple(coord) for part in parts for coord in part.coords]
        z_by_xy = {(coord[0], coord[1]): coord[2] for coord in original_vertices if len(coord) > 2}
        max_deviation = min(0.25, max(0.05, float(args.max_deviation_m) * 0.2))
        max_length_change = max(0.1, float(line.length) * 0.005)

        def acceptable(candidate):
            if candidate.is_empty or not candidate.is_valid or not candidate.is_simple:
                return False
            candidate_parts = line_parts(candidate)
            if len(candidate_parts) != len(parts) or vertex_count(candidate) > 80:
                return False
            for before, after in zip(parts, candidate_parts):
                if (np.linalg.norm(np.asarray(before.coords[0][:2]) - np.asarray(after.coords[0][:2])) > 1e-9
                        or np.linalg.norm(np.asarray(before.coords[-1][:2]) - np.asarray(after.coords[-1][:2])) > 1e-9):
                    return False
            if line.hausdorff_distance(candidate) > max_deviation:
                return False
            if abs(float(line.length) - float(candidate.length)) > max_length_change:
                return False
            # Shapely's simplifier should retain source coordinates; verify it
            # also keeps their original Z values when the input is 3D.
            for part in candidate_parts:
                for coord in part.coords:
                    z = z_by_xy.get((coord[0], coord[1]))
                    if z is not None and (len(coord) < 3 or coord[2] != z):
                        return False
            for previous_original, previous_final in processed_interrows:
                if candidate.crosses(previous_final) and not line.crosses(previous_original):
                    return False
                if candidate.overlaps(previous_final) and not line.overlaps(previous_original):
                    return False
            return True

        lower = 0.0
        upper = max(float(line.length) * 1e-7, 1e-5)
        best = None
        while True:
            tested = min(upper, max_deviation)
            candidate = line.simplify(tested, preserve_topology=True)
            if acceptable(candidate):
                best = candidate
                upper = tested
                break
            lower = tested
            if tested >= max_deviation:
                break
            upper = min(upper * 2.0, max_deviation)
        if best is None:
            return line, f'não foi possível reduzir de {original_count} para 80 vértices sem exceder os limites de forma/comprimento'

        high = upper
        for _ in range(16):
            middle = (lower + high) / 2.0
            candidate = line.simplify(middle, preserve_topology=True)
            if acceptable(candidate):
                best = candidate
                high = middle
            else:
                lower = middle
        return best, None

    def append_result(geometry, source_a, source_b, distances, segment_no, method):
        nonlocal short_interrows_removed
        original_geometry = geometry
        original_vertices = vertex_count(geometry)
        geometry, simplify_issue = simplify_interrow(geometry)
        # All generation/clipping and vertex simplification happen in the
        # metric CRS; Shapely length is the same segment-sum used by the inspector.
        length_m = sum(float(part.length) for part in line_parts(geometry))
        if length_m < 20.0:
            short_interrows_removed += 1
            return
        processed_interrows.append((original_geometry, geometry))
        if simplify_issue:
            issue = dict(row_a=str(row_ids[source_a]), row_b=str(row_ids[source_b]),
                         parent_id=parent_id, field_id=field_id,
                         vertices=original_vertices, reason=simplify_issue)
            row_vertex_limit_issues.append(issue)
            logger(f'  [AVISO] Entrelinha {row_ids[source_a]}–{row_ids[source_b]} '
                   f'permanece com {original_vertices} vértices: {simplify_issue}.')
        a, b = lengths[source_a], lengths[source_b]
        distances = np.asarray(distances, dtype=float)
        spacing = float(distances.mean())
        features.append(dict(geometry=geometry, dist_mean=spacing,
            dist_min=float(distances.min()), dist_max=float(distances.max()),
            row_len_1=float(a), row_len_2=float(b), reference_len=float(max(a, b)),
            source_a=int(source_a), source_b=int(source_b), segment_no=segment_no,
            parent_id=parent_id, field_id=field_id, row_a=row_ids[source_a], row_b=row_ids[source_b],
            method=method, spacing_m=spacing))

    line_tree = STRtree(lines)
    for block_name, block_geom, parent_id, field_id in blocks_to_process:
        if block_geom is not None:
            field_boundaries.setdefault(field_id, []).append(block_geom)
        if block_geom is None:
            block_indices = list(range(len(lines)))
        elif "field_id" in original_gdf.columns:
            block_indices = np.flatnonzero(original_gdf["field_id"].astype(str).to_numpy() == field_id).tolist()
        else:
            block_indices = sorted(line_tree.query(block_geom, predicate="intersects").tolist())
        block_lines = [lines[i] for i in block_indices]

        logger(f"\n--- Processando {block_name}: {len(block_lines)} fileiras/fragmentos ---")
        if not block_lines:
            reconstruction_diagnostics.append(dict(parent_id=parent_id, field_id=field_id,
                method='no_reference', generated=0, reason='Talhão sem linha de referência.'))
            logger('  [AVISO] Talhão sem referência; direção de plantio desconhecida.')
            continue
        if args.completion_mode == 'complete':
            reconstructed = []
            # Separate disconnected components; never propagate a grid across
            # different islands simply because they share an attribute ID.
            components = ([block_geom] if block_geom is None or block_geom.geom_type == 'Polygon'
                          else list(block_geom.geoms))
            for component in components:
                local_indices = [i for i, line in enumerate(block_lines)
                                 if component is None or line.intersects(component)]
                local_lines = []
                local_sources = []
                for i in local_indices:
                    for part in line_parts(block_lines[i].intersection(component) if component is not None else block_lines[i]):
                        local_lines.append(part)
                        local_sources.append(i)
                records, diagnostic = reconstruct_block(
                    local_lines, component, min_spacing=args.min_row_spacing,
                    max_spacing=args.max_row_spacing, spacing_m=args.spacing_m,
                    input_kind=args.input_kind, boundary_margin_m=args.boundary_margin_m,
                    min_length_m=args.min_segment_length, max_deviation_m=args.max_deviation_m)
                if records is None:
                    if component is None or not local_lines:
                        raise ValueError(f'{block_name}: {diagnostic["reason"]}')
                    # Use the longest end-to-end reference to continue the
                    # planting direction across the full permitted polygon.
                    chords = [LineString([line.coords[0][:2], line.coords[-1][:2]])
                              for line in local_lines]
                    guide = max(range(len(chords)), key=lambda i: chords[i].length)
                    spacing = (args.spacing_m if args.spacing_m is not None else
                               float(np.clip(7.0, args.min_row_spacing, args.max_row_spacing)))
                    reason = diagnostic['reason']
                    records, diagnostic = reconstruct_block(
                        [chords[guide]], component, min_spacing=args.min_row_spacing,
                        max_spacing=args.max_row_spacing, spacing_m=spacing,
                        input_kind=args.input_kind, boundary_margin_m=args.boundary_margin_m,
                        min_length_m=args.min_segment_length)
                    if records is None:
                        raise ValueError(f'{block_name}: {diagnostic["reason"]}')
                    diagnostic.update(method='estimated_grid', reason=reason)
                    logger(f'  [Reconstrução estimada] {reason} Espaçamento: {spacing:.2f} m.')
                    local_sources = [local_sources[guide]]
                    for record in records:
                        record['method'] = 'INFERRED'
                diagnostic.update(parent_id=parent_id, field_id=field_id)
                reconstruction_diagnostics.append(diagnostic)
                for record in records:
                    if record.get('method') == 'REFERENCE':
                        source_a = block_indices[local_sources[record['source_a']]]
                        source_b = block_indices[local_sources[record['source_b']]]
                        gap_reference_candidates.setdefault(field_id, []).append(
                            (record, source_a, source_b, parent_id, field_id)
                        )
                for record in records:
                    record['source_a'] = local_sources[record['source_a']]
                    record['source_b'] = local_sources[record['source_b']]
                reconstructed.extend(records)
            for record in reconstructed:
                a, b = record['source_a'], record['source_b']
                append_result(record['geometry'], block_indices[a], block_indices[b],
                              [record['spacing_m']], 1, record['method'])
            logger(f'  [Reconstrução] {len(reconstructed)} entrelinhas completas.')
            continue
        if len(block_lines) < 2:
            logger("  [INFO] Menos de duas geometrias; bloco ignorado.")
            continue

        # In local mode, retain only reference-supported straight candidates
        # that can later fill a detected gap; inferred rows are never used.
        if args.input_kind == 'rows' and block_geom is not None and block_geom.geom_type == 'Polygon':
            try:
                reference_records, _ = reconstruct_block(
                    block_lines, block_geom, min_spacing=args.min_row_spacing,
                    max_spacing=args.max_row_spacing, spacing_m=args.spacing_m,
                    input_kind='rows', boundary_margin_m=args.boundary_margin_m,
                    min_length_m=args.min_segment_length, max_deviation_m=args.max_deviation_m,
                )
            except ValueError:
                reference_records = None
            for record in reference_records or ():
                if record.get('method') == 'REFERENCE':
                    gap_reference_candidates.setdefault(field_id, []).append(
                        (record, block_indices[record['source_a']], block_indices[record['source_b']],
                         parent_id, field_id)
                    )

        tree = STRtree(block_lines)
        block_lengths = lengths[block_indices]
        pair_data = {}

        # A cada ponto da linha âncora, busca somente vizinhos cujo comprimento
        # não seja maior que o da âncora. Assim cada par é processado a partir
        # da fileira maior, nunca a partir da menor.
        for anchor_idx, anchor_line in enumerate(block_lines):
            if anchor_line.length < 1.0:
                continue

            # Expanded bounds include every possible normal probe and recovery
            # point, without comparing the anchor against the entire block.
            x0, y0, x1, y1 = anchor_line.bounds
            radius = args.max_row_spacing
            candidates = tree.query(box(x0-radius, y0-radius, x1+radius, y1+radius))
            anchor_length = block_lengths[anchor_idx]
            eligible_indices = {int(j) for j in candidates if j != anchor_idx and (
                block_lengths[j] < anchor_length or
                (np.isclose(block_lengths[j], anchor_length) and j > anchor_idx))}

            if not eligible_indices:
                continue

            previous_left_idx = None
            previous_left_distance = None
            previous_right_idx = None
            previous_right_distance = None

            for anchor_distance in sample_distances(anchor_line.length, args.sample_step):
                anchor_point = anchor_line.interpolate(float(anchor_distance))
                anchor_tangent = local_tangent(
                    anchor_line,
                    float(anchor_distance),
                    args.tangent_window,
                )
                if anchor_tangent is None:
                    continue

                normal = np.array([-anchor_tangent[1], anchor_tangent[0]], dtype=float)
                left_candidates, right_candidates = find_neighbor_candidates(
                    anchor_idx,
                    anchor_point,
                    anchor_tangent,
                    normal,
                    block_lines,
                    tree,
                    args.min_row_spacing,
                    args.max_row_spacing,
                    args.tangent_window,
                    args.max_tangent_angle,
                    eligible_indices,
                    preferred_indices={idx for idx in (previous_left_idx, previous_right_idx) if idx is not None},
                    recovery_tangent_angle=args.recovery_tangent_angle,
                )

                left = choose_stable_candidate(
                    left_candidates,
                    previous_left_idx,
                    previous_left_distance,
                    spacing_jump,
                )
                right = choose_stable_candidate(
                    right_candidates,
                    previous_right_idx,
                    previous_right_distance,
                    spacing_jump,
                )

                # Uma linha que aparece simultaneamente dos dois lados da
                # normal não define um pareamento seguro nesta amostra.
                if left is not None and right is not None and left[0] == right[0]:
                    left = None
                    right = None

                if left is None:
                    previous_left_idx = None
                    previous_left_distance = None
                else:
                    previous_left_idx = left[0]
                    previous_left_distance = left[2]
                    pair_key = (min(anchor_idx, left[0]), max(anchor_idx, left[0]), "left")
                    midpoint = Point(
                        (anchor_point.x + left[1].x) / 2.0,
                        (anchor_point.y + left[1].y) / 2.0,
                    )
                    pair_data.setdefault(pair_key, []).append(
                        (float(anchor_distance), midpoint, float(left[2]), anchor_tangent.copy())
                    )

                if right is None:
                    previous_right_idx = None
                    previous_right_distance = None
                else:
                    previous_right_idx = right[0]
                    previous_right_distance = right[2]
                    pair_key = (min(anchor_idx, right[0]), max(anchor_idx, right[0]), "right")
                    midpoint = Point(
                        (anchor_point.x + right[1].x) / 2.0,
                        (anchor_point.y + right[1].y) / 2.0,
                    )
                    pair_data.setdefault(pair_key, []).append(
                        (float(anchor_distance), midpoint, float(right[2]), anchor_tangent.copy())
                    )

        block_results = []
        for pair_key, samples in pair_data.items():
            idx1, idx2 = pair_key[:2]

            # Importante: uma única LineString não deve atravessar um trecho
            # em que não houve correspondência ou em que a correspondência
            # pulou de posição. A saída é dividida nesses pontos.
            runs = split_contiguous_samples(
                samples,
                max_bridge_gap=args.max_bridge_gap,
                max_midpoint_jump=max(args.sample_step * 3.0, args.max_row_spacing * 0.5),
                min_points=args.min_points_per_segment,
            )

            for segment_no, run in enumerate(runs, start=1):
                # Remove pontos duplicados consecutivos sem simplificar a forma.
                cleaned = []
                for item in run:
                    if cleaned and item[1].distance(cleaned[-1][1]) < 1e-4:
                        continue
                    cleaned.append(item)
                if len(cleaned) < args.min_points_per_segment:
                    continue

                midline = LineString([item[1].coords[0] for item in cleaned])
                if midline.is_empty or midline.length <= EPS:
                    continue
                if midline.length < args.min_segment_length:
                    continue

                output_line = midline
                if args.extend_to_boundary and block_geom is not None:
                    output_line = extend_line_to_boundary(output_line, block_geom)

                distances = np.array([item[2] for item in cleaned], dtype=float)
                # Restrict derived geometry to its own field and exclusions.
                restricted = output_line.intersection(block_geom) if block_geom is not None else output_line
                output_parts = [restricted] if restricted.geom_type == "LineString" else [
                    part for part in getattr(restricted, "geoms", []) if part.geom_type == "LineString"]
                for output_part in output_parts:
                    if output_part.length < args.min_segment_length:
                        continue
                    block_results.append(
                      (
                        output_part,
                        distances,
                        block_indices[idx1],
                        block_indices[idx2],
                        segment_no,
                      )
                    )

        logger(f"  Entrelinhas/trechos gerados: {len(block_results)}")
        for geom, distances, source_a, source_b, segment_no in block_results:
            append_result(geom, source_a, source_b, distances, segment_no, 'LOCAL_CURVED')

    logger(f'[OK] Entrelinhas/trechos gerados: {len(features)}')
    if short_interrows_removed:
        logger(f'[INFO] {short_interrows_removed} entrelinha(s) com menos de 20 m removida(s) após recorte e simplificação.')

    def row_direction(line):
        coords = list(line.coords)
        dx = float(coords[-1][0] - coords[0][0])
        dy = float(coords[-1][1] - coords[0][1])
        return float(np.arctan2(dy, dx)), float(line.length)

    def predominant_axis(geometries):
        angles, weights = [], []
        for geom in geometries:
            if geom is None or geom.is_empty or geom.geom_type != 'LineString':
                continue
            angle, length = row_direction(geom)
            if length > EPS:
                angles.append(angle)
                weights.append(length)
        if not angles:
            return None
        angles = np.asarray(angles, dtype=float)
        weights = np.asarray(weights, dtype=float)
        return float(0.5 * np.arctan2(
            np.sum(weights * np.sin(2 * angles)),
            np.sum(weights * np.cos(2 * angles)),
        ) % np.pi)

    def angular_difference(angle, axis):
        difference = abs(angle - axis) % np.pi
        return min(difference, np.pi - difference)

    # Match the inspector's length-weighted, undirected axis. Rotate only
    # outliers, and accept a change only if the line stays within its field
    # and does not introduce a crossing or overlap with another interrow.
    geometries = [feature['geometry'] for feature in features]
    limits = {key: unary_union(value) for key, value in field_boundaries.items()}

    def spacing_layout(current_geometries):
        axis = predominant_axis(current_geometries)
        if axis is None:
            return None, [], 0.0
        across = np.array([-np.sin(axis), np.cos(axis)])
        ranked = []
        for idx, geom in enumerate(current_geometries):
            if geom is None or geom.is_empty or geom.geom_type != 'LineString':
                continue
            coords = list(geom.coords)
            midpoint = 0.5 * (np.asarray(coords[0][:2]) + np.asarray(coords[-1][:2]))
            ranked.append((float(np.dot(midpoint, across)), idx))
        ranked.sort()
        pairs = []
        for (offset_a, idx_a), (offset_b, idx_b) in zip(ranked, ranked[1:]):
            if current_geometries[idx_a].hausdorff_distance(current_geometries[idx_b]) < 0.5:
                continue
            pairs.append((offset_a, idx_a, offset_b, idx_b, offset_b - offset_a))
        if not pairs:
            return axis, (ranked, pairs), 0.0
        return axis, (ranked, pairs), float(np.median([pair[4] for pair in pairs]))

    def interrow_quality(index):
        """Rank evidence: plant-supported curves/references beat grid fills."""
        feature = features[index]
        method = str(feature.get('method', '')).upper()
        method_rank = {
            'LOCAL_CURVED': 4,
            'REFERENCE': 4,
            'ESTIMATED_GRID': 3,
            'ESTIMATED': 3,
            'INFERRED': 2,
            'GAP_FILLED': 1,
        }.get(method, 3)
        variability = float(feature.get('dist_max', 0.0) or 0.0) - float(
            feature.get('dist_min', 0.0) or 0.0
        )
        return (
            method_rank,
            float(feature.get('reference_len', 0.0) or 0.0),
            min(float(feature.get('row_len_1', 0.0) or 0.0),
                float(feature.get('row_len_2', 0.0) or 0.0)),
            -variability,
            float(current_geometry_length(geometries[index])),
        )

    def current_geometry_length(geom):
        return sum(float(part.length) for part in line_parts(geom)) if geom is not None else 0.0

    def remove_redundant_interrows():
        """Remove only same-field duplicate/overlap with a clear lower score."""
        nonlocal features, geometries
        if len(geometries) < 2:
            return
        tree = STRtree(geometries)
        removed = set()
        for index, geom in enumerate(geometries):
            if index in removed or geom is None or geom.is_empty:
                continue
            for other_value in tree.query(geom.buffer(0.5), predicate='intersects'):
                other = int(other_value)
                if other <= index or other in removed:
                    continue
                if features[index]['field_id'] != features[other]['field_id']:
                    continue
                other_geom = geometries[other]
                min_length = min(float(geom.length), float(other_geom.length))
                if min_length <= EPS:
                    continue
                overlap = float(geom.intersection(other_geom).length) / min_length
                duplicate = geom.hausdorff_distance(other_geom) < 0.5
                if not duplicate and overlap < 0.25:
                    continue
                quality_a, quality_b = interrow_quality(index), interrow_quality(other)
                loser = other if quality_a >= quality_b else index
                winner = index if loser == other else other
                # Equal quality is resolved only for a geometric duplicate or
                # substantial overlap, where retaining both is demonstrably
                # redundant. Stable order keeps the first candidate.
                if quality_a == quality_b and not (duplicate or overlap >= 0.25):
                    continue
                removed.add(loser)
                spacing_tight_issues.append(
                    f'Talhão {features[winner]["field_id"]}: entrelinhas '
                    f'{features[winner]["row_a"]}–{features[winner]["row_b"]} e '
                    f'{features[loser]["row_a"]}–{features[loser]["row_b"]} '
                    f'{"duplicadas" if duplicate else f"com sobreposição de {overlap:.0%}"}; '
                    f'removida a de menor qualidade ({features[loser]["method"]}).'
                )
                if loser == index:
                    break
        if removed:
            features = [feature for idx, feature in enumerate(features) if idx not in removed]
            geometries = [geom for idx, geom in enumerate(geometries) if idx not in removed]

    remove_redundant_interrows()

    # Only fill a gap with a line reconstructed between two observed planting
    # rows. Candidate lines marked inferred by the grid builder are excluded,
    # so empty headlands or genuinely unplanted patches are not filled.
    axis, layout, typical_spacing = spacing_layout(geometries)
    inserted = 0
    if typical_spacing > 0 and layout:
        ranked, pairs = layout
        across = np.array([-np.sin(axis), np.cos(axis)])
        for offset_a, idx_a, offset_b, idx_b, gap in pairs:
            if gap <= 1.5 * typical_spacing:
                continue
            left_feature, right_feature = features[idx_a], features[idx_b]
            field_id = left_feature['field_id']
            if field_id != right_feature['field_id']:
                spacing_gap_issues.append(
                    f'Entre {left_feature["row_a"]}–{left_feature["row_b"]} e '
                    f'{right_feature["row_a"]}–{right_feature["row_b"]}: vão de {gap:.2f} m '
                    f'(típico {typical_spacing:.2f} m) entre talhões distintos; mantido.'
                )
                continue
            intervals = max(2, int(round(gap / typical_spacing)))
            local_spacing = gap / intervals
            if local_spacing < 0.6 * typical_spacing:
                spacing_gap_issues.append(
                    f'Talhão {field_id}: vão de {gap:.2f} m não permite inserção sem '
                    'criar espaçamento inferior a 0,6 do típico; mantido.'
                )
                continue
            candidates = gap_reference_candidates.get(field_id, [])
            additions = []
            all_targets_found = True
            for part_no in range(1, intervals):
                target = offset_a + gap * part_no / intervals
                candidate_entry = min(
                    candidates,
                    key=lambda entry: abs(float(np.dot(
                        0.5 * (np.asarray(entry[0]['geometry'].coords[0][:2]) +
                               np.asarray(entry[0]['geometry'].coords[-1][:2])), across
                    )) - target),
                    default=None,
                )
                if candidate_entry is None:
                    continue
                record, source_a, source_b, parent_id, candidate_field = candidate_entry
                candidate, vertex_issue = simplify_interrow(record['geometry'])
                if (vertex_issue or vertex_count(candidate) > 80
                        or sum(float(part.length) for part in line_parts(candidate)) < 20.0):
                    all_targets_found = False
                    continue
                coords = list(candidate.coords)
                candidate_offset = float(np.dot(
                    0.5 * (np.asarray(coords[0][:2]) + np.asarray(coords[-1][:2])), across
                ))
                if abs(candidate_offset - target) > 0.3 * typical_spacing:
                    continue
                source_pair = {source_a, source_b}
                replacement_idx = next((idx for idx, feature in enumerate(features)
                                         if feature['field_id'] == field_id
                                         and {feature['source_a'], feature['source_b']} == source_pair
                                         and geometries[idx] is not None
                                         and geometries[idx].geom_type == 'LineString'
                                         and abs(float(np.dot(
                                             0.5 * (np.asarray(geometries[idx].coords[0][:2]) +
                                                    np.asarray(geometries[idx].coords[-1][:2])), across
                                         )) - candidate_offset) > 0.3 * typical_spacing), None)
                boundary = limits.get(field_id)
                if (boundary is None or not boundary.covers(candidate) or not candidate.is_valid
                        or not candidate.is_simple or candidate.length < 20.0):
                    all_targets_found = False
                    continue
                if any(candidate.hausdorff_distance(other) < 0.5 for idx, other in enumerate(geometries)
                       if other is not None and idx != replacement_idx):
                    all_targets_found = False
                    continue
                if any(candidate.crosses(other) or candidate.overlaps(other)
                       for idx, other in enumerate(geometries)
                       if other is not None and idx != replacement_idx):
                    all_targets_found = False
                    continue
                if any(candidate.crosses(other[0]) or candidate.overlaps(other[0]) for other in additions):
                    all_targets_found = False
                    continue
                additions.append((candidate, source_a, source_b, parent_id, candidate_field, record,
                                  candidate_offset, replacement_idx))
            offsets_after = [offset_a] + sorted(item[6] for item in additions) + [offset_b]
            new_gaps = np.diff(offsets_after)
            valid_spacing = (len(additions) == intervals - 1 and all_targets_found
                             and np.all(new_gaps >= 0.6 * typical_spacing)
                             and np.all(new_gaps <= 1.5 * typical_spacing))
            if not valid_spacing:
                continue
            for candidate, source_a, source_b, parent_id, candidate_field, record, _, replacement_idx in additions:
                spacing = float(record['spacing_m'])
                len_a, len_b = lengths[source_a], lengths[source_b]
                new_feature = dict(
                    geometry=candidate, dist_mean=spacing, dist_min=spacing, dist_max=spacing,
                    row_len_1=float(len_a), row_len_2=float(len_b), reference_len=float(max(len_a, len_b)),
                    source_a=int(source_a), source_b=int(source_b), segment_no=1,
                    parent_id=parent_id, field_id=candidate_field,
                    row_a=row_ids[source_a], row_b=row_ids[source_b],
                    method='GAP_FILLED', spacing_m=spacing,
                    _spacing_adjusted=replacement_idx is not None,
                )
                if replacement_idx is not None:
                    new_feature['method'] = features[replacement_idx]['method']
                    features[replacement_idx] = new_feature
                    geometries[replacement_idx] = candidate
                else:
                    features.append(new_feature)
                    geometries.append(candidate)
                    inserted += 1
        if inserted:
            logger(f'[INFO] {inserted} entrelinha(s) ausente(s) reconstruída(s) entre linhas reais de plantio.')

    _, post_fill_layout, post_fill_spacing = spacing_layout(geometries)
    if post_fill_spacing > 0 and post_fill_layout:
        _, post_fill_pairs = post_fill_layout
        created_tight_gap = any(
            gap < 0.6 * post_fill_spacing
            and (features[idx_a]['method'] == 'GAP_FILLED' or features[idx_b]['method'] == 'GAP_FILLED'
                 or features[idx_a].get('_spacing_adjusted') or features[idx_b].get('_spacing_adjusted'))
            for _, idx_a, _, idx_b, gap in post_fill_pairs
        )
        if created_tight_gap:
            spacing_gap_issues.append(
                'Linhas reconstruídas foram descartadas porque causariam espaçamento '
                'inferior a 0,6 vez o típico após recalcular a mediana.'
            )
            kept = [(feature, geom) for feature, geom in zip(features, geometries)
                    if feature['method'] != 'GAP_FILLED' and not feature.get('_spacing_adjusted')]
            features = [item[0] for item in kept]
            geometries = [item[1] for item in kept]

    # Resolve SPACING_TIGHT with the same cross-field axis, ranking and median
    # used above for SPACING_GAP. Remove only a lower-evidence generated line,
    # and only when its removal does not create a >1.5x gap or leave the same
    # number of tight pairs. Plant-supported lines are never shifted over rows.
    for _ in range(max(1, len(features))):
        _, layout, typical = spacing_layout(geometries)
        if not layout or typical <= 0:
            break
        _, pairs = layout
        tight_pairs = [
            pair for pair in pairs
            if pair[4] < 0.6 * typical
            and features[pair[1]]['field_id'] == features[pair[3]]['field_id']
        ]
        if not tight_pairs:
            break
        changed = False
        before_tight_count = len(tight_pairs)
        for _, idx_a, _, idx_b, gap in tight_pairs:
            candidates = [index for index in (idx_a, idx_b)
                          if str(features[index].get('method', '')).upper()
                          in ('GAP_FILLED', 'INFERRED', 'ESTIMATED', 'ESTIMATED_GRID')]
            if not candidates:
                continue
            loser = min(candidates, key=interrow_quality)
            trial_geometries = [geom for idx, geom in enumerate(geometries) if idx != loser]
            _, trial_layout, trial_typical = spacing_layout(trial_geometries)
            if not trial_layout or trial_typical <= 0:
                continue
            trial_features = [feature for idx, feature in enumerate(features) if idx != loser]
            _, trial_pairs = trial_layout
            trial_tight = [
                pair for pair in trial_pairs
                if pair[4] < 0.6 * trial_typical
                and trial_features[pair[1]]['field_id'] == trial_features[pair[3]]['field_id']
            ]
            trial_gap = any(pair[4] > 1.5 * trial_typical for pair in trial_pairs)
            if trial_gap or len(trial_tight) >= before_tight_count:
                continue
            spacing_tight_issues.append(
                f'Talhão {features[loser]["field_id"]}: intervalo de {gap:.2f} m '
                f'(típico {typical:.2f} m); removida entrelinha redundante de '
                f'menor evidência ({features[loser]["method"]}) sem criar SPACING_GAP.'
            )
            features.pop(loser)
            geometries.pop(loser)
            changed = True
            break
        if changed:
            continue
        for _, idx_a, _, idx_b, gap in tight_pairs:
            spacing_tight_issues.append(
                f'Talhão {features[idx_a]["field_id"]}: espaçamento de {gap:.2f} m '
                f'(típico {typical:.2f} m) entre entrelinhas '
                f'{features[idx_a]["row_a"]}–{features[idx_a]["row_b"]} e '
                f'{features[idx_b]["row_a"]}–{features[idx_b]["row_b"]}; mantidas, '
                'pois corrigir exigiria deslocar linha apoiada no plantio ou criaria SPACING_GAP.'
            )
        break

    original_geometries = list(geometries)
    max_angle = np.radians(30.0)
    target_angle = np.radians(29.9)
    for _ in range(3):
        axis = predominant_axis(geometries)
        if axis is None:
            break
        changed = False
        for idx, geom in enumerate(geometries):
            if geom is None or geom.is_empty or geom.geom_type != 'LineString':
                continue
            angle, _ = row_direction(geom)
            offset = (angle - axis + np.pi / 2) % np.pi - np.pi / 2
            if abs(offset) <= max_angle:
                continue
            rotation = np.copysign(target_angle, offset) - offset
            candidate = rotate_geometry(geom, float(np.degrees(rotation)), origin='centroid')
            boundary = limits.get(features[idx]['field_id'])
            if (not candidate.is_valid or not candidate.is_simple or boundary is None
                    or not boundary.covers(candidate)):
                continue
            introduces_intersection = False
            for other_idx, other in enumerate(geometries):
                if other_idx == idx or other is None or other.is_empty:
                    continue
                original_other = original_geometries[other_idx]
                if ((candidate.crosses(other) and not geom.crosses(original_other))
                        or (candidate.overlaps(other) and not geom.overlaps(original_other))):
                    introduces_intersection = True
                    break
            if introduces_intersection:
                continue
            geometries[idx] = candidate
            changed = True
        if not changed:
            break

    # Recalculate the shared axis after the corrections and retain an explicit
    # report for any line that could not be corrected safely.
    final_axis = predominant_axis(geometries)
    if final_axis is not None:
        for idx, geom in enumerate(geometries):
            if geom is None or geom.is_empty or geom.geom_type != 'LineString':
                continue
            angle, _ = row_direction(geom)
            deviation = angular_difference(angle, final_axis)
            if deviation > max_angle:
                issue = dict(row_a=str(features[idx]['row_a']), row_b=str(features[idx]['row_b']),
                             field_id=features[idx]['field_id'], deviation_deg=float(np.degrees(deviation)),
                             reason='não foi possível corrigir sem sair da bordadura ou criar cruzamento/sobreposição')
                row_misalignment_issues.append(issue)
                logger(f'  [AVISO] Entrelinha {issue["row_a"]}–{issue["row_b"]} permanece desalinhada '
                       f'{issue["deviation_deg"]:.1f}°; correção segura não encontrada.')
    for feature, geom in zip(features, geometries):
        feature['geometry'] = geom

    if adjust_maneuvers:
        maneuver_uncertainty_issues = _correct_uncertain_turns(
            features, geometries, field_boundaries, gdf_crs,
            border_buffer_m=maneuver_border_buffer_m,
            filename='predicao_entrelinhas.shp',
            logger=logger,
        )
    else:
        maneuver_uncertainty_issues = ['A validação das manobras será feita na entrega final.']

    # Recalculate the spacing median after insertion and record any remaining
    # large gaps, including gaps with no reference-supported planting pair.
    final_axis, final_layout, final_typical = spacing_layout(geometries)
    if final_typical > 0 and final_layout:
        _, final_pairs = final_layout
        for offset_a, idx_a, offset_b, idx_b, gap in final_pairs:
            if (gap < 0.6 * final_typical
                    and features[idx_a]['field_id'] == features[idx_b]['field_id']):
                spacing_tight_issues.append(
                    f'Talhão {features[idx_a]["field_id"]}: espaçamento final de '
                    f'{gap:.2f} m (típico {final_typical:.2f} m) entre entrelinhas '
                    f'{features[idx_a]["row_a"]}–{features[idx_a]["row_b"]} e '
                    f'{features[idx_b]["row_a"]}–{features[idx_b]["row_b"]}; '
                    'permaneceu após validar alinhamento e limites do talhão.'
                )
            if gap > 1.5 * final_typical:
                spacing_gap_issues.append(
                    f'Talhão/camadas {features[idx_a]["field_id"]}: vão de {gap:.2f} m entre '
                    f'{features[idx_a]["row_a"]}–{features[idx_a]["row_b"]} e '
                    f'{features[idx_b]["row_a"]}–{features[idx_b]["row_b"]} '
                    f'(espaçamento típico {final_typical:.2f} m); sem correção segura '
                    'ou sem evidência de plantio contínuo.'
                )

    columns = ['geometry', 'dist_mean', 'dist_min', 'dist_max', 'row_len_1', 'row_len_2',
               'reference_len', 'source_a', 'source_b', 'segment_no', 'parent_id', 'field_id',
               'row_a', 'row_b', 'method', 'spacing_m']
    output_gdf = gpd.GeoDataFrame(features, columns=columns, geometry='geometry', crs=gdf_crs)
    output_gdf['length_m'] = output_gdf.geometry.length
    output_gdf = output_gdf.to_crs('EPSG:4326')
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'entrelinhas_diagnostico.json'), 'w', encoding='utf-8') as stream:
        json.dump(dict(completion_mode=args.completion_mode, input_kind=args.input_kind,
                       blocks=reconstruction_diagnostics,
                       row_vertex_limit_issues=row_vertex_limit_issues,
                       row_misalignment_issues=row_misalignment_issues,
                       spacing_gap_issues=spacing_gap_issues,
                       spacing_tight_issues=spacing_tight_issues,
                       maneuver_uncertainty_issues=maneuver_uncertainty_issues),
                  stream, ensure_ascii=False, indent=2)
    with open(os.path.join(output_dir, 'relatorio_row_misaligned.txt'), 'w', encoding='utf-8') as stream:
        stream.write('Relatório ROW_MISALIGNED\n')
        if row_misalignment_issues:
            for issue in row_misalignment_issues:
                stream.write(
                    f'Entrelinha {issue["row_a"]}–{issue["row_b"]} ({issue["field_id"]}): '
                    f'desvio final de {issue["deviation_deg"]:.1f}°; {issue["reason"]}.\n'
                )
        else:
            stream.write('Nenhuma entrelinha permaneceu com desvio superior a 30°.\n')
    with open(os.path.join(output_dir, 'relatorio_spacing_gap.txt'), 'w', encoding='utf-8') as stream:
        stream.write('Relatório SPACING_GAP\n')
        if spacing_gap_issues:
            stream.write('\n'.join(spacing_gap_issues) + '\n')
        else:
            stream.write('Nenhum espaçamento superior a 1,5 vez o típico permaneceu.\n')
    with open(os.path.join(output_dir, 'relatorio_spacing_tight.txt'), 'w', encoding='utf-8') as stream:
        stream.write('Relatório SPACING_TIGHT\n')
        if spacing_tight_issues:
            stream.write('\n'.join(spacing_tight_issues) + '\n')
        else:
            stream.write('Nenhum espaçamento inferior a 0,6 vez o típico permaneceu.\n')
    with open(os.path.join(output_dir, 'relatorio_turn_unsure.txt'), 'w', encoding='utf-8') as stream:
        stream.write('Relatório de manobras incertas e ROW_SHORTENED\n')
        if maneuver_uncertainty_issues:
            stream.write('\n'.join(maneuver_uncertainty_issues) + '\n')
        else:
            stream.write('Nenhuma manobra incerta ou ROW_SHORTENED permaneceu após a revalidação.\n')
    path = os.path.join(output_dir, 'predicao_entrelinhas.geojson')
    output_gdf.to_file(path, driver='GeoJSON')
    if not output_gdf.empty:
        shp_dir = os.path.join(output_dir, 'shp')
        os.makedirs(shp_dir, exist_ok=True)
        output_gdf.to_file(os.path.join(shp_dir, 'predicao_entrelinhas.shp'))
    return path, len(output_gdf)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Reconstrói entrelinhas completas por talhão, com grade estimada quando necessário."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input_lines", "-i", required=True, help="Arquivo de linhas.")
    parser.add_argument("--talhao_path", "-t", default=None, help="Limite do talhão.")
    parser.add_argument(
        "--output_dir", "-o", default="data/outputs/entrelinhas_curvas",
        help="Diretório dos resultados.",
    )
    parser.add_argument("--min_row_spacing", type=float, default=DEFAULTS.min_row_spacing, help="Espaçamento mínimo.")
    parser.add_argument("--max_row_spacing", type=float, default=DEFAULTS.max_row_spacing, help="Espaçamento máximo.")
    parser.add_argument('--completion_mode', choices=['complete', 'local'], default=DEFAULTS.completion_mode,
                        help='Reconstrói talhões coerentes; local conserva o pareamento anterior.')
    parser.add_argument('--spacing_m', type=float, default=DEFAULTS.spacing_m,
                        help='Espaçamento conhecido; obrigatório para uma referência única.')
    parser.add_argument('--input_kind', choices=['rows', 'interrows'], default=DEFAULTS.input_kind,
                        help='Centros de plantio ou entrelinhas já existentes; define a posição da saída.')
    parser.add_argument('--boundary_margin_m', type=float, default=DEFAULTS.boundary_margin_m)
    parser.add_argument('--max_deviation_m', type=float, default=DEFAULTS.max_deviation_m,
                        help='Desvio máximo de uma referência retilínea antes de usar o método curvo.')
    parser.add_argument('--exclusion_path', action='append', default=[],
                        help='Obstáculos a recortar; pode ser repetido.')
    parser.add_argument('--exclusion_margin_m', type=float, default=DEFAULTS.exclusion_margin_m)
    parser.add_argument('--maneuver_border_buffer_m', type=float, default=7.0,
                        help='Recuo operacional da bordadura, em metros, usado para revalidar manobras.')
    parser.add_argument(
        "--sample_step", type=float, default=DEFAULTS.sample_step,
        help="Passo de amostragem ao longo da referência; reduza para 0.25 em curvas fechadas.",
    )
    parser.add_argument(
        "--tangent_window", type=float, default=DEFAULTS.tangent_window,
        help="Janela usada para calcular a tangente local.",
    )
    parser.add_argument(
        "--max_tangent_angle", type=float, default=DEFAULTS.max_tangent_angle,
        help="Ângulo máximo entre as direções das fileiras vizinhas novas.",
    )
    parser.add_argument(
        "--recovery_tangent_angle", type=float, default=DEFAULTS.recovery_tangent_angle,
        help=(
            "Ângulo máximo de recuperação do mesmo vizinho em curvas críticas. "
            "Não é usado para aceitar uma linha nova."
        ),
    )
    parser.add_argument(
        "--max_bridge_gap", type=float, default=DEFAULTS.max_bridge_gap,
        help=(
            "Maior lacuna, em metros ao longo da referência, que pode ficar "
            "dentro da mesma entrelinha. Lacunas maiores geram feições separadas."
        ),
    )
    parser.add_argument(
        "--max_spacing_jump", type=float, default=DEFAULTS.max_spacing_jump,
        help="Variação máxima de espaçamento entre amostras consecutivas.",
    )
    parser.add_argument(
        "--min_points_per_segment", type=int, default=DEFAULTS.min_points_per_segment,
        help="Número mínimo de amostras para aceitar um trecho de entrelinha.",
    )
    parser.add_argument(
        "--min_segment_length", type=float, default=DEFAULTS.min_segment_length,
        help="Comprimento mínimo, em metros, para manter um trecho de saída.",
    )
    parser.add_argument(
        "--extend_to_boundary", action="store_true", default=DEFAULTS.extend_to_boundary,
        help="Estende cada trecho até o limite do talhão; desativado por segurança.",
    )

    args = parser.parse_args()
    options = InterrowOptions(**{field.name: getattr(args, field.name) for field in fields(InterrowOptions)})
    return generate_interrows(args.input_lines, args.talhao_path, args.output_dir,
                             options=options, exclusion_paths=args.exclusion_path,
                             maneuver_border_buffer_m=args.maneuver_border_buffer_m)
