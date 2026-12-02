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
import json
import os

from dataclasses import fields
from shapely import length as geometry_length
from src.interrow_reconstruction import DEFAULTS, InterrowOptions, reconstruct_block, line_parts

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString, Point, box
from shapely.strtree import STRtree
from shapely.ops import unary_union, linemerge


EPS = 1e-12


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
                       exclusion_paths=(), logger=print):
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
    lengths = geometry_length(np.asarray(lines, dtype=object))
    row_ids = original_gdf['row_id'].astype(str).to_numpy() if 'row_id' in original_gdf else np.arange(len(lines)).astype(str)

    def append_result(geometry, source_a, source_b, distances, segment_no, method):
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
    columns = ['geometry', 'dist_mean', 'dist_min', 'dist_max', 'row_len_1', 'row_len_2',
               'reference_len', 'source_a', 'source_b', 'segment_no', 'parent_id', 'field_id',
               'row_a', 'row_b', 'method', 'spacing_m']
    output_gdf = gpd.GeoDataFrame(features, columns=columns, geometry='geometry', crs=gdf_crs)
    output_gdf['length_m'] = output_gdf.geometry.length
    output_gdf = output_gdf.to_crs('EPSG:4326')
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'entrelinhas_diagnostico.json'), 'w', encoding='utf-8') as stream:
        json.dump(dict(completion_mode=args.completion_mode, input_kind=args.input_kind,
                       blocks=reconstruction_diagnostics), stream, ensure_ascii=False, indent=2)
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
                             options=options, exclusion_paths=args.exclusion_path)
