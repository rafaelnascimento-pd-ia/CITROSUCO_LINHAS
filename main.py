# -*- coding: utf-8 -*-
import argparse
import os
import sys
import subprocess
import tempfile
import shutil
from dataclasses import replace

# Desativa PyGEOS para compatibilidade com Shapely 2.0+ e suprime warning
os.environ['USE_PYGEOS'] = '0'
# Permite OpenMP duplicado entre PyTorch e OpenCV no Windows
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import yaml
import torch
import rasterio
import geopandas as gpd
import numpy as np
from pyproj import Transformer
from shapely import make_valid
from shapely.geometry import LineString, MultiLineString, Polygon, MultiPolygon
from shapely.ops import linemerge, unary_union

from src.inference import run_inference, run_segmented_inference_pipeline
from src.postprocess import run_postprocessing
from src.interrow_reconstruction import DEFAULTS
from src.interrows import generate_interrows as run_interrows, NoDetectedLinesError


SHAPEFILE_EXTENSIONS = frozenset({'.shp', '.shx', '.dbf', '.prj', '.cpg', '.qix', '.sbn', '.sbx'})


def load_config(config_path):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuração não encontrada: {config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def normalize_path(path, base_dir=None):
    if not path:
        return None
    if base_dir and not os.path.isabs(path):
        path = os.path.join(base_dir, path)
    return os.path.abspath(path)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def read_prob_map_from_raster(raster_path):
    with rasterio.open(raster_path) as src:
        prob_map = src.read(1).astype('float32')
        if prob_map.max() > 1.0:
            prob_map = prob_map / 255.0
        return prob_map, src.transform, src.crs


def wrap_with_defaults(cfg):
    defaults = {
        'data_dir': 'data',
        'models_dir': 'models',
        'output_dir': 'data',
        'encoder_name': 'resnet18',
        'buffer_size': 1.37,
        'tile_size': 256,
        'stride': 128,
        'append': False,
        'val_size': 0.15,
        'test_size': 0.10,
        'epochs': 10,
        'batch_size': 2,
        'lr': 0.0001,
        'early_stopping_patience': 20,
        'min_delta': 0.001,
        'skip_preprocess': False,
        'threshold': 0.5,
        'min_area_m2': 10.0,
        'close_size': 5,
        'open_size': 3,
        'skip_postprocess': False,
        'export_as_lines': False,
        'profile': 'tiro_reto',
        'calc_entrelinhas': False,
        'extend_to_boundary': None,
        'min_row_spacing_m': DEFAULTS.min_row_spacing,
        'max_row_spacing_m': DEFAULTS.max_row_spacing,
        'interrow_completion_mode': DEFAULTS.completion_mode,
        'interrow_spacing_m': DEFAULTS.spacing_m,
        'interrow_boundary_margin_m': DEFAULTS.boundary_margin_m,
        'interrow_max_deviation_m': DEFAULTS.max_deviation_m,
        'centerline_method': 'skeleton_v2',
        'merge_method': 'spatial_cost',
        'dedup_method': 'overlap_parallelism',
        'min_tile_coverage': 0.0,
        'resample_step_m': 1.0,
        'gsd_m': None,
        'prob_refinement_enabled': False,
        'prob_refinement_weight': 0.5,
        'prob_search_radius_m': 1.5,
        'prob_max_shift_m': 0.75,
        'curvature_control_enabled': False,
        'max_curvature': None,
        'corridor_validation_enabled': False,
        'topology_validation_enabled': True,
        'write_run_metadata_file': True,
        'field_partition': {},
    }
    for key, value in defaults.items():
        cfg.setdefault(key, value)
    return cfg


def normalize_dataset_entry(dataset, base_dir=None):
    dataset['gpkg_path'] = normalize_path(dataset.get('gpkg_path'), base_dir)
    dataset['lines_path'] = normalize_path(dataset.get('lines_path'), base_dir)
    dataset['talhao_path'] = normalize_path(dataset.get('talhao_path'), base_dir)
    return dataset


def normalize_config_paths(cfg, base_dir=None):
    cfg['data_dir'] = normalize_path(cfg.get('data_dir'), base_dir)
    cfg['models_dir'] = normalize_path(cfg.get('models_dir'), base_dir)
    cfg['output_dir'] = normalize_path(cfg.get('output_dir'), base_dir)
    restricted_paths = cfg.get('area_restrita_path')
    if isinstance(restricted_paths, (list, tuple)):
        cfg['area_restrita_path'] = [normalize_path(path, base_dir) for path in restricted_paths]
    else:
        cfg['area_restrita_path'] = normalize_path(restricted_paths, base_dir)
    return cfg


def export_restricted_area_shapefile(input_path, output_dir):
    """Export polygon restrictions as a 3D MultiPolygon Shapefile in local UTM."""
    input_paths = input_path if isinstance(input_path, (list, tuple)) else [input_path]
    geographic_geometries = []
    for path in input_paths:
        gdf = gpd.read_file(path)
        if gdf.empty or gdf.crs is None:
            raise ValueError(f'Área restrita vazia ou sem CRS definido: {path}')
        geographic_geometries.extend(
            make_valid(geom)
            for geom in gdf.to_crs('EPSG:4326').geometry
            if geom is not None and not geom.is_empty
        )
    geographic = gpd.GeoDataFrame(geometry=geographic_geometries, crs='EPSG:4326')
    center = geographic.geometry.unary_union.centroid
    zone = max(1, min(60, int((center.x + 180) // 6) + 1))
    epsg = (32600 if center.y >= 0 else 32700) + zone
    projected = geographic.to_crs(epsg=epsg)

    polygons = []
    for geom in projected.geometry:
        if geom is None or geom.is_empty:
            continue
        candidates = []
        pending = [geom]
        while pending:
            candidate = pending.pop()
            if candidate.geom_type == 'Polygon':
                candidates.append(candidate)
            elif hasattr(candidate, 'geoms'):
                pending.extend(candidate.geoms)
        for polygon in candidates:
            if polygon.geom_type != 'Polygon':
                continue
            if not getattr(polygon, 'has_z', False):
                exterior = [(x, y, 0.0) for x, y, *_ in polygon.exterior.coords]
                interiors = [[(x, y, 0.0) for x, y, *_ in ring.coords]
                             for ring in polygon.interiors]
                polygon = Polygon(exterior, interiors)
            polygons.append(MultiPolygon([polygon]))
    if not polygons:
        raise ValueError('Área restrita precisa conter geometrias Polygon ou MultiPolygon.')

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'AREA_RESTRITA.shp')
    output = gpd.GeoDataFrame(
        {'id': range(1, len(polygons) + 1)}, geometry=polygons, crs=f'EPSG:{epsg}')
    output.to_file(output_path, driver='ESRI Shapefile', encoding='UTF-8', index=False)
    with open(os.path.splitext(output_path)[0] + '.cpg', 'w', encoding='ascii') as cpg:
        cpg.write('UTF-8')
    return output_path


def generate_interrows(
    lines_path, talhao_path, output_dir, min_spacing, max_spacing, base_dir=None,
    max_bridge_gap=DEFAULTS.max_bridge_gap, completion_mode=DEFAULTS.completion_mode,
    spacing_m=DEFAULTS.spacing_m, boundary_margin_m=DEFAULTS.boundary_margin_m,
    max_deviation_m=DEFAULTS.max_deviation_m, exclusion_paths=None,
    exclusion_margin_m=DEFAULTS.exclusion_margin_m, input_kind=DEFAULTS.input_kind,
    maneuver_border_buffer_m=7.0, adjust_maneuvers=True,
):
    """Generate interrows in this process; retain the existing caller interface."""
    options = replace(DEFAULTS, min_row_spacing=min_spacing, max_row_spacing=max_spacing,
        max_bridge_gap=max_bridge_gap, completion_mode=completion_mode, spacing_m=spacing_m,
        input_kind=input_kind,
        boundary_margin_m=boundary_margin_m, max_deviation_m=max_deviation_m,
        exclusion_margin_m=exclusion_margin_m)
    paths = exclusion_paths if isinstance(exclusion_paths, (list, tuple)) else [exclusion_paths]
    return run_interrows(lines_path, talhao_path, output_dir, options=options,
                         exclusion_paths=[path for path in paths if path],
                         maneuver_border_buffer_m=maneuver_border_buffer_m,
                         adjust_maneuvers=adjust_maneuvers)


def generate_configured_interrows(results, cfg, talhao_path, base_dir=None):
    """Use the same completion behavior across CLI workflows."""
    if not bool(cfg.get('calc_entrelinhas', False)):
        return results
    if not bool(cfg.get('export_as_lines', False)):
        raise ValueError('Para calcular entrelinhas, configure também export_as_lines: true.')
    detected_path = results['geojson']
    reviewed_path = normalize_path(cfg.get('interrow_reference_path'), base_dir)
    lines_path = reviewed_path or detected_path
    path, count = generate_interrows(
        lines_path, results.get('talhoes_geojson') or talhao_path,
        os.path.dirname(detected_path),
        float(cfg.get('min_row_spacing_m', DEFAULTS.min_row_spacing)), float(cfg.get('max_row_spacing_m', DEFAULTS.max_row_spacing)),
        base_dir or os.path.dirname(os.path.abspath(__file__)),
        max_bridge_gap=float(cfg.get('interrow_max_bridge_gap_m', DEFAULTS.max_bridge_gap)),
        completion_mode=cfg.get('interrow_completion_mode', DEFAULTS.completion_mode),
        spacing_m=cfg.get('interrow_spacing_m', DEFAULTS.spacing_m),
        boundary_margin_m=float(cfg.get('interrow_boundary_margin_m', DEFAULTS.boundary_margin_m)),
        max_deviation_m=float(cfg.get('interrow_max_deviation_m', DEFAULTS.max_deviation_m)),
        input_kind='interrows' if reviewed_path else DEFAULTS.input_kind,
        exclusion_paths=cfg.get('area_restrita_path'),
        exclusion_margin_m=float(cfg.get('area_restrita_margem_seguranca_m', DEFAULTS.exclusion_margin_m)),
        maneuver_border_buffer_m=float(cfg.get('bordadura_buffer_distance', 7.0)),
        adjust_maneuvers=not cfg.get('_defer_headland_adjustment', False),
    )
    results.update(entrelinhas_geojson=path, num_entrelinhas=count)
    return results


def normalize_result_shapefiles(
    search_roots,
    mdt_path,
    max_line_vertices=80,
    simplify_tolerance_m=0.1,
    route_smoothing_radius_m=0.5,
    route_smoothing_min_turn_deg=15.0,
    route_simplify_tolerance_m=0.035,
    max_boundary_vertices=100,
    boundary_simplify_tolerance_m=0.1,
    headland_report=None,
    distance_sectors=None,
    sector_alignment_max_trim_m=None,
):
    """Define geometrias 3D finais, valida Z e grava em WGS84/UTF-8."""
    z_reports = []
    headland_layers = {}
    negative_z_count = 0
    with rasterio.open(mdt_path) as mdt:
        to_mdt_cache = {}
        to_wgs84 = Transformer.from_crs(mdt.crs, 'EPSG:4326', always_xy=True)

        def elevated_wgs84(coord, source_transformer):
            nonlocal negative_z_count
            x, y = source_transformer.transform(coord[0], coord[1])
            value = float(next(mdt.sample([(x, y)]))[0])
            if not value or not (value == value) or (mdt.nodata is not None and value == mdt.nodata):
                value = 0.0
            if value < 0.0:
                negative_z_count += 1
            lon, lat = to_wgs84.transform(x, y)
            # Normalize negative terrain elevations at their source, while
            # constructing the final 3D coordinate (before any SHP is written).
            return (lon, lat, abs(value))

        def coordinate_z_values(geom):
            if geom is None or geom.is_empty:
                return
            if hasattr(geom, 'geoms'):
                for child in geom.geoms:
                    yield from coordinate_z_values(child)
            elif hasattr(geom, 'exterior'):
                for ring in [geom.exterior, *geom.interiors]:
                    for coord in ring.coords:
                        if len(coord) > 2:
                            yield float(coord[2])
            elif hasattr(geom, 'coords'):
                for coord in geom.coords:
                    if len(coord) > 2:
                        yield float(coord[2])

        def line_parts(geom):
            if geom.geom_type == 'LineString':
                return [geom]
            if geom.geom_type == 'MultiLineString':
                return list(geom.geoms)
            if geom.geom_type == 'GeometryCollection':
                return [part for child in geom.geoms for part in line_parts(child)]
            return []

        def polygon_parts(geom):
            if geom.geom_type == 'Polygon':
                return [geom]
            if geom.geom_type == 'MultiPolygon':
                return list(geom.geoms)
            return []

        for search_root in search_roots:
            if not os.path.isdir(search_root):
                continue
            for root, _, filenames in os.walk(search_root):
                for filename in filenames:
                    if not filename.lower().endswith('.shp'):
                        continue
                    upper_name = filename.upper()
                    is_boundary = upper_name.startswith('BORDADURA_')
                    is_route = upper_name.startswith('ROTA_BORDADURA_')
                    is_line = (
                        upper_name.startswith('PREDICAO_LINHAS')
                        or upper_name.startswith('PREDICAO_ENTRELINHAS')
                        or is_route
                    )
                    if not (is_boundary or is_line):
                        continue

                    path = os.path.join(root, filename)
                    gdf = gpd.read_file(path)
                    if gdf.empty or gdf.crs is None:
                        continue
                    crs_key = str(gdf.crs)
                    if crs_key not in to_mdt_cache:
                        to_mdt_cache[crs_key] = Transformer.from_crs(gdf.crs, mdt.crs, always_xy=True)
                    source_transformer = to_mdt_cache[crs_key]
                    output_geometries = []
                    anchors = []
                    negative_z_count = 0

                    for geom in gdf.geometry:
                        if geom is None or geom.is_empty:
                            output_geometries.append(None)
                            anchors.append(None)
                        elif is_boundary:
                            parts = []
                            anchor = None
                            for poly in polygon_parts(geom):
                                exterior = [elevated_wgs84(c, source_transformer) for c in poly.exterior.coords]
                                if anchor is None and exterior:
                                    anchor = exterior[0]
                                interiors = [
                                    [elevated_wgs84(c, source_transformer) for c in ring.coords]
                                    for ring in poly.interiors
                                ]
                                parts.append(Polygon(exterior, interiors))
                            output_geometries.append(MultiPolygon(parts) if parts else None)
                            anchors.append(anchor)
                        else:
                            parts = []
                            for line in line_parts(geom):
                                coords = [elevated_wgs84(c, source_transformer) for c in line.coords]
                                if len(coords) >= 2:
                                    parts.append(coords)
                            output_geometries.append(MultiLineString(parts) if parts else None)
                            anchors.append(parts[0][0] if parts else None)

                    if is_line:
                        order_source = gpd.GeoDataFrame(
                            geometry=output_geometries, crs='EPSG:4326'
                        )
                        order_crs = order_source.estimate_utm_crs()
                        order_geometries = list(order_source.to_crs(order_crs).geometry)
                        # Match jav_plan_inspector: length-weighted undirected
                        # mean of each feature's endpoint direction (doubled
                        # angles make reversed lines agree).
                        vectors, weights = [], []
                        for geom in order_geometries:
                            if geom is None or geom.is_empty:
                                continue
                            coords = [
                                coord[:2]
                                for line in line_parts(geom)
                                for coord in line.coords
                            ]
                            if len(coords) < 2:
                                continue
                            vector = np.asarray(coords[-1], dtype=float) - np.asarray(coords[0], dtype=float)
                            weight = float(np.linalg.norm(vector))
                            if weight > 1e-9:
                                vectors.append(vector)
                                weights.append(weight)
                        if vectors:
                            angles = np.arctan2(np.asarray(vectors)[:, 1], np.asarray(vectors)[:, 0])
                            axis_angle = 0.5 * np.arctan2(
                                np.sum(np.asarray(weights) * np.sin(2 * angles)),
                                np.sum(np.asarray(weights) * np.cos(2 * angles)),
                            ) % np.pi
                            direction = np.array([np.cos(axis_angle), np.sin(axis_angle)])
                        else:
                            direction = np.array([1.0, 0.0])
                        across = np.array([-direction[1], direction[0]])

                        records = []
                        for idx, (geom, order_geom) in enumerate(zip(output_geometries, order_geometries)):
                            if geom is None or order_geom is None:
                                records.append((float('inf'), idx, None, None))
                                continue
                            parts = []
                            for line, order_line in zip(line_parts(geom), line_parts(order_geom)):
                                coords = list(line.coords)
                                order_coords = list(order_line.coords)
                                start_proj = np.dot(np.asarray(order_coords[0][:2]), direction)
                                end_proj = np.dot(np.asarray(order_coords[-1][:2]), direction)
                                if end_proj < start_proj:
                                    coords.reverse()
                                    order_coords.reverse()
                                parts.append((coords, order_coords))
                            parts.sort(key=lambda part: float(np.mean([
                                np.dot(np.asarray(c[:2]), across) for c in part[1]
                            ])))
                            normalized = linemerge(MultiLineString([part[0] for part in parts]))
                            midpoint = 0.5 * (
                                np.asarray(parts[0][1][0][:2], dtype=float)
                                + np.asarray(parts[-1][1][-1][:2], dtype=float)
                            ) if parts else np.zeros(2)
                            order_key = float(np.dot(midpoint, across))
                            records.append((order_key, idx, normalized, parts[0][0][0] if parts else None))

                        records.sort(key=lambda item: item[0])
                        output_geometries = [item[2] for item in records]
                        anchors = [item[3] for item in records]
                        gdf = gdf.iloc[[item[1] for item in records]].reset_index(drop=True)

                    gdf = gdf.drop(columns=[gdf.geometry.name]).copy()
                    gdf = gpd.GeoDataFrame(gdf, geometry=output_geometries, crs='EPSG:4326')
                    # Replace old coordinate attributes, retaining field/source IDs.
                    gdf = gdf.drop(columns=[c for c in gdf.columns if c.lower() in ('x', 'y', 'z')])
                    gdf['X'] = [anchor[0] if anchor else None for anchor in anchors]
                    gdf['Y'] = [anchor[1] if anchor else None for anchor in anchors]
                    gdf['Z'] = [anchor[2] if anchor else None for anchor in anchors]
                    if is_line and not gdf.empty:
                        metric_crs = gdf.estimate_utm_crs()
                        metric_gdf = gdf.to_crs(metric_crs)

                        def vertex_count(geom):
                            if geom is None or geom.is_empty:
                                return 0
                            if geom.geom_type == 'LineString':
                                return len(geom.coords)
                            if geom.geom_type == 'MultiLineString':
                                return sum(len(part.coords) for part in geom.geoms)
                            return 0

                        tolerances = [simplify_tolerance_m * step for step in range(1, 6)]
                        simplified = []
                        for geom in metric_gdf.geometry:
                            base_geom = geom
                            if is_route:
                                # Keep the route inside the buffered field and
                                # reduce excess vertices without changing its
                                # topology. The source generator builds this as
                                # a continuous inset contour with rounded joins.
                                candidate = base_geom
                                for tolerance in (
                                    route_simplify_tolerance_m * step
                                    for step in range(1, 6)
                                ):
                                    candidate = base_geom.simplify(
                                        tolerance, preserve_topology=True
                                    )
                                    if vertex_count(candidate) <= max_line_vertices:
                                        break
                                simplified.append(candidate)
                                continue
                            if geom.geom_type == 'MultiLineString' and not is_route and 'field_id' in gdf.columns:
                                # Keep connected pieces merged. Artificially
                                # splitting a row into two parts makes the JAV
                                # inspector report ROW_SPLIT and the planner may
                                # drop multipart tasks altogether.
                                simplified.append(linemerge(base_geom))
                                continue
                            candidate = base_geom
                            for tolerance in tolerances:
                                candidate = base_geom.simplify(tolerance, preserve_topology=True)
                                if vertex_count(candidate) <= max_line_vertices:
                                    break
                            # Do not manufacture multipart rows. If distinct
                            # pieces cannot be merged, preserve that geometry so
                            # final JAV validation can report the real defect.
                            simplified.append(linemerge(candidate) if candidate.geom_type == 'MultiLineString' else candidate)
                        metric_gdf.geometry = gpd.GeoSeries(
                            simplified, index=metric_gdf.index, crs=metric_crs
                        )
                        gdf = metric_gdf.to_crs('EPSG:4326')
                    elif is_boundary and not gdf.empty and 'field_id' not in gdf.columns:
                        metric_crs = gdf.estimate_utm_crs()
                        metric_gdf = gdf.to_crs(metric_crs)

                        def polygon_vertex_count(geom):
                            if geom is None or geom.is_empty:
                                return 0
                            polygons = geom.geoms if geom.geom_type == 'MultiPolygon' else [geom]
                            return sum(
                                len(ring.coords)
                                for polygon in polygons
                                for ring in [polygon.exterior, *polygon.interiors]
                            )

                        # Keep one record per child. Never dissolve across field IDs.
                        boundaries = []
                        for geom in metric_gdf.geometry:
                            candidate = geom
                            if 'field_id' not in metric_gdf.columns:
                                for step in range(1, 6):
                                    candidate = geom.simplify(boundary_simplify_tolerance_m * step, preserve_topology=True)
                                    if polygon_vertex_count(candidate) <= max_boundary_vertices:
                                        break
                            boundaries.append(MultiPolygon([candidate]) if candidate.geom_type == 'Polygon' else candidate)
                        metric_gdf.geometry = gpd.GeoSeries(boundaries, index=metric_gdf.index, crs=metric_crs)
                        gdf = metric_gdf.to_crs('EPSG:4326')
                    if is_boundary:
                        from src.field_partition import project_polygons
                        gdf = project_polygons(gdf, 'EPSG:4326')
                    delivery_columns = ['X', 'Y', 'Z']
                    if upper_name.startswith(('PREDICAO_LINHAS', 'PREDICAO_ENTRELINHAS')):
                        gdf['line_order'] = range(1, len(gdf) + 1)
                        delivery_columns.append('line_order')
                    gdf = gdf[delivery_columns + [gdf.geometry.name]]
                    z_values = [z for geom in gdf.geometry for z in coordinate_z_values(geom)]
                    z_range = (min(z_values), max(z_values)) if z_values else None
                    z_reports.append({
                        'name': filename,
                        'role': 'border' if is_boundary else ('rows' if is_line and not is_route else None),
                        'range': z_range,
                        'zero_count': sum(z == 0.0 for z in z_values),
                        'vertex_count': len(z_values),
                        'negative_corrected': negative_z_count,
                    })
                    role = ('border' if is_boundary else 'route' if is_route else
                            'rows' if upper_name.startswith('PREDICAO_ENTRELINHAS') else None)
                    if headland_report is not None and role is not None:
                        headland_layers.setdefault(role, []).append((path, gdf))
                    else:
                        gdf.to_file(path, driver='ESRI Shapefile', encoding='UTF-8')

    if headland_report is not None:
        layers = {role: entries[0][1] for role, entries in headland_layers.items()
                  if len(entries) == 1}
        if layers.keys() == {'rows', 'border', 'route'}:
            from src.border_route import smooth_border_route

            layers['route'], route_message = smooth_border_route(
                layers['border'], layers['route'], max_vertices=min(80, max_line_vertices),
            )
            route_path, _ = headland_layers['route'][0]
            headland_layers['route'][0] = (route_path, layers['route'])
            headland_report.append(route_message)

            if distance_sectors is not None:
                from src.distance_sectors import plan_distance_sectors

                plan, messages = plan_distance_sectors(
                    **layers, max_route_vertices=max_line_vertices,
                    alignment_max_trim_m=sector_alignment_max_trim_m,
                )
                headland_report.extend(messages)
                if plan is not None:
                    sector_rows, sector_route = plan
                    distance_sectors.update(rows=sector_rows, border=layers['border'],
                                            route=sector_route)

            from src.headland_adjustment import adjust_headlands

            if not distance_sectors:
                adjusted, messages = adjust_headlands(**layers)
                headland_report.extend(messages)
                rows_path, _ = headland_layers['rows'][0]
                headland_layers['rows'][0] = (rows_path, adjusted)
        else:
            headland_report.append('Ajuste indisponível: exige uma camada de linhas, bordadura e rota.')
        if not distance_sectors:
            for entries in headland_layers.values():
                for path, frame in entries:
                    frame.to_file(path, driver='ESRI Shapefile', encoding='UTF-8')

    # Match jav_plan_inspector's Z_SUSPECT thresholds on the in-memory
    # geometries used for export. Negative values were normalized above.
    suspect = any(
        item['range'] and (
            item['range'] == (0.0, 0.0)
            or (item['range'][0] == 0.0 and item['range'][1] > 10.0)
        )
        for item in z_reports
    )
    messages = []
    for item in z_reports:
        z_range = item['range']
        if item['negative_corrected']:
            messages.append(
                f'{item["name"]}: {item["negative_corrected"]} vértice(s) com altitude negativa '
                'corrigidos com abs(z) durante a geração das geometrias.'
            )
        if not z_range:
            continue
        label = 'bordadura' if item['role'] == 'border' else 'linhas'
        name = item['name']
        if z_range == (0.0, 0.0):
            messages.append(f'{name}: Z zerado em todos os {item["vertex_count"]} vértices; análise manual necessária.')
        elif z_range[0] == 0.0 and z_range[1] > 10.0:
            messages.append(f'{name}: Z parcialmente zerado em {item["zero_count"]} vértice(s), intervalo de 0 a {z_range[1]:.0f} m; análise manual necessária.')
        if item['role'] in ('border', 'rows') and z_range[0] < 0.0:
            # Defensive: all Z values sourced from the MDT have abs applied.
            messages.append(f'{name}: altitude negativa persistente na camada de {label}; análise manual necessária.')
    border_ranges = [i['range'] for i in z_reports if i['role'] == 'border' and i['range']]
    row_ranges = [i['range'] for i in z_reports if i['role'] == 'rows' and i['range']]
    if border_ranges and row_ranges and not suspect:
        b_low = min(r[0] for r in border_ranges)
        b_high = max(r[1] for r in border_ranges)
        r_low = min(r[0] for r in row_ranges)
        r_high = max(r[1] for r in row_ranges)
        apart = max(b_low - r_high, r_low - b_high)
        if apart > 100.0:
            messages.append(
                f'{", ".join(i["name"] for i in z_reports if i["role"] == "border")} / '
                f'{", ".join(i["name"] for i in z_reports if i["role"] == "rows")}: '
                f'Divergência entre bordadura ({b_low:.0f}–{b_high:.0f} m) e linhas '
                f'({r_low:.0f}–{r_high:.0f} m), diferença de {apart:.0f} m; análise manual necessária.'
            )
    return messages


def train_multi_command(cfg, base_dir=None):
    """
    Faz pré-processamento de MÚLTIPLOS datasets e treina um ÚNICO modelo com todos os dados.
    """
    from src.preprocess import run_preprocessing
    from src.train import train_model

    cfg = wrap_with_defaults(cfg)
    cfg = normalize_config_paths(cfg, base_dir)
    ensure_dir(cfg['models_dir'])
    ensure_dir(cfg['data_dir'])

    datasets = cfg.get('datasets', [])
    if not datasets:
        raise ValueError('Config deve conter "datasets" com lista de datasets')

    skip_prep = cfg.get('skip_preprocess', False)
    train_images_dir = os.path.join(cfg['data_dir'], 'train', 'images')
    if skip_prep and (not os.path.exists(train_images_dir) or len(os.listdir(train_images_dir)) == 0):
        print(f'=== [AVISO] skip_preprocess=True mas pasta {train_images_dir} nao existe ou esta vazia. Executando pre-processamento...')
        skip_prep = False

    if not skip_prep:
        print(f'=== Processando {len(datasets)} dataset(s) para treinamento único...\n')
        for idx, dataset in enumerate(datasets, 1):
            dataset = normalize_dataset_entry(dataset, base_dir)
            print(f'- Dataset {idx}/{len(datasets)}: {dataset.get("gpkg_path", "?")}')
            
            should_append = (idx > 1)
            
            dataset_buffer = float(dataset.get('buffer_size', cfg['buffer_size']))
            print(f'  Buffer aplicado: {dataset_buffer}m')
            run_preprocessing(
                raster_path=dataset['gpkg_path'],
                lines_path=dataset['lines_path'],
                talhao_path=dataset['talhao_path'],
                output_dir=cfg['data_dir'],
                buffer_size=dataset_buffer,
                tile_size=int(cfg['tile_size']),
                stride=int(cfg['stride']),
                val_size=float(cfg['val_size']),
                test_size=float(cfg['test_size']),
                append=should_append,
                logger=print
            )
            print()
    else:
        print('=== Pulando pré-processamento (utilizando tiles já gerados em data/)...\n')

    print('=== Iniciando treinamento do modelo (com todos os datasets)...\n')
    saved_model = train_model(
        data_dir=cfg['data_dir'],
        models_dir=cfg['models_dir'],
        encoder_name=cfg['encoder_name'],
        epochs=int(cfg['epochs']),
        batch_size=int(cfg['batch_size']),
        lr=float(cfg['lr']),
        patience=int(cfg.get('early_stopping_patience', cfg.get('patience', 20))),
        min_delta=float(cfg.get('min_delta', 0.001)),
        num_orthos=len(datasets)
    )
    print('\n[OK] Treinamento concluído com sucesso!')
    print(f'[OK] Checkpoint salvo em: {saved_model}')


def train_command(cfg, base_dir=None):
    from src.preprocess import run_preprocessing
    from src.train import train_model

    cfg = wrap_with_defaults(cfg)
    cfg = normalize_config_paths(cfg, base_dir)
    ensure_dir(cfg['models_dir'])
    ensure_dir(cfg['data_dir'])

    raster_path = normalize_path(cfg.get('gpkg_path'), base_dir) if cfg.get('gpkg_path') else None
    lines_path = normalize_path(cfg.get('lines_path') or cfg.get('linhas_path'), base_dir) if (cfg.get('lines_path') or cfg.get('linhas_path')) else None
    talhao_path = normalize_path(cfg.get('talhao_path'), base_dir) if cfg.get('talhao_path') else None

    if raster_path and lines_path and talhao_path:
        print('Executando pré-processamento para o dataset único...')
        run_preprocessing(
            raster_path=raster_path,
            lines_path=lines_path,
            talhao_path=talhao_path,
            output_dir=cfg['data_dir'],
            buffer_size=float(cfg['buffer_size']),
            tile_size=int(cfg['tile_size']),
            stride=int(cfg['stride']),
            val_size=float(cfg['val_size']),
            test_size=float(cfg['test_size']),
            append=bool(cfg.get('append', False)),
            logger=print
        )
        print()

    print('Iniciando treinamento do modelo (1 ortomosaico)...')
    saved_model = train_model(
        data_dir=cfg['data_dir'],
        models_dir=cfg['models_dir'],
        encoder_name=cfg['encoder_name'],
        epochs=int(cfg['epochs']),
        batch_size=int(cfg['batch_size']),
        lr=float(cfg['lr']),
        patience=int(cfg.get('early_stopping_patience', cfg.get('patience', 20))),
        min_delta=float(cfg.get('min_delta', 0.001)),
        num_orthos=1
    )
    print(f'Treinamento concluído com sucesso! Modelo salvo em: {saved_model}')


def train_infer_command(cfg, base_dir=None):
    from src.preprocess import run_preprocessing
    from src.train import train_model

    cfg = wrap_with_defaults(cfg)
    cfg = normalize_config_paths(cfg, base_dir)
    ensure_dir(cfg['models_dir'])
    ensure_dir(cfg['output_dir'])

    raster_path = normalize_path(cfg.get('gpkg_path'), base_dir)
    lines_path = normalize_path(cfg.get('linhas_path') or cfg.get('lines_path'), base_dir)
    talhao_path = normalize_path(cfg.get('talhao_path'), base_dir)

    print('Executando pré-processamento...')
    run_preprocessing(
        raster_path=raster_path,
        lines_path=lines_path,
        talhao_path=talhao_path,
        output_dir=cfg['data_dir'],
        buffer_size=float(cfg['buffer_size']),
        tile_size=int(cfg['tile_size']),
        stride=int(cfg['stride']),
        val_size=float(cfg['val_size']),
        test_size=float(cfg['test_size']),
        append=bool(cfg['append']),
        logger=print
    )

    print('Executando treinamento...')
    saved_model = train_model(
        data_dir=cfg['data_dir'],
        models_dir=cfg['models_dir'],
        encoder_name=cfg['encoder_name'],
        epochs=int(cfg['epochs']),
        batch_size=int(cfg['batch_size']),
        lr=float(cfg['lr']),
        num_orthos=1
    )

    checkpoint_path = cfg.get('checkpoint_path') or saved_model or os.path.join(cfg['models_dir'], 'best_model.pth')
    path_linhas = normalize_path(cfg.get('path_linhas'), base_dir)
    print(f'Executando inferência e pós-processamento com checkpoint: {checkpoint_path}')
    results = run_segmented_inference_pipeline(
        raster_path=raster_path,
        talhao_path=talhao_path,
        checkpoint_path=checkpoint_path,
        output_dir=cfg['output_dir'],
        tile_size=int(cfg['tile_size']),
        stride=int(cfg['stride']),
        threshold=float(cfg['threshold']),
        min_area_m2=float(cfg['min_area_m2']),
        close_size=int(cfg['close_size']),
        open_size=int(cfg['open_size']),
        skip_postprocess=bool(cfg['skip_postprocess']),
        export_as_lines=bool(cfg.get('export_as_lines', False)),
        path_linhas=path_linhas,
        profile=cfg.get('profile', 'tiro_reto'),
        calc_entrelinhas=bool(cfg.get('calc_entrelinhas', False)),
        extend_to_boundary=cfg.get('extend_to_boundary'),
        min_row_spacing_m=float(cfg.get('min_row_spacing_m', DEFAULTS.min_row_spacing)),
        max_row_spacing_m=float(cfg.get('max_row_spacing_m', DEFAULTS.max_row_spacing)),
        logger=print,
        centerline_method=cfg.get('centerline_method', 'skeleton_v2'),
        merge_method=cfg.get('merge_method', 'spatial_cost'),
        dedup_method=cfg.get('dedup_method', 'overlap_parallelism'),
        min_tile_coverage=float(cfg.get('min_tile_coverage', 0.0)),
        batch_size=int(cfg.get('batch_size', 4)),
        resample_step_m=float(cfg.get('resample_step_m', 1.0)),
        gsd_m=cfg.get('gsd_m'),
        prob_refinement_enabled=bool(cfg.get('prob_refinement_enabled', False)),
        prob_refinement_weight=float(cfg.get('prob_refinement_weight', 0.5)),
        prob_search_radius_m=float(cfg.get('prob_search_radius_m', 1.5)),
        prob_max_shift_m=float(cfg.get('prob_max_shift_m', 0.75)),
        curvature_control_enabled=bool(cfg.get('curvature_control_enabled', False)),
        max_curvature=float(cfg['max_curvature']) if cfg.get('max_curvature') is not None else None,
        corridor_validation_enabled=bool(cfg.get('corridor_validation_enabled', False)),
        topology_validation_enabled=bool(cfg.get('topology_validation_enabled', True)),
        write_run_metadata_file=bool(cfg.get('write_run_metadata_file', True)),
        field_partition_options=cfg.get('field_partition'),
    )
    generate_configured_interrows(results, cfg, talhao_path, base_dir)
    print('Fluxo train_infer concluído.')
    return results


def infer_post_command(cfg, base_dir=None):
    cfg = wrap_with_defaults(cfg)
    cfg = normalize_config_paths(cfg, base_dir)
    ensure_dir(cfg['output_dir'])

    raster_path = normalize_path(cfg.get('gpkg_path'), base_dir)
    talhao_path = normalize_path(cfg.get('talhao_path'), base_dir)
    checkpoint_path = cfg.get('checkpoint_path') or os.path.join(cfg['models_dir'], 'best_model.pth')
    path_linhas = normalize_path(cfg.get('path_linhas'), base_dir)
    print(f'Executando inferência e pós-processamento [Perfil: {cfg.get("profile", "tiro_reto")}] com checkpoint: {checkpoint_path}')
    results = run_segmented_inference_pipeline(
        raster_path=raster_path,
        talhao_path=talhao_path,
        checkpoint_path=checkpoint_path,
        output_dir=cfg['output_dir'],
        tile_size=int(cfg['tile_size']),
        stride=int(cfg['stride']),
        threshold=float(cfg['threshold']),
        min_area_m2=float(cfg['min_area_m2']),
        close_size=int(cfg['close_size']),
        open_size=int(cfg['open_size']),
        skip_postprocess=bool(cfg['skip_postprocess']),
        export_as_lines=bool(cfg.get('export_as_lines', False)),
        path_linhas=path_linhas,
        profile=cfg.get('profile', 'tiro_reto'),
        calc_entrelinhas=bool(cfg.get('calc_entrelinhas', False)),
        extend_to_boundary=cfg.get('extend_to_boundary'),
        min_row_spacing_m=float(cfg.get('min_row_spacing_m', DEFAULTS.min_row_spacing)),
        max_row_spacing_m=float(cfg.get('max_row_spacing_m', DEFAULTS.max_row_spacing)),
        logger=print,
        centerline_method=cfg.get('centerline_method', 'skeleton_v2'),
        merge_method=cfg.get('merge_method', 'spatial_cost'),
        dedup_method=cfg.get('dedup_method', 'overlap_parallelism'),
        min_tile_coverage=float(cfg.get('min_tile_coverage', 0.0)),
        batch_size=int(cfg.get('batch_size', 4)),
        resample_step_m=float(cfg.get('resample_step_m', 1.0)),
        gsd_m=cfg.get('gsd_m'),
        prob_refinement_enabled=bool(cfg.get('prob_refinement_enabled', False)),
        prob_refinement_weight=float(cfg.get('prob_refinement_weight', 0.5)),
        prob_search_radius_m=float(cfg.get('prob_search_radius_m', 1.5)),
        prob_max_shift_m=float(cfg.get('prob_max_shift_m', 0.75)),
        curvature_control_enabled=bool(cfg.get('curvature_control_enabled', False)),
        max_curvature=float(cfg['max_curvature']) if cfg.get('max_curvature') is not None else None,
        corridor_validation_enabled=bool(cfg.get('corridor_validation_enabled', False)),
        topology_validation_enabled=bool(cfg.get('topology_validation_enabled', True)),
        write_run_metadata_file=bool(cfg.get('write_run_metadata_file', True)),
        field_partition_options=cfg.get('field_partition'),
    )

    generate_configured_interrows(results, cfg, talhao_path, base_dir)
    print('Fluxo infer_post concluído.')
    return results


def export_distance_sectors(sectors, cfg, output_dir, headland_report, z_report):
    from uuid import uuid4

    ensure_dir(output_dir)
    target = os.path.join(output_dir, f'Setores_validados_{uuid4().hex[:12]}')
    relative_paths = []
    with tempfile.TemporaryDirectory(prefix='.setores_', dir=output_dir) as workspace:
        staged = ensure_dir(os.path.join(workspace, 'entrega'))
        for number, rows in enumerate(sectors['rows'], 1):
            folder = f'SETOR_{number:02d}'
            ensure_dir(os.path.join(staged, folder))
            for name, frame in (
                (cfg.get('lines_output_name', 'Linhas'), rows),
                ('BORDADURA_talhao', sectors['border']),
                (cfg.get('route_output_name', 'ROTA_BORDADURA'), sectors['route']),
            ):
                relative = os.path.join(folder, name + '.shp')
                frame.to_file(os.path.join(staged, relative), driver='ESRI Shapefile',
                              encoding='UTF-8', index=False)
                relative_paths.append(relative)
        for name, title, lines in (
            ('relatorio_turn_unsure.txt', 'Revalidação final da setorização por transições', headland_report),
            ('relatorio_z_suspect.txt', 'Relatório de validação Z_SUSPECT', z_report),
        ):
            with open(os.path.join(staged, name), 'w', encoding='utf-8') as report:
                report.write('\n'.join([title, *lines]) + '\n')
        os.rename(staged, target)
    print(f'Entrega validada em {len(sectors["rows"])} setores: {target}')
    return [os.path.join(target, path) for path in relative_paths]


def resultado_command(cfg, base_dir=None):
    """Gera os shapefiles finais juntos em uma única pasta de saída."""
    cfg = wrap_with_defaults(cfg)
    cfg = normalize_config_paths(cfg, base_dir)
    distance_sectors = {} if cfg.get('setorizar_transicoes_inviaveis', False) else None
    validate_headlands = cfg.get('ajuste_pontas_inspector', False) or distance_sectors is not None
    final_headland_report = [] if validate_headlands else None
    if final_headland_report is not None and (cfg.get('area_restrita_path') or not cfg.get('calc_entrelinhas')):
        raise ValueError('A validação final de manobras exige entrelinhas e um projeto sem área restrita.')

    talhao_path = normalize_path(cfg.get('talhao_path'), base_dir)
    mdt_path = normalize_path(cfg.get('mdt_path'), base_dir)
    if not talhao_path or not os.path.isfile(talhao_path):
        raise FileNotFoundError(f'Talhão não encontrado: {talhao_path}')
    if not mdt_path or not os.path.isfile(mdt_path):
        raise FileNotFoundError(f'MDT não encontrado: {mdt_path}')

    # O gerador existente recebe uma pasta mãe com subpastas por talhão.
    script_path = os.path.join(base_dir, 'scripts', 'gerar_bordaduras_lote', 'gerar_bordaduras_lote.py')
    if not os.path.isfile(script_path):
        raise FileNotFoundError(f'Script de bordadura não encontrado: {script_path}')

    final_output_dir = ensure_dir(cfg['output_dir'])
    # Todo o processamento intermediário fica temporário; só os shapefiles
    # finais e seus arquivos auxiliares são copiados para a pasta de entrega.
    with tempfile.TemporaryDirectory(prefix='citros_resultado_') as staging_dir:
        inference_dir = os.path.join(staging_dir, 'inferencia')
        bordadura_dir = os.path.join(staging_dir, 'bordaduras')
        staged_cfg = dict(cfg)
        staged_cfg['output_dir'] = inference_dir
        staged_cfg['_defer_headland_adjustment'] = final_headland_report is not None

        results = infer_post_command(staged_cfg, base_dir=base_dir)

        talhao_dir = os.path.join(staging_dir, 'entrada', 'talhao')
        os.makedirs(talhao_dir)
        # Use child polygons, with stable IDs, for both borders and routes.
        border_input = results.get('talhoes_geojson') or talhao_path
        staged_talhao = os.path.join(talhao_dir, 'talhoes.geojson')
        shutil.copy2(border_input, staged_talhao)
        command = [
            sys.executable, script_path,
            '--input_dir', os.path.dirname(talhao_dir),
            '--mdt_path', mdt_path,
            '--output_dir', bordadura_dir,
            '--buffer_distance', str(float(cfg.get('bordadura_buffer_distance', 7.0))),
            '--partition_resolution', str(float((cfg.get('field_partition') or {}).get('grid_resolution_m') or 1.0)),
            '--partition_max_cells', str(int((cfg.get('field_partition') or {}).get('max_grid_cells', 4_000_000))),
        ]
        print('=== Gerando bordadura do talhão com altitude do MDT ===')
        subprocess.run(command, check=True)

        z_report_messages = normalize_result_shapefiles(
            (inference_dir, bordadura_dir),
            mdt_path,
            max_line_vertices=int(cfg.get('max_line_vertices', 80)),
            simplify_tolerance_m=float(cfg.get('line_simplify_tolerance_m', 0.1)),
            route_smoothing_radius_m=float(cfg.get('route_smoothing_radius_m', 0.5)),
            route_smoothing_min_turn_deg=float(cfg.get('route_smoothing_min_turn_deg', 15.0)),
            route_simplify_tolerance_m=float(cfg.get('route_simplify_tolerance_m', 0.035)),
            max_boundary_vertices=int(cfg.get('max_boundary_vertices', 100)),
            boundary_simplify_tolerance_m=float(cfg.get('boundary_simplify_tolerance_m', 0.1)),
            headland_report=final_headland_report,
            distance_sectors=distance_sectors,
            sector_alignment_max_trim_m=cfg.get('setores_recuo_maximo_m'),
        )
        if distance_sectors:
            return export_distance_sectors(distance_sectors, cfg, final_output_dir,
                                           final_headland_report, z_report_messages)

        shp_paths = []
        for search_root in (inference_dir, bordadura_dir):
            for root, _, filenames in os.walk(search_root):
                shp_paths.extend(
                    os.path.join(root, name)
                    for name in filenames
                    if name.lower().endswith('.shp')
                    and os.path.splitext(name)[0].lower() not in ('predicao_linhas', 'talhoes_separados')
                )
        if not shp_paths:
            raise FileNotFoundError('O fluxo terminou sem gerar arquivos Shapefile.')

        # A pasta de entrega pode ter sido removida durante a inferência.
        ensure_dir(final_output_dir)
        copied = set()
        report_name_map = {}
        for shp_path in shp_paths:
            stem = os.path.splitext(shp_path)[0]
            output_stem = os.path.basename(stem)
            if output_stem.lower() == 'predicao_entrelinhas':
                output_stem = cfg.get('lines_output_name', 'Linhas')
            elif output_stem.lower().startswith('rota_bordadura_'):
                output_stem = cfg.get('route_output_name', output_stem)
            report_name_map[os.path.basename(shp_path)] = output_stem + '.shp'
            for companion in os.listdir(os.path.dirname(shp_path)):
                companion_stem, extension = os.path.splitext(companion)
                if (companion_stem != os.path.basename(stem)
                        or extension.lower() not in SHAPEFILE_EXTENSIONS):
                    continue
                source = os.path.join(os.path.dirname(shp_path), companion)
                target_name = output_stem + os.path.splitext(companion)[1]
                target = os.path.join(final_output_dir, target_name)
                shutil.copy2(source, target)
                copied.add(target)

        interrows_dir = os.path.dirname(
            results.get('entrelinhas_geojson') or results['geojson']
        )
        misalignment_report = os.path.join(interrows_dir, 'relatorio_row_misaligned.txt')
        if os.path.isfile(misalignment_report):
            shutil.copy2(
                misalignment_report,
                os.path.join(final_output_dir, 'relatorio_row_misaligned.txt'),
            )
        spacing_report = os.path.join(interrows_dir, 'relatorio_spacing_gap.txt')
        if os.path.isfile(spacing_report):
            shutil.copy2(
                spacing_report,
                os.path.join(final_output_dir, 'relatorio_spacing_gap.txt'),
            )
        tight_report = os.path.join(interrows_dir, 'relatorio_spacing_tight.txt')
        if os.path.isfile(tight_report):
            shutil.copy2(
                tight_report,
                os.path.join(final_output_dir, 'relatorio_spacing_tight.txt'),
            )
        maneuver_report = os.path.join(interrows_dir, 'relatorio_turn_unsure.txt')
        if final_headland_report is not None:
            with open(os.path.join(final_output_dir, 'relatorio_turn_unsure.txt'),
                      'w', encoding='utf-8') as destination:
                destination.write('Relatório da revalidação final das cabeceiras\n')
                destination.write('\n'.join(final_headland_report) + '\n')
        elif os.path.isfile(maneuver_report):
            with open(maneuver_report, 'r', encoding='utf-8') as source:
                report_text = source.read()
            report_text = report_text.replace(
                'predicao_entrelinhas.shp',
                f'{cfg.get("lines_output_name", "Linhas")}.shp',
            )
            with open(os.path.join(final_output_dir, 'relatorio_turn_unsure.txt'),
                      'w', encoding='utf-8') as destination:
                destination.write(report_text)

        report_lines = []
        for message in z_report_messages:
            for source_name, output_name in report_name_map.items():
                message = message.replace(source_name, output_name)
            report_lines.append(message)
        report_path = os.path.join(final_output_dir, 'relatorio_z_suspect.txt')
        with open(report_path, 'w', encoding='utf-8') as report:
            report.write('Relatório de validação Z_SUSPECT\n')
            if report_lines:
                report.write('\n'.join(report_lines) + '\n')
            else:
                report.write('Nenhuma inconsistência Z_SUSPECT identificada.\n')

        # Remove this retired product from earlier runs of the same delivery.
        for filename in os.listdir(final_output_dir):
            stem, extension = os.path.splitext(filename.lower())
            if ((stem == 'talhoes_separados' and extension in
                 ('.shp', '.shx', '.dbf', '.prj', '.cpg', '.qix', '.sbn', '.sbx'))
                    or filename.lower() == 'talhoes_separados.shp.xml'):
                os.remove(os.path.join(final_output_dir, filename))

        # Retire metadata exported by earlier versions; diagnostics remain in
        # temporary processing directories, outside the Shapefile delivery.
        for name in ('separacao_metadata.json', 'entrelinhas_diagnostico.json'):
            path = os.path.join(final_output_dir, name)
            if os.path.isfile(path):
                os.remove(path)

        restricted_path = cfg.get('area_restrita_path')
        if restricted_path:
            restricted_paths = restricted_path if isinstance(restricted_path, (list, tuple)) else [restricted_path]
            for path in restricted_paths:
                if not os.path.isfile(path):
                    raise FileNotFoundError(f'Área restrita não encontrada: {path}')
            restricted_shp = export_restricted_area_shapefile(restricted_path, final_output_dir)
            restricted_stem = os.path.splitext(os.path.basename(restricted_shp))[0]
            copied.update(os.path.join(final_output_dir, name)
                          for name in os.listdir(final_output_dir)
                          if os.path.splitext(name)[0] == restricted_stem)

    print(f'Fluxo resultado concluído. {len(copied)} arquivo(s) Shapefile e auxiliares em: {final_output_dir}')
    return sorted(path for path in copied if os.path.splitext(path)[1].lower() == '.shp')

def post_only_command(cfg, base_dir=None):
    cfg = wrap_with_defaults(cfg)
    cfg = normalize_config_paths(cfg, base_dir)
    ensure_dir(cfg['output_dir'])

    input_raster = cfg.get('input_raster') or os.path.join(cfg['data_dir'], 'outputs', 'predicao_linhas.tif')
    input_raster = normalize_path(input_raster, base_dir)
    if not os.path.exists(input_raster):
        raise FileNotFoundError(f'Arquivo de entrada não encontrado: {input_raster}')

    talhao_path = cfg.get('talhao_path')
    talhao_path = normalize_path(talhao_path, base_dir)
    if not talhao_path or not os.path.exists(talhao_path):
        print('[WARN] Talhão não encontrado. Usando talhão sintético.')
        talhao_path = normalize_path('data/synthetic/talhao.geojson', base_dir)

    prob_map, transform, crs = read_prob_map_from_raster(input_raster)
    talhao_gdf = gpd.read_file(talhao_path).to_crs(crs)
    talhao_geom = talhao_gdf.unary_union

    path_linhas = normalize_path(cfg.get('path_linhas'), base_dir)

    print(f'Executando pós-processamento sobre máscara existente [Perfil: {cfg.get("profile", "tiro_reto")}]...')
    results = run_postprocessing(
        prob_map=prob_map,
        transform=transform,
        crs=crs,
        talhao_geom=talhao_geom,
        output_dir=cfg['output_dir'],
        threshold=float(cfg['threshold']),
        min_area_m2=float(cfg['min_area_m2']),
        close_size=int(cfg['close_size']),
        open_size=int(cfg['open_size']),
        skip_postprocess=bool(cfg['skip_postprocess']),
        export_as_lines=bool(cfg.get('export_as_lines', False)),
        path_linhas=path_linhas,
        profile=cfg.get('profile', 'tiro_reto'),
        calc_entrelinhas=bool(cfg.get('calc_entrelinhas', False)),
        extend_to_boundary=cfg.get('extend_to_boundary'),
        min_row_spacing_m=float(cfg.get('min_row_spacing_m', DEFAULTS.min_row_spacing)),
        max_row_spacing_m=float(cfg.get('max_row_spacing_m', DEFAULTS.max_row_spacing)),
        logger=print,
        centerline_method=cfg.get('centerline_method', 'skeleton_v2'),
        merge_method=cfg.get('merge_method', 'spatial_cost'),
        dedup_method=cfg.get('dedup_method', 'overlap_parallelism'),
        resample_step_m=float(cfg.get('resample_step_m', 1.0)),
        gsd_m=cfg.get('gsd_m'),
        prob_refinement_enabled=bool(cfg.get('prob_refinement_enabled', False)),
        prob_refinement_weight=float(cfg.get('prob_refinement_weight', 0.5)),
        prob_search_radius_m=float(cfg.get('prob_search_radius_m', 1.5)),
        prob_max_shift_m=float(cfg.get('prob_max_shift_m', 0.75)),
        curvature_control_enabled=bool(cfg.get('curvature_control_enabled', False)),
        max_curvature=float(cfg['max_curvature']) if cfg.get('max_curvature') is not None else None,
        corridor_validation_enabled=bool(cfg.get('corridor_validation_enabled', False)),
        topology_validation_enabled=bool(cfg.get('topology_validation_enabled', True)),
        write_run_metadata_file=bool(cfg.get('write_run_metadata_file', True)),
        parent_fields=talhao_gdf,
        field_partition_options=cfg.get('field_partition'),
    )
    generate_configured_interrows(results, cfg, talhao_path, base_dir)
    print('Fluxo post_only concluído.')
    return results


def main():
    parser = argparse.ArgumentParser(description='CLI para executar o fluxo de treinamento e inferência local')
    subparsers = parser.add_subparsers(dest='command', required=True)

    parser_train = subparsers.add_parser('train', help='Executa apenas o treinamento do modelo')
    parser_train.add_argument('--config', '-c', required=True, help='Arquivo de configuração YAML')

    parser_train_multi = subparsers.add_parser('train_multi', help='Treina 1 modelo com MÚLTIPLOS datasets de uma vez')
    parser_train_multi.add_argument('--config', '-c', required=True, help='Arquivo de configuração YAML com lista de datasets')

    parser_train_infer = subparsers.add_parser('train_infer', help='Executa treinamento e inferência em sequência')
    parser_train_infer.add_argument('--config', '-c', required=True, help='Arquivo de configuração YAML')

    parser_infer_post = subparsers.add_parser('infer_post', help='Executa inferência e pós-processamento a partir de checkpoint')
    parser_infer_post.add_argument('--config', '-c', required=True, help='Arquivo de configuração YAML')

    parser_resultado = subparsers.add_parser('resultado', help='Executa inferência e gera a bordadura do talhão')
    parser_resultado.add_argument('--config', '-c', required=True, help='Arquivo de configuração YAML do fluxo completo')

    parser_post_only = subparsers.add_parser('post_only', help='Executa apenas pós-processamento sobre máscara existente')
    parser_post_only.add_argument('--config', '-c', required=True, help='Arquivo de configuração YAML')

    args = parser.parse_args()
    cfg = load_config(args.config)
    base_dir = os.path.dirname(os.path.abspath(__file__))

    if args.command == 'train':
        train_command(cfg, base_dir=base_dir)
    elif args.command == 'train_multi':
        train_multi_command(cfg, base_dir=base_dir)
    elif args.command == 'train_infer':
        train_infer_command(cfg, base_dir=base_dir)
    elif args.command == 'infer_post':
        infer_post_command(cfg, base_dir=base_dir)
    elif args.command == 'resultado':
        resultado_command(cfg, base_dir=base_dir)
    elif args.command == 'post_only':
        post_only_command(cfg, base_dir=base_dir)
    else:
        parser.print_help()
        sys.exit(1)

if __name__ == '__main__':
    try:
        main()
    except NoDetectedLinesError as exc:
        print(f'[ERRO] {exc}', file=sys.stderr)
        sys.exit(1)
