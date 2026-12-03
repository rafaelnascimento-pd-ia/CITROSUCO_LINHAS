"""Smooth border routes until they satisfy the Inspector's turning radius."""

from dataclasses import replace
import importlib

import geopandas as gpd
import numpy as np
from scipy.ndimage import gaussian_filter1d
from shapely import get_coordinates
from shapely.geometry import LineString

from src.interrows import _load_turn_inspector


def smooth_border_route(border, route, profile=None, max_vertices=80):
    """Return the existing route or a candidate that passes the route checks."""
    api, error = _load_turn_inspector()
    if api is None:
        return route, f'Validação da rota indisponível: {error}.'
    extras = importlib.import_module('plan_inspector.extras')
    projection = importlib.import_module('plan_inspector.projection')
    profile = profile or api['load_profile']('arbus_4000')
    polygon = border.to_crs(4326).geometry.iloc[0] if len(border) == 1 else None
    if polygon is not None and polygon.geom_type == 'MultiPolygon' and len(polygon.geoms) == 1:
        polygon = polygon.geoms[0]
    if (polygon is None or polygon.geom_type != 'Polygon' or not polygon.is_valid
            or route.empty or not route.geom_type.eq('LineString').all()):
        return route, 'Validação da rota indisponível: requer uma bordadura válida e rota contínua.'

    rings = [np.asarray(ring.coords)[:, :2] for ring in (polygon.exterior, *polygon.interiors)]
    plot = api['Plot'].from_lonlat(rings, [])
    epsg = (32700 if plot.is_south else 32600) + plot.utm_zone

    def layer_for(frame):
        coordinates = [np.asarray(line.coords) for line in frame.to_crs(4326).geometry]
        parts = []
        for coords in coordinates:
            east, north = projection.lonlat_to_utm(coords[:, 0], coords[:, 1], plot.utm_zone, plot.is_south)
            parts.append(np.column_stack((east, north)))
        z = get_coordinates(frame.geometry.array, include_z=True)[:, 2]
        has_z = bool(len(z) and np.isfinite(z).all())
        span = (float(z.min()), float(z.max())) if has_z else None
        return extras.ExtraLayer(tuple(parts), 4326, 'WGS 84', False, has_z, span, encoding='utf-8')

    baseline = extras.check_route(plot, profile, layer_for(route))
    sharp = sum(f.code == 'ROUTE_SHARP_TURN' for f in baseline)
    if not sharp:
        return route, f'Rota sem curvas abaixo do raio mínimo de {profile.min_turning_radius_m:.2f} m.'
    if any(f.code != 'ROUTE_SHARP_TURN' for f in baseline):
        return route, f'Persistem {sharp} aviso(s) de raio. A rota possui outros achados para revisão.'

    metric = route.to_crs(epsg)
    margin = profile.width_m / 2 + profile.footprint_margin_m
    permitted = gpd.GeoSeries([polygon], crs=4326).to_crs(epsg).iloc[0].buffer(-margin)
    # Keep a small margin so numerical differences on export do not put the
    # candidate back below the original Inspector's threshold.
    validation_profile = replace(profile, min_turning_radius_m=profile.min_turning_radius_m + .02)
    for sigma in (.75, 1., 1.25, 1.5, 2., 2.5, 3., 4., 5., 6., 8.):
        dense = []
        for line in metric.geometry:
            count = max(4, int(np.ceil(line.length / .5)))
            distances = np.linspace(0, line.length, count, endpoint=not line.is_closed)
            samples = np.array([line.interpolate(d).coords[0] for d in distances])
            samples[:, :2] = gaussian_filter1d(
                samples[:, :2], sigma / .5, axis=0, mode='wrap' if line.is_closed else 'nearest',
            )
            if line.is_closed:
                samples = np.vstack((samples, samples[0]))
            else:
                samples[[0, -1]] = np.asarray(line.coords)[[0, -1]]
            dense.append(LineString(samples))
        for tolerance in (.04, .075, .1, .15, .2, .3, .4, .55, .75):
            lines = [curve.simplify(tolerance) for curve in dense]
            if any(len(g.coords) > max_vertices or not g.is_simple or not g.has_z or not permitted.covers(g)
                   for g in lines):
                continue
            candidate = metric.copy()
            candidate.geometry = gpd.GeoSeries(lines, index=candidate.index, crs=epsg)
            candidate = candidate.to_crs(route.crs)
            if extras.check_route(plot, validation_profile, layer_for(candidate)):
                continue
            for index, column in enumerate(('X', 'Y', 'Z')):
                if column in candidate:
                    candidate[column] = [g.coords[0][index] for g in candidate.geometry]
            return candidate, (f'Rota suavizada: {sharp} → 0 avisos de curva fechada. '
                               f'Raio mínimo validado: {profile.min_turning_radius_m:.2f} m.')
    return route, f'Persistem {sharp} aviso(s) de curva fechada. Nenhuma suavização passou na revalidação.'
