"""Keep raster probabilities and vector measurements in a metric CRS."""

import geopandas as gpd
import numpy as np
from pyproj import CRS
from rasterio.transform import array_bounds
from rasterio.warp import calculate_default_transform, reproject, Resampling
from shapely.geometry import box


def metric_probability_grid(prob_map, transform, crs, geometry=None, logger=print):
    if crs is None:
        raise ValueError('O raster precisa ter CRS definido para calcular áreas e distâncias.')
    source_crs = CRS.from_user_input(crs)
    if source_crs.is_projected and all(
        abs(axis.unit_conversion_factor - 1.0) < 1e-9
        for axis in source_crs.axis_info[:2]
    ):
        return prob_map, transform, crs, geometry

    height, width = prob_map.shape
    bounds = array_bounds(height, width, transform)
    domain = geometry if geometry is not None and not geometry.is_empty else box(*bounds)
    frame = gpd.GeoSeries([domain], crs=source_crs)
    target_crs = frame.estimate_utm_crs()
    if target_crs is None:
        raise ValueError('Não foi possível determinar um CRS UTM para o recorte.')
    target_transform, target_width, target_height = calculate_default_transform(
        source_crs, target_crs, width, height, *bounds
    )
    logger(f'  Reprojetando mapa de probabilidades para cálculos em metros: {target_crs}')
    projected = np.zeros((target_height, target_width), dtype=np.float32)
    reproject(
        source=prob_map, destination=projected,
        src_transform=transform, src_crs=source_crs,
        dst_transform=target_transform, dst_crs=target_crs,
        resampling=Resampling.bilinear,
    )
    projected_geometry = frame.to_crs(target_crs).iloc[0] if geometry is not None else None
    return projected, target_transform, target_crs, projected_geometry
