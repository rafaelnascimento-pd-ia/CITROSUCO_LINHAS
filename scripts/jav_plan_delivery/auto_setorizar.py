#!/usr/bin/env python3
"""Valida projetos com o JAV Plan Inspector e separa setores com manobras inviáveis.

Regras são avaliadas pelo próprio plugin (via qgis_process). Zonas de manobra
vermelhas podem ser resolvidas dividindo as linhas em setores contíguos. Outros
achados de severidade "problema" interrompem o processo, pois corrigi-los sem
informação da lavoura poderia deslocar plantio, bordadura ou rota.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import pandas as pd


SIDECARS = {".shp", ".shx", ".dbf", ".prj", ".cpg", ".qix", ".sbn", ".sbx"}


@dataclass
class Inspection:
    zones: gpd.GeoDataFrame
    findings: gpd.GeoDataFrame
    report: Path

    @property
    def problem_zones(self) -> gpd.GeoDataFrame:
        if self.zones.empty or "severidade" not in self.zones:
            return self.zones.iloc[0:0]
        return self.zones[self.zones["severidade"].astype(str).str.lower() == "problema"]

    @property
    def problem_findings(self) -> gpd.GeoDataFrame:
        if self.findings.empty or "severidade" not in self.findings:
            return self.findings.iloc[0:0]
        return self.findings[self.findings["severidade"].astype(str).str.lower() == "problema"]


def _layer(path: Path) -> gpd.GeoDataFrame:
    frame = gpd.read_file(path)
    if frame.empty:
        raise ValueError(f"Camada vazia: {path}")
    return frame


def _run_inspector(
    qgis_process: str,
    border: Path,
    rows: Path,
    route: Path | None,
    restricted: Path | None,
    audit_dir: Path,
) -> Inspection:
    audit_dir.mkdir(parents=True, exist_ok=True)
    zones = audit_dir / "zonas.gpkg"
    findings = audit_dir / "achados.gpkg"
    report = audit_dir / "relatorio.html"
    command = [
        qgis_process,
        "run",
        "jav:inspecionar_talhao",
        "--",
        f"BORDADURA={border}",
        f"LINHAS={rows}",
    ]
    if route is not None:
        command.append(f"ROTA={route}")
    if restricted is not None:
        command.append(f"AREA_RESTRITA={restricted}")
    command.extend((f"ZONAS={zones}", f"ACHADOS={findings}", f"RELATORIO={report}"))
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    result = subprocess.run(command, capture_output=True, text=True, env=env)
    if result.returncode:
        raise RuntimeError(
            f"JAV Plan Inspector falhou para {rows.name}:\n"
            f"{result.stdout}\n{result.stderr}"
        )
    if not zones.exists() or not findings.exists() or not report.exists():
        raise RuntimeError(f"O Inspector não gerou todas as saídas para {rows.name}.")
    return Inspection(gpd.read_file(zones), gpd.read_file(findings), report)


def _problem_messages(inspection: Inspection) -> list[str]:
    messages = []
    for _, row in inspection.problem_findings.iterrows():
        code = str(row.get("codigo", "PROBLEM"))
        messages.append(f"{code}: {row.get('mensagem', '')}")
    return messages


def _affected_fids(zone: pd.Series) -> list[int]:
    raw = zone.get("linhas")
    if raw is None or pd.isna(raw):
        return []
    try:
        return [int(value.strip()) for value in str(raw).split(",") if value.strip()]
    except ValueError:
        return []


def _save_rows(frame: gpd.GeoDataFrame, path: Path) -> None:
    out = frame.copy().reset_index(drop=True)
    if "line_order" not in out.columns:
        raise ValueError("A camada de linhas precisa do campo line_order para setorizar.")
    out["line_order"] = range(1, len(out) + 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_file(path, driver="ESRI Shapefile", encoding="UTF-8")
    path.with_suffix(".cpg").write_text("UTF-8\n", encoding="ascii")


def _copy_shapefile(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    for companion in source.parent.iterdir():
        if companion.stem == source.stem and companion.suffix.lower() in SIDECARS:
            shutil.copy2(companion, destination.with_suffix(companion.suffix.lower()))
    if not destination.exists():
        raise FileNotFoundError(f"Arquivo .shp não copiado: {source}")


def _write_project(
    destination: Path,
    border: Path,
    rows: gpd.GeoDataFrame,
    route: Path | None,
    line_name: str,
    border_name: str,
    route_name: str | None,
) -> tuple[Path, Path, Path | None]:
    row_path = destination / "ENTRE_RIOS_LINHAS" / line_name
    border_path = destination / "ENTRE_RIOS_BORDADURAS" / border_name
    route_path = destination / "ENTRE_RIOS_ROTAS_BORDADURA" / route_name if route and route_name else None
    _save_rows(rows, row_path)
    _copy_shapefile(border, border_path)
    if route is not None and route_path is not None:
        _copy_shapefile(route, route_path)
    return border_path, row_path, route_path


def _split_recursive(
    rows: gpd.GeoDataFrame,
    border: Path,
    route: Path | None,
    restricted: Path | None,
    qgis_process: str,
    trial_dir: Path,
    max_depth: int,
) -> list[gpd.GeoDataFrame]:
    if max_depth <= 0:
        raise RuntimeError("Limite de divisões atingido sem remover as zonas vermelhas.")
    candidate = trial_dir / f"candidate_{len(list(trial_dir.glob('candidate_*.shp'))):04d}.shp"
    _save_rows(rows, candidate)
    inspection = _run_inspector(
        qgis_process,
        border,
        candidate,
        route,
        restricted,
        trial_dir / f"audit_{candidate.stem}",
    )
    non_zone_problems = _problem_messages(inspection)
    if non_zone_problems:
        raise RuntimeError(
            "O Inspector encontrou problemas nos dados que não se corrigem dividindo "
            "as linhas:\n- " + "\n- ".join(non_zone_problems)
        )
    zones = inspection.problem_zones
    if zones.empty:
        return [rows.reset_index(drop=True)]
    if len(rows) < 2:
        messages = zones.get("mensagem", pd.Series(dtype=str)).astype(str).tolist()
        raise RuntimeError("Zona vermelha em setor indivisível: " + "; ".join(messages))

    # Each zone stores the original feature IDs that produced it. Split between
    # the midpoint of the widest affected span, then inspect both children.
    candidate_cuts = []
    for _, zone in zones.iterrows():
        fids = sorted(set(_affected_fids(zone)))
        positions = [fid for fid in fids if 0 <= fid < len(rows)]
        if not positions:
            continue
        low, high = min(positions), max(positions)
        cut = (low + high) // 2 + 1
        if 0 < cut < len(rows):
            candidate_cuts.append((high - low, cut))
    if not candidate_cuts:
        messages = zones.get("mensagem", pd.Series(dtype=str)).astype(str).tolist()
        raise RuntimeError("Não foi possível localizar as linhas da zona vermelha: " + "; ".join(messages))
    _, cut = max(candidate_cuts)
    left = rows.iloc[:cut].copy().reset_index(drop=True)
    right = rows.iloc[cut:].copy().reset_index(drop=True)
    return (
        _split_recursive(left, border, route, restricted, qgis_process, trial_dir, max_depth - 1)
        + _split_recursive(right, border, route, restricted, qgis_process, trial_dir, max_depth - 1)
    )


def _validate_final_sector(
    sector_dir: Path,
    border_path: Path,
    row_path: Path,
    route_path: Path | None,
    restricted: Path | None,
    qgis_process: str,
) -> Inspection:
    inspection = _run_inspector(
        qgis_process,
        border_path,
        row_path,
        route_path,
        restricted,
        sector_dir / "INSPECAO",
    )
    messages = _problem_messages(inspection)
    if messages or not inspection.problem_zones.empty:
        raise RuntimeError(
            f"Setor final ainda tem problemas: {sector_dir}\n"
            + "\n".join(messages)
            + "\n"
            + "\n".join(inspection.problem_zones.get("mensagem", pd.Series(dtype=str)).astype(str))
        )
    return inspection


def sectorize_plot(
    lines_path: Path,
    borders_dir: Path,
    routes_dir: Path,
    output_dir: Path,
    restricted: Path | None = None,
    qgis_process: str = "qgis_process",
) -> list[Path]:
    match = re.fullmatch(r"LINHAS_(.+)\.shp", lines_path.name, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Nome de linhas deve seguir LINHAS_<ID>.shp: {lines_path.name}")
    field_id = match.group(1)
    border_path = borders_dir / f"BORDADURA_{field_id}.shp"
    route_path = routes_dir / f"ROTA_BORDADURA_{field_id}.shp"
    if not border_path.exists():
        raise FileNotFoundError(f"Bordadura correspondente não encontrada: {border_path}")
    if not route_path.exists():
        route_path = None

    root = output_dir / f"LINHAS_{field_id}_SETORES"
    if root.exists():
        raise FileExistsError(f"Saída já existe; escolha uma pasta nova: {root}")
    rows = _layer(lines_path)
    if "line_order" not in rows.columns:
        raise ValueError(f"{lines_path.name} não tem line_order; corrija a ordenação antes de setorizar.")

    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f"jav_sectorize_{field_id}_", dir=output_dir
    ) as staging_name:
        staging = Path(staging_name)
        trial = staging / "trial"
        trial.mkdir()
        staged_root = staging / root.name
        sectors = _split_recursive(
            rows,
            border_path,
            route_path,
            restricted,
            qgis_process,
            trial,
            max_depth=max(1, len(rows)),
        )

        result_paths = []
        for index, sector_rows in enumerate(sectors, 1):
            sector_dir = staged_root / f"SETOR_{index:02d}"
            border_out, rows_out, route_out = _write_project(
                sector_dir,
                border_path,
                sector_rows,
                route_path,
                lines_path.name,
                border_path.name,
                route_path.name if route_path else None,
            )
            restricted_out = None
            if restricted is not None:
                restricted_out = sector_dir / "AREA_RESTRITA" / restricted.name
                if restricted.suffix.lower() == ".shp":
                    _copy_shapefile(restricted, restricted_out)
                else:
                    restricted_out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(restricted, restricted_out)
            _validate_final_sector(
                sector_dir, border_out, rows_out, route_out, restricted_out, qgis_process
            )
            result_paths.append(rows_out)
        shutil.move(str(staged_root), str(root))
    return [root / path.relative_to(staged_root) for path in result_paths]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspeciona shapefiles no JAV Plan Inspector e divide zonas de manobra inviáveis."
    )
    parser.add_argument("--linhas-dir", type=Path, required=True)
    parser.add_argument("--bordaduras-dir", type=Path, required=True)
    parser.add_argument("--rotas-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--area-restrita", type=Path)
    parser.add_argument("--qgis-process", default="qgis_process")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    line_paths = sorted(args.linhas_dir.glob("LINHAS_*.shp"))
    if not line_paths:
        parser.error(f"Nenhum LINHAS_*.shp encontrado em {args.linhas_dir}")
    all_rows = []
    for line_path in line_paths:
        all_rows.extend(
            sectorize_plot(
                line_path,
                args.bordaduras_dir,
                args.rotas_dir,
                args.output_dir,
                args.area_restrita,
                args.qgis_process,
            )
        )
    print(f"Concluído: {len(all_rows)} setores sem severidade 'problema'.")
    for path in all_rows:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
