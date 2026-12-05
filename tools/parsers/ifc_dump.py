#!/usr/bin/env python3
"""Compact, low-memory IFC (IFC2X3 / IFC4 / IFC4X3) parser & spatial dumper.

Designed for the PLE 2 CPU / 4 GB RAM container budget:
- Extracts schema, units (with SI meter scale factor), spatial hierarchy
  (`IfcSite` -> `IfcBuilding` -> `IfcBuildingStorey` with elevations),
  structural grids (`IfcGrid`), MEP distribution systems, element counts by
  IFC class, and a compact per-element schedule.
- Computes world placement `(x, y, z)`, extruded/swept cross-section dimensions,
  and world axis-aligned bounding boxes (`bbox_m`) directly from STEP entities
  (`IfcExtrudedAreaSolid`, `IfcSweptDiskSolid`, `IfcBoundingBox`, `IfcMappedItem`,
  tessellated face sets, and `IfcFacetedBrep`) using pure NumPy — avoiding costly
  OpenCascade C++ B-Rep meshing unless `--occ-bbox` is explicitly requested.

CLI usage:
    python ifc_dump.py <model.ifc> [--json] [--pretty] [--max-elements N]
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

try:
    import ifcopenshell
    import ifcopenshell.util.element as ifc_element
    import ifcopenshell.util.placement as ifc_placement
    import ifcopenshell.util.unit as ifc_unit
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "ifcopenshell is required for ifc_dump.py "
        "(install via `pip install ifcopenshell`)."
    ) from exc


SPATIAL_CONTAINERS = {
    "IfcProject",
    "IfcSite",
    "IfcBuilding",
    "IfcBuildingStorey",
    "IfcFacility",
    "IfcFacilityPart",
}


def _r(val: float, ndigits: int = 4) -> float:
    """Round float cleanly and normalize -0.0 to 0.0."""
    out = round(float(val), ndigits)
    return 0.0 if out == 0.0 else out


def _clean_scalar(val: Any) -> Any:
    if isinstance(val, bool) or val is None:
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, (float, np.floating)):
        if math.isnan(val) or math.isinf(val):
            return None
        return _r(float(val), 4)
    if isinstance(val, str):
        s = val.strip()
        return s if s else None
    if isinstance(val, (list, tuple)):
        cleaned = [_clean_scalar(v) for v in val]
        return [v for v in cleaned if v is not None]
    return str(val)


def _extract_units(model: ifcopenshell.file) -> dict[str, Any]:
    scale_m = 1.0
    try:
        scale_m = float(ifc_unit.calculate_unit_scale(model))
    except Exception:
        scale_m = 1.0

    unit_info: dict[str, Any] = {
        "length_scale_to_m": _r(scale_m, 8),
        "coords_reported_in": "m",
    }
    assignments = model.by_type("IfcUnitAssignment")
    if not assignments:
        return unit_info

    type_map = {
        "LENGTHUNIT": "length_unit",
        "AREAUNIT": "area_unit",
        "VOLUMEUNIT": "volume_unit",
        "PLANEANGLEUNIT": "angle_unit",
    }
    for u in assignments[0].Units or ():
        utype = getattr(u, "UnitType", None)
        if utype not in type_map:
            continue
        if u.is_a("IfcConversionBasedUnit"):
            uname = getattr(u, "Name", None) or u.is_a()
        elif u.is_a("IfcSIUnit"):
            prefix = getattr(u, "Prefix", None) or ""
            name = getattr(u, "Name", None) or ""
            uname = f"{prefix}{name}"
        else:
            uname = u.is_a()
        unit_info[type_map[utype]] = uname
    return unit_info


def _world_matrix_m(placement_entity: Any, scale_m: float) -> np.ndarray:
    """Return 4x4 homogeneous world matrix with translation scaled to SI meters."""
    if placement_entity is None:
        return np.eye(4, dtype=float)
    try:
        mat = np.array(ifc_placement.get_local_placement(placement_entity), dtype=float)
        mat[:3, 3] *= scale_m
        return mat
    except Exception:
        return np.eye(4, dtype=float)


def _axis2placement_matrix_m(pos_entity: Any, scale_m: float) -> np.ndarray:
    """Convert IfcAxis2Placement3D / IfcAxis2Placement2D / Operator to 4x4 matrix in meters."""
    if pos_entity is None:
        return np.eye(4, dtype=float)
    try:
        if pos_entity.is_a("IfcCartesianTransformationOperator3D"):
            mat = np.eye(4, dtype=float)
            origin = getattr(pos_entity, "LocalOrigin", None)
            if origin is not None:
                coords = list(origin.Coordinates) + [0.0] * (3 - len(origin.Coordinates))
                mat[:3, 3] = [c * scale_m for c in coords[:3]]
            s = float(getattr(pos_entity, "Scale", None) or 1.0)
            a1 = getattr(pos_entity, "Axis1", None)
            a2 = getattr(pos_entity, "Axis2", None)
            a3 = getattr(pos_entity, "Axis3", None)
            if a1 and a3:
                z = np.array(a3.DirectionRatios[:3], dtype=float)
                z /= np.linalg.norm(z) or 1.0
                x = np.array(a1.DirectionRatios[:3], dtype=float)
                x = x - np.dot(x, z) * z
                x /= np.linalg.norm(x) or 1.0
                y = np.cross(z, x)
                if a2:
                    y_hint = np.array(a2.DirectionRatios[:3], dtype=float)
                    if np.dot(y, y_hint) < 0:
                        y = -y
                mat[:3, 0] = x * s
                mat[:3, 1] = y * s
                mat[:3, 2] = z * s
            else:
                mat[:3, :3] *= s
            return mat

        mat = np.array(ifc_placement.a2p(pos_entity), dtype=float)
        mat[:3, 3] *= scale_m
        return mat
    except Exception:
        return np.eye(4, dtype=float)


def _curve_points_raw(curve: Any) -> list[tuple[float, ...]]:
    """Extract ordered coordinate tuples from common IFC 2D/3D curves."""
    if curve is None:
        return []
    if curve.is_a("IfcPolyline"):
        return [tuple(float(c) for c in pt.Coordinates) for pt in (curve.Points or ()) if pt]
    if curve.is_a("IfcIndexedPolyCurve"):
        pts_ent = getattr(curve, "Points", None)
        if pts_ent and hasattr(pts_ent, "CoordList"):
            return [tuple(float(c) for c in row) for row in (pts_ent.CoordList or ())]
    if curve.is_a("IfcTrimmedCurve"):
        pts: list[tuple[float, ...]] = []
        for trim in (getattr(curve, "Trim1", None) or (), getattr(curve, "Trim2", None) or ()):
            for item in trim:
                if hasattr(item, "is_a") and item.is_a("IfcCartesianPoint"):
                    pts.append(tuple(float(c) for c in item.Coordinates))
        if pts:
            return pts
        return _curve_points_raw(getattr(curve, "BasisCurve", None))
    if curve.is_a("IfcCompositeCurve"):
        pts = []
        for seg in getattr(curve, "Segments", None) or ():
            pts.extend(_curve_points_raw(getattr(seg, "ParentCurve", None)))
        return pts
    return []


def _apply_profile_2d_pos(
    corners_2d: np.ndarray, pos_2d: Any, scale_m: float
) -> np.ndarray:
    if pos_2d is None:
        return corners_2d
    try:
        loc = getattr(pos_2d, "Location", None)
        tx = float(loc.Coordinates[0]) * scale_m if loc else 0.0
        ty = float(loc.Coordinates[1]) * scale_m if loc and len(loc.Coordinates) > 1 else 0.0
        ref = getattr(pos_2d, "RefDirection", None)
        if ref and len(ref.DirectionRatios) >= 2:
            dx, dy = float(ref.DirectionRatios[0]), float(ref.DirectionRatios[1])
            norm = math.hypot(dx, dy) or 1.0
            dx, dy = dx / norm, dy / norm
        else:
            dx, dy = 1.0, 0.0
        rot = np.array([[dx, -dy], [dy, dx]], dtype=float)
        return (corners_2d @ rot.T) + np.array([tx, ty], dtype=float)
    except Exception:
        return corners_2d


def _profile_summary_and_corners_m(
    profile: Any, scale_m: float
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Return compact profile metadata (in meters) and Nx2 local 2D boundary points."""
    if profile is None:
        return {}, None

    info: dict[str, Any] = {}
    pts_2d: np.ndarray | None = None
    pos_2d = getattr(profile, "Position", None)

    if profile.is_a("IfcRectangleProfileDef"):
        wx = float(profile.XDim) * scale_m
        wy = float(profile.YDim) * scale_m
        info = {"profile": "rect", "wx_m": _r(wx), "wy_m": _r(wy)}
        if profile.is_a("IfcRectangleHollowProfileDef") and getattr(profile, "WallThickness", None):
            info["wall_t_m"] = _r(float(profile.WallThickness) * scale_m)
        pts_2d = np.array(
            [[-wx / 2, -wy / 2], [wx / 2, -wy / 2], [wx / 2, wy / 2], [-wx / 2, wy / 2]],
            dtype=float,
        )
        pts_2d = _apply_profile_2d_pos(pts_2d, pos_2d, scale_m)

    elif profile.is_a("IfcCircleProfileDef"):
        r = float(profile.Radius) * scale_m
        info = {"profile": "circle", "diam_m": _r(2.0 * r)}
        if profile.is_a("IfcCircleHollowProfileDef") and getattr(profile, "WallThickness", None):
            info["wall_t_m"] = _r(float(profile.WallThickness) * scale_m)
        pts_2d = np.array([[-r, -r], [r, -r], [r, r], [-r, r]], dtype=float)
        pts_2d = _apply_profile_2d_pos(pts_2d, pos_2d, scale_m)

    elif profile.is_a("IfcIShapeProfileDef"):
        wx = float(profile.OverallWidth) * scale_m
        wy = float(profile.OverallDepth) * scale_m
        info = {
            "profile": "I",
            "wx_m": _r(wx),
            "wy_m": _r(wy),
            "tw_m": _r(float(profile.WebThickness) * scale_m),
            "tf_m": _r(float(profile.FlangeThickness) * scale_m),
        }
        pts_2d = np.array(
            [[-wx / 2, -wy / 2], [wx / 2, -wy / 2], [wx / 2, wy / 2], [-wx / 2, wy / 2]],
            dtype=float,
        )
        pts_2d = _apply_profile_2d_pos(pts_2d, pos_2d, scale_m)

    elif profile.is_a() in (
        "IfcUShapeProfileDef",
        "IfcCShapeProfileDef",
        "IfcLShapeProfileDef",
        "IfcTShapeProfileDef",
        "IfcZShapeProfileDef",
    ):
        wx = float(getattr(profile, "Width", None) or getattr(profile, "FlangeWidth", 0.0)) * scale_m
        wy = float(getattr(profile, "Depth", 0.0)) * scale_m
        info = {"profile": profile.is_a().replace("Ifc", "").replace("ProfileDef", ""), "wx_m": _r(wx), "wy_m": _r(wy)}
        if wx > 0 and wy > 0:
            pts_2d = np.array(
                [[-wx / 2, -wy / 2], [wx / 2, -wy / 2], [wx / 2, wy / 2], [-wx / 2, wy / 2]],
                dtype=float,
            )
            pts_2d = _apply_profile_2d_pos(pts_2d, pos_2d, scale_m)

    elif profile.is_a("IfcArbitraryClosedProfileDef"):
        raw_pts = _curve_points_raw(getattr(profile, "OuterCurve", None))
        if raw_pts:
            arr = np.array([[p[0] * scale_m, p[1] * scale_m] for p in raw_pts if len(p) >= 2], dtype=float)
            if len(arr) >= 3:
                span = arr.max(axis=0) - arr.min(axis=0)
                info = {
                    "profile": "poly",
                    "wx_m": _r(span[0]),
                    "wy_m": _r(span[1]),
                    "verts": int(len(arr)),
                }
                pts_2d = arr

    elif profile.is_a("IfcCompositeProfileDef"):
        sub_pts = []
        for sub in getattr(profile, "Profiles", None) or ():
            _, sp = _profile_summary_and_corners_m(sub, scale_m)
            if sp is not None:
                sub_pts.append(sp)
        if sub_pts:
            pts_2d = np.vstack(sub_pts)
            span = pts_2d.max(axis=0) - pts_2d.min(axis=0)
            info = {"profile": "composite", "wx_m": _r(span[0]), "wy_m": _r(span[1])}

    return info, pts_2d


def _transform_points(mat: np.ndarray, pts_3d: np.ndarray) -> np.ndarray:
    ones = np.ones((len(pts_3d), 1), dtype=float)
    hom = np.hstack([pts_3d, ones])
    return (hom @ mat.T)[:, :3]


def _inspect_rep_item(
    item: Any,
    parent_mat_m: np.ndarray,
    scale_m: float,
    depth: int = 0,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Extract STEP geometry hints and world 3D bound points without OpenCascade."""
    if item is None or depth > 6:
        return {}, []

    # Unwrap Boolean clipping / CSG trees cleanly (note conservative unclipped bounds)
    if item.is_a("IfcBooleanResult"):
        meta, pts_list = _inspect_rep_item(
            getattr(item, "FirstOperand", None), parent_mat_m, scale_m, depth + 1
        )
        meta = dict(meta)
        meta["boolean_clipped"] = True
        return meta, pts_list

    # Resolve shared type representations (IfcMappedItem)
    if item.is_a("IfcMappedItem"):
        src = getattr(item, "MappingSource", None)
        tgt = getattr(item, "MappingTarget", None)
        if src is None:
            return {}, []
        m_tgt = _axis2placement_matrix_m(tgt, scale_m)
        m_orig = _axis2placement_matrix_m(getattr(src, "MappingOrigin", None), scale_m)
        try:
            m_orig_inv = np.linalg.inv(m_orig)
        except np.linalg.LinAlgError:
            m_orig_inv = np.eye(4, dtype=float)
        composed = parent_mat_m @ m_tgt @ m_orig_inv
        mapped_rep = getattr(src, "MappedRepresentation", None)
        agg_meta: dict[str, Any] = {}
        agg_pts: list[np.ndarray] = []
        for sub in getattr(mapped_rep, "Items", None) or ():
            sm, sp = _inspect_rep_item(sub, composed, scale_m, depth + 1)
            if sm and not agg_meta:
                agg_meta = sm
            agg_pts.extend(sp)
        if agg_meta:
            agg_meta["mapped"] = True
        return agg_meta, agg_pts

    # 1. SweptSolid: IfcExtrudedAreaSolid (covers ~95% of BIM structural & MEP segments)
    if item.is_a("IfcExtrudedAreaSolid"):
        m_solid = parent_mat_m @ _axis2placement_matrix_m(getattr(item, "Position", None), scale_m)
        prof_info, pts_2d = _profile_summary_and_corners_m(getattr(item, "SweptArea", None), scale_m)
        ext_depth_m = float(getattr(item, "Depth", 0.0)) * scale_m
        ext_dir_ent = getattr(item, "ExtrudedDirection", None)
        if ext_dir_ent and len(ext_dir_ent.DirectionRatios) >= 3:
            dvec = np.array([float(c) for c in ext_dir_ent.DirectionRatios[:3]], dtype=float)
            dnorm = np.linalg.norm(dvec) or 1.0
            dvec = dvec / dnorm
        else:
            dvec = np.array([0.0, 0.0, 1.0], dtype=float)

        meta = dict(prof_info)
        meta["extrude_m"] = _r(ext_depth_m)
        world_dir = m_solid[:3, :3] @ dvec
        wnorm = np.linalg.norm(world_dir)
        if wnorm > 1e-9:
            world_dir = world_dir / wnorm
            meta["axis_dir"] = [_r(world_dir[0], 3), _r(world_dir[1], 3), _r(world_dir[2], 3)]

        if pts_2d is not None and len(pts_2d) > 0:
            base_3d = np.hstack([pts_2d, np.zeros((len(pts_2d), 1), dtype=float)])
            top_3d = base_3d + (dvec * ext_depth_m)
            corners_world = _transform_points(m_solid, np.vstack([base_3d, top_3d]))
            return meta, [corners_world]
        return meta, []

    # 2. SweptDiskSolid (common for multi-bend pipes, conduits, cables, rebar)
    if item.is_a("IfcSweptDiskSolid"):
        r_m = float(getattr(item, "Radius", 0.0)) * scale_m
        raw_pts = _curve_points_raw(getattr(item, "Directrix", None))
        meta = {"profile": "swept_disk", "diam_m": _r(2.0 * r_m)}
        if raw_pts:
            pts_3d = np.array(
                [
                    [
                        p[0] * scale_m,
                        p[1] * scale_m if len(p) > 1 else 0.0,
                        p[2] * scale_m if len(p) > 2 else 0.0,
                    ]
                    for p in raw_pts
                ],
                dtype=float,
            )
            world_pts = _transform_points(parent_mat_m, pts_3d)
            seg_len = float(np.linalg.norm(np.diff(world_pts, axis=0), axis=1).sum()) if len(world_pts) > 1 else 0.0
            meta["len_m"] = _r(seg_len)
            meta["waypoints"] = int(len(world_pts))
            pad = np.array([r_m, r_m, r_m], dtype=float)
            inflated = np.vstack([world_pts - pad, world_pts + pad])
            return meta, [inflated]
        return meta, []

    # 3. Explicit IfcBoundingBox
    if item.is_a("IfcBoundingBox"):
        corner = getattr(item, "Corner", None)
        cx, cy, cz = (
            [float(c) * scale_m for c in corner.Coordinates[:3]] if corner else [0.0, 0.0, 0.0]
        )
        dx = float(item.XDim) * scale_m
        dy = float(item.YDim) * scale_m
        dz = float(item.ZDim) * scale_m
        corners = np.array(
            [
                [cx, cy, cz],
                [cx + dx, cy, cz],
                [cx, cy + dy, cz],
                [cx, cy, cz + dz],
                [cx + dx, cy + dy, cz + dz],
            ],
            dtype=float,
        )
        meta = {"profile": "bbox", "wx_m": _r(dx), "wy_m": _r(dy), "extrude_m": _r(dz)}
        return meta, [_transform_points(parent_mat_m, corners)]

    # 4. IFC4 Tessellated meshes (IfcTriangulatedFaceSet / IfcPolygonalFaceSet)
    if item.is_a("IfcTessellatedFaceSet"):
        coords_ent = getattr(item, "Coordinates", None)
        if coords_ent and hasattr(coords_ent, "CoordList") and coords_ent.CoordList:
            pts_3d = np.array(coords_ent.CoordList, dtype=float) * scale_m
            world_pts = _transform_points(parent_mat_m, pts_3d)
            return {"profile": "mesh", "verts": int(len(pts_3d))}, [world_pts]

    # 5. Faceted B-Rep / Surface models (bounded vertex scan to stay fast in Python)
    if item.is_a() in ("IfcFacetedBrep", "IfcFaceBasedSurfaceModel", "IfcShellBasedSurfaceModel"):
        shells = []
        if item.is_a("IfcFacetedBrep") and getattr(item, "Outer", None):
            shells = [item.Outer]
        elif item.is_a("IfcFaceBasedSurfaceModel"):
            shells = list(getattr(item, "FbsmFaces", None) or ())
        elif item.is_a("IfcShellBasedSurfaceModel"):
            shells = list(getattr(item, "SbsmBoundary", None) or ())

        verts: list[list[float]] = []
        cap = 2500
        for sh in shells:
            faces = getattr(sh, "CfsFaces", None) or ()
            for face in faces:
                for bnd in getattr(face, "Bounds", None) or ():
                    loop = getattr(bnd, "Bound", None)
                    if loop and loop.is_a("IfcPolyLoop"):
                        for pt in getattr(loop, "Polygon", None) or ():
                            verts.append([float(c) * scale_m for c in pt.Coordinates[:3]])
                            if len(verts) >= cap:
                                break
                    if len(verts) >= cap:
                        break
                if len(verts) >= cap:
                    break
        if verts:
            world_pts = _transform_points(parent_mat_m, np.array(verts, dtype=float))
            return {"profile": "brep", "sampled_verts": len(verts)}, [world_pts]

    return {"rep_item": item.is_a()}, []


def _extract_element_geometry(
    element: Any,
    world_mat_m: np.ndarray,
    scale_m: float,
    occ_settings: Any = None,
) -> dict[str, Any]:
    """Extract world placement, STEP shape dimensions, and world AABB in SI meters."""
    pos_m = [_r(world_mat_m[0, 3]), _r(world_mat_m[1, 3]), _r(world_mat_m[2, 3])]
    geom_out: dict[str, Any] = {"pos_m": pos_m}

    rep = getattr(element, "Representation", None)
    if rep is None:
        return geom_out

    representations = getattr(rep, "Representations", None) or ()
    # Prioritize Body / SweptSolid / Tessellation / Brep over Axis or Box fallback
    body_reps = []
    fallback_reps = []
    axis_reps = []
    for r in representations:
        ident = (getattr(r, "RepresentationIdentifier", None) or "").lower()
        if ident in ("body", "facetation", "mesh", ""):
            body_reps.append(r)
        elif ident == "axis":
            axis_reps.append(r)
        else:
            fallback_reps.append(r)

    chosen_meta: dict[str, Any] = {}
    world_point_sets: list[np.ndarray] = []

    for r in body_reps + fallback_reps:
        for item in getattr(r, "Items", None) or ():
            meta, pts = _inspect_rep_item(item, world_mat_m, scale_m)
            if meta and not chosen_meta:
                chosen_meta = meta
            elif meta and "profile" in meta and "profile" not in chosen_meta:
                chosen_meta = meta
            world_point_sets.extend(pts)
        if world_point_sets:
            break

    # Extract 2D/3D Axis curve length/endpoints if no solid bounds found
    if not world_point_sets and axis_reps:
        for r in axis_reps:
            for item in getattr(r, "Items", None) or ():
                raw_pts = _curve_points_raw(item)
                if raw_pts:
                    pts_3d = np.array(
                        [
                            [
                                p[0] * scale_m,
                                p[1] * scale_m if len(p) > 1 else 0.0,
                                p[2] * scale_m if len(p) > 2 else 0.0,
                            ]
                            for p in raw_pts
                        ],
                        dtype=float,
                    )
                    wpts = _transform_points(world_mat_m, pts_3d)
                    world_point_sets.append(wpts)
                    if len(wpts) > 1:
                        seg_len = float(np.linalg.norm(np.diff(wpts, axis=0), axis=1).sum())
                        chosen_meta.setdefault("axis_len_m", _r(seg_len))

    # Optional OpenCascade fallback for advanced B-Reps only if explicitly enabled
    if (not world_point_sets or chosen_meta.get("boolean_clipped")) and occ_settings is not None:
        try:
            import ifcopenshell.geom as ifc_geom

            shape = ifc_geom.create_shape(occ_settings, element)
            verts = np.array(shape.geometry.verts, dtype=float).reshape(-1, 3)
            if len(verts) > 0:
                world_point_sets = [verts]  # ifcopenshell.geom outputs SI meters with USE_WORLD_COORDS
                chosen_meta["occ_meshed"] = True
                chosen_meta.pop("boolean_clipped", None)
        except Exception:
            pass

    if chosen_meta:
        geom_out["shape"] = chosen_meta

    if world_point_sets:
        all_pts = np.vstack(world_point_sets)
        mins = all_pts.min(axis=0)
        maxs = all_pts.max(axis=0)
        geom_out["bbox_m"] = [
            _r(mins[0]),
            _r(mins[1]),
            _r(mins[2]),
            _r(maxs[0]),
            _r(maxs[1]),
            _r(maxs[2]),
        ]

    openings = getattr(element, "HasOpenings", None) or ()
    if openings:
        geom_out["openings_count"] = len(openings)

    return geom_out


def _extract_psets_compact(element: Any) -> dict[str, dict[str, Any]]:
    """Extract PropertySets and ElementQuantities without internal STEP id clutter."""
    try:
        raw_psets = ifc_element.get_psets(element)
    except Exception:
        return {}

    cleaned: dict[str, dict[str, Any]] = {}
    for pset_name, props in raw_psets.items():
        if not isinstance(props, dict):
            continue
        sub: dict[str, Any] = {}
        for k, v in props.items():
            if k == "id":
                continue
            cv = _clean_scalar(v)
            if cv is not None and cv != [] and cv != "":
                sub[k] = cv
        if sub:
            cleaned[pset_name] = sub
    return cleaned


def _extract_spatial_hierarchy(model: ifcopenshell.file, scale_m: float) -> list[dict[str, Any]]:
    """Build Site -> Building -> Storey spatial tree with elevations in meters."""

    def visit_spatial(node: Any) -> dict[str, Any]:
        wmat = _world_matrix_m(getattr(node, "ObjectPlacement", None), scale_m)
        entry: dict[str, Any] = {
            "id": getattr(node, "GlobalId", None),
            "cls": node.is_a(),
            "name": getattr(node, "Name", None) or getattr(node, "LongName", None) or "<unnamed>",
            "z_m": _r(wmat[2, 3]),
        }
        if getattr(node, "LongName", None) and getattr(node, "LongName", None) != entry["name"]:
            entry["long_name"] = node.LongName
        if node.is_a("IfcBuildingStorey") and getattr(node, "Elevation", None) is not None:
            entry["elev_m"] = _r(float(node.Elevation) * scale_m)
        if node.is_a("IfcSite") and getattr(node, "RefElevation", None) is not None:
            entry["ref_elev_m"] = _r(float(node.RefElevation) * scale_m)

        contained_count = 0
        for rel in getattr(node, "ContainsElements", None) or ():
            contained_count += len(getattr(rel, "RelatedElements", None) or ())
        if contained_count:
            entry["contained_elements"] = contained_count

        children = []
        for rel in getattr(node, "IsDecomposedBy", None) or ():
            for child in getattr(rel, "RelatedObjects", None) or ():
                if child.is_a("IfcSpatialStructureElement") or child.is_a("IfcSpatialElement"):
                    if not child.is_a("IfcSpace"):
                        children.append(visit_spatial(child))
        if children:
            if all(c["cls"] == "IfcBuildingStorey" for c in children):
                children.sort(key=lambda c: c.get("elev_m", c.get("z_m", 0.0)))
            entry["children"] = children
        return entry

    roots: list[dict[str, Any]] = []
    projects = model.by_type("IfcProject")
    if projects:
        for rel in getattr(projects[0], "IsDecomposedBy", None) or ():
            for child in getattr(rel, "RelatedObjects", None) or ():
                roots.append(visit_spatial(child))
    else:
        for site in model.by_type("IfcSite"):
            roots.append(visit_spatial(site))
    return roots


def _extract_grids(model: ifcopenshell.file, scale_m: float) -> list[dict[str, Any]]:
    """Extract structural grids (U/V/W axes in world meters) for grid-offset & routing tasks."""
    grids_out: list[dict[str, Any]] = []
    for grid in model.by_type("IfcGrid"):
        wmat = _world_matrix_m(getattr(grid, "ObjectPlacement", None), scale_m)
        axes_summary: dict[str, list[dict[str, Any]]] = {}
        for axis_group_name in ("UAxes", "VAxes", "WAxes"):
            axes = getattr(grid, axis_group_name, None) or ()
            if not axes:
                continue
            grp: list[dict[str, Any]] = []
            for ax in axes:
                tag = getattr(ax, "AxisTag", None) or "?"
                raw_pts = _curve_points_raw(getattr(ax, "AxisCurve", None))
                ax_entry: dict[str, Any] = {"tag": tag}
                if len(raw_pts) >= 2:
                    pts_3d = np.array(
                        [
                            [
                                raw_pts[0][0] * scale_m,
                                raw_pts[0][1] * scale_m if len(raw_pts[0]) > 1 else 0.0,
                                raw_pts[0][2] * scale_m if len(raw_pts[0]) > 2 else 0.0,
                            ],
                            [
                                raw_pts[-1][0] * scale_m,
                                raw_pts[-1][1] * scale_m if len(raw_pts[-1]) > 1 else 0.0,
                                raw_pts[-1][2] * scale_m if len(raw_pts[-1]) > 2 else 0.0,
                            ],
                        ],
                        dtype=float,
                    )
                    wpts = _transform_points(wmat, pts_3d)
                    ax_entry["p1_m"] = [_r(wpts[0, 0]), _r(wpts[0, 1])]
                    ax_entry["p2_m"] = [_r(wpts[1, 0]), _r(wpts[1, 1])]
                grp.append(ax_entry)
            axes_summary[axis_group_name] = grp
        grids_out.append(
            {
                "id": getattr(grid, "GlobalId", None),
                "name": getattr(grid, "Name", None) or "Grid",
                "origin_m": [_r(wmat[0, 3]), _r(wmat[1, 3]), _r(wmat[2, 3])],
                "axes": axes_summary,
            }
        )
    return grids_out


def _extract_systems(model: ifcopenshell.file) -> list[dict[str, Any]]:
    """Extract IfcSystem / IfcDistributionSystem groups and member counts."""
    systems_out: list[dict[str, Any]] = []
    for sys_ent in model.by_type("IfcSystem"):
        member_count = 0
        for rel in getattr(sys_ent, "IsGroupedBy", None) or ():
            member_count += len(getattr(rel, "RelatedObjects", None) or ())
        entry: dict[str, Any] = {
            "cls": sys_ent.is_a(),
            "name": getattr(sys_ent, "Name", None) or "<unnamed>",
            "members": member_count,
        }
        ptype = getattr(sys_ent, "PredefinedType", None)
        if ptype and ptype != "NOTDEFINED":
            entry["type"] = ptype
        systems_out.append(entry)
    return systems_out


def dump_ifc(
    path: str | Path,
    *,
    max_elements: int | None = None,
    class_filter: set[str] | None = None,
    use_occ_bbox: bool = False,
) -> dict[str, Any]:
    """Parse an IFC STEP file into a compact, deterministic dictionary."""
    t0 = time.perf_counter()
    ifc_path = Path(path)
    model = ifcopenshell.open(str(ifc_path))

    scale_m = _extract_units(model)["length_scale_to_m"]
    units = _extract_units(model)

    projects = model.by_type("IfcProject")
    proj = projects[0] if projects else None
    project_info = {
        "id": getattr(proj, "GlobalId", None) if proj else None,
        "name": getattr(proj, "Name", None) if proj else None,
        "long_name": getattr(proj, "LongName", None) if proj else None,
        "description": getattr(proj, "Description", None) if proj else None,
    }
    project_info = {k: v for k, v in project_info.items() if v is not None}

    occ_settings = None
    if use_occ_bbox:
        try:
            import ifcopenshell.geom as ifc_geom

            occ_settings = ifc_geom.settings()
            occ_settings.set(occ_settings.USE_WORLD_COORDS, True)
        except Exception:
            occ_settings = None

    spatial_tree = _extract_spatial_hierarchy(model, scale_m)
    grids = _extract_grids(model, scale_m)
    systems = _extract_systems(model)

    class_counter: Counter[str] = Counter()
    elements_out: list[dict[str, Any]] = []

    products = model.by_type("IfcProduct")
    for prod in products:
        cls_name = prod.is_a()
        if cls_name in SPATIAL_CONTAINERS or cls_name == "IfcGrid":
            continue
        class_counter[cls_name] += 1

        if class_filter and cls_name not in class_filter:
            continue
        if max_elements is not None and len(elements_out) >= max_elements:
            continue

        wmat = _world_matrix_m(getattr(prod, "ObjectPlacement", None), scale_m)
        geom = _extract_element_geometry(prod, wmat, scale_m, occ_settings=occ_settings)

        container = None
        try:
            container = ifc_element.get_container(prod)
        except Exception:
            container = None
        storey_name = getattr(container, "Name", None) if container else None

        rec: dict[str, Any] = {
            "id": getattr(prod, "GlobalId", None),
            "cls": cls_name,
        }
        if getattr(prod, "Name", None):
            rec["name"] = prod.Name
        tag = getattr(prod, "Tag", None)
        if tag and tag != rec.get("name"):
            rec["tag"] = tag

        ptype = getattr(prod, "PredefinedType", None)
        obj_type = getattr(prod, "ObjectType", None)
        rel_type = None
        try:
            t_ent = ifc_element.get_type(prod)
            rel_type = getattr(t_ent, "Name", None) if t_ent else None
        except Exception:
            rel_type = None

        type_label = rel_type or (ptype if ptype and ptype != "NOTDEFINED" else None) or obj_type
        if type_label:
            rec["type"] = type_label
        if storey_name:
            rec["storey"] = storey_name

        rec.update(geom)

        psets = _extract_psets_compact(prod)
        if psets:
            rec["psets"] = psets

        elements_out.append(rec)

    sorted_counts = dict(sorted(class_counter.items(), key=lambda kv: (-kv[1], kv[0])))
    elapsed_ms = _r((time.perf_counter() - t0) * 1000.0, 2)

    out: dict[str, Any] = {
        "file": ifc_path.name,
        "size_bytes": ifc_path.stat().st_size,
        "schema": getattr(model, "schema_identifier", None) or model.schema,
        "step_entity_count": sum(1 for _ in model),
        "parse_ms": elapsed_ms,
        "project": project_info,
        "units": units,
        "spatial_tree": spatial_tree,
        "class_counts": sorted_counts,
        "total_elements": sum(sorted_counts.values()),
    }
    if grids:
        out["grids"] = grids
    if systems:
        out["systems"] = systems
    if max_elements is not None and len(elements_out) < out["total_elements"]:
        out["elements_truncated_to"] = len(elements_out)
    out["elements"] = elements_out
    return out


def _fmt_shape_brief(el: dict[str, Any]) -> str:
    sh = el.get("shape") or {}
    parts: list[str] = []
    prof = sh.get("profile")
    if prof == "rect":
        parts.append(f"rect {sh.get('wx_m')}x{sh.get('wy_m')}")
    elif prof == "circle":
        parts.append(f"d={sh.get('diam_m')}")
    elif prof == "swept_disk":
        parts.append(f"disk d={sh.get('diam_m')} L={sh.get('len_m')}")
    elif prof == "I":
        parts.append(f"I {sh.get('wx_m')}x{sh.get('wy_m')}")
    elif prof == "poly":
        parts.append(f"poly {sh.get('wx_m')}x{sh.get('wy_m')}({sh.get('verts')}v)")
    elif prof:
        parts.append(str(prof))

    if "extrude_m" in sh:
        parts.append(f"ext={sh['extrude_m']}")
    if sh.get("boolean_clipped"):
        parts.append("clipped")
    if el.get("openings_count"):
        parts.append(f"openings={el['openings_count']}")
    return " ".join(parts) if parts else "-"


def _fmt_psets_brief(psets: dict[str, dict[str, Any]]) -> str:
    if not psets:
        return "-"
    kvs: list[str] = []
    for pset_name, props in psets.items():
        short_pset = pset_name.replace("Pset_", "").replace("Qto_", "")
        inner = ",".join(f"{k}={v}" for k, v in props.items())
        kvs.append(f"{short_pset}[{inner}]")
    return "; ".join(kvs)


def format_compact(data: dict[str, Any]) -> str:
    """Format `dump_ifc()` dictionary as a high-density, token-efficient Markdown table."""
    lines: list[str] = []
    proj_name = data.get("project", {}).get("name") or "<unnamed>"
    u = data.get("units", {})
    lines.append(
        f"# IFC Summary: {data.get('file')} | schema={data.get('schema')} | "
        f"project={proj_name} | step_entities={data.get('step_entity_count')} | "
        f"elements={data.get('total_elements')}"
    )
    lines.append(
        f"Units: raw_length={u.get('length_unit', '?')} "
        f"(scale_to_m={u.get('length_scale_to_m')}), "
        f"area={u.get('area_unit', '?')}, vol={u.get('volume_unit', '?')} "
        f"-> ALL coords/dims/bboxes below in SI meters (m)"
    )

    # Spatial Hierarchy
    lines.append("\n## Spatial Hierarchy")

    def render_node(node: dict[str, Any], indent: int = 0) -> None:
        pad = "  " * indent
        elev = node.get("elev_m", node.get("ref_elev_m", node.get("z_m")))
        cnt = f" (elements={node['contained_elements']})" if "contained_elements" in node else ""
        lines.append(f"{pad}- {node['cls']} '{node['name']}' [id={node['id']}] elev={elev}m{cnt}")
        for ch in node.get("children", ()):
            render_node(ch, indent + 1)

    for root in data.get("spatial_tree", ()):
        render_node(root)

    # Grids
    if data.get("grids"):
        lines.append("\n## Structural Grids")
        for g in data["grids"]:
            ax_parts = []
            for k, axes in g.get("axes", {}).items():
                tags = ",".join(
                    f"{a['tag']}:{a.get('p1_m')}->{a.get('p2_m')}" if "p1_m" in a else a["tag"]
                    for a in axes
                )
                ax_parts.append(f"{k}=[{tags}]")
            lines.append(f"- {g['name']} origin={g['origin_m']}m {' '.join(ax_parts)}")

    # Systems
    if data.get("systems"):
        sys_str = ", ".join(
            f"{s['name']}({s.get('type', s['cls'])}:{s['members']})" for s in data["systems"]
        )
        lines.append(f"\n## Systems: {sys_str}")

    # Class counts
    counts_str = ", ".join(f"{cls}:{cnt}" for cls, cnt in data.get("class_counts", {}).items())
    lines.append(f"\n## Class Counts: {counts_str}")

    # Elements table
    lines.append(
        "\n## Elements (GlobalId | Class | Name/Type | Storey | Pos_m | Shape_m | BBox_m | Psets)"
    )
    for el in data.get("elements", ()):
        nt = el.get("name") or "-"
        if el.get("type") and el.get("type") != nt:
            nt = f"{nt} ({el['type']})"
        pos = ",".join(str(x) for x in el.get("pos_m", ()))
        bbox = ",".join(str(x) for x in el["bbox_m"]) if "bbox_m" in el else "-"
        lines.append(
            f"{el.get('id')} | {el.get('cls')} | {nt} | {el.get('storey', '-')} | "
            f"({pos}) | {_fmt_shape_brief(el)} | [{bbox}] | {_fmt_psets_brief(el.get('psets', {}))}"
        )

    if "elements_truncated_to" in data:
        lines.append(
            f"... truncated at {data['elements_truncated_to']} / {data['total_elements']} elements"
        )
    return "\n".join(lines)


def query_ifc(
    path: str | Path,
    *,
    ifc_classes: set[str] | None = None,
    storey: str | None = None,
    name_substr: str | None = None,
    max_elements: int = 150,
) -> dict[str, Any]:
    """Targeted IFC query helper for large models (filters by class, storey, name)."""
    data = dump_ifc(path, max_elements=None, class_filter=ifc_classes)
    elems = data.get("elements", [])
    if storey:
        s_low = storey.lower()
        elems = [e for e in elems if s_low in str(e.get("storey", "")).lower()]
    if name_substr:
        n_low = name_substr.lower()
        elems = [
            e for e in elems
            if n_low in str(e.get("name", "")).lower() or n_low in str(e.get("type", "")).lower()
        ]
    data["query_matched_elements"] = len(elems)
    if len(elems) > max_elements:
        data["elements_truncated_to"] = max_elements
        elems = elems[:max_elements]
    data["elements"] = elems
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compact IFC2X3/IFC4 model dumper for PLE agents.")
    parser.add_argument("ifc_file", type=Path, help="Path to input .ifc STEP model")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of compact text table")
    parser.add_argument("--pretty", action="store_true", help="Indent JSON output (with --json)")
    parser.add_argument("--max-elements", type=int, default=150, help="Cap number of element rows (default: 150; use 0 for unlimited)")
    parser.add_argument(
        "--classes",
        type=str,
        default=None,
        help="Comma-separated IFC classes to include (e.g. IfcColumn,IfcPipeSegment)",
    )
    parser.add_argument("--storey", type=str, default=None, help="Filter elements by storey name substring")
    parser.add_argument("--name", type=str, default=None, help="Filter elements by name/type substring")
    parser.add_argument(
        "--occ-bbox",
        action="store_true",
        help="Enable OpenCascade triangulation fallback for boolean-clipped/advanced B-Reps",
    )
    args = parser.parse_args(argv)

    cls_filter = (
        {c.strip() for c in args.classes.split(",") if c.strip()} if args.classes else None
    )
    cap = None if args.max_elements == 0 else args.max_elements
    if args.storey or args.name:
        data = query_ifc(
            args.ifc_file,
            ifc_classes=cls_filter,
            storey=args.storey,
            name_substr=args.name,
            max_elements=cap or 10000,
        )
    else:
        data = dump_ifc(
            args.ifc_file,
            max_elements=cap,
            class_filter=cls_filter,
            use_occ_bbox=args.occ_bbox,
        )
    if args.json:
        if args.pretty:
            print(json.dumps(data, indent=2))
        else:
            print(json.dumps(data, separators=(",", ":")))
    else:
        print(format_compact(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
