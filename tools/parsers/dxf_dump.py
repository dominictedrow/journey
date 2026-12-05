#!/usr/bin/env python3
"""Compact, deterministic DXF engineering drawing parser for the PLE Agent Harness.

Extracts header units, true modelspace extents, layer inventory, block definitions,
INSERT counts + ATTRIB takeoff groups, TEXT/MTEXT/MLEADER callouts by layer,
revision/callout/cloud highlights (with spatial bounding boxes), DIMENSION
measurements, and quantitative geometry rollups (LINE, LWPOLYLINE, CIRCLE, ARC).

CLI Usage:
    python dxf_dump.py <file.dxf> [--json] [--pretty] [--max-samples 5]

Library Usage:
    from dxf_dump import dump_dxf, format_compact
    data = dump_dxf("plan.dxf")
    print(format_compact(data))
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import ezdxf
from ezdxf import bbox as ezdxf_bbox
from ezdxf import recover as ezdxf_recover
from ezdxf.math import area as polygon_area


INSUNITS_MAP: dict[int, str] = {
    0: "Unitless",
    1: "Inches",
    2: "Feet",
    3: "Miles",
    4: "Millimeters",
    5: "Centimeters",
    6: "Meters",
    7: "Kilometers",
    8: "Microinches",
    9: "Mils",
    10: "Yards",
    11: "Angstroms",
    12: "Nanometers",
    13: "Microns",
    14: "Decimeters",
    15: "Decameters",
    16: "Hectometers",
    17: "Gigameters",
    18: "Astronomical Units",
    19: "Light Years",
    20: "Parsecs",
    21: "US Survey Feet",
}

LUNITS_MAP: dict[int, str] = {
    1: "Scientific",
    2: "Decimal",
    3: "Engineering",
    4: "Architectural",
    5: "Fractional",
}

ACI_COLOR_NAMES: dict[int, str] = {
    0: "ByBlock",
    1: "Red",
    2: "Yellow",
    3: "Green",
    4: "Cyan",
    5: "Blue",
    6: "Magenta",
    7: "White/Black",
    256: "ByLayer",
}

DIMTYPE_MAP: dict[int, str] = {
    0: "linear",
    1: "aligned",
    2: "angular",
    3: "diameter",
    4: "radius",
    5: "angular_3p",
    6: "ordinate",
}

HIGHLIGHT_RE = re.compile(
    r"(?:\bREV(?:ISION)?\b|CLOUD|DELTA|\bASI[-_\s#]*\d*|\bRFI[-_\s#]*\d*|"
    r"\bNOTE(?:S)?\b|ADDEND(?:UM)?|SUPERSEDED|\bHOLD\b|\bVERIFY\b|\bNIC\b)",
    re.IGNORECASE,
)

CLOUD_LAYER_RE = re.compile(r"(?:REV|CLOUD|DELTA|ASI|RFI|MARKUP)", re.IGNORECASE)


def _r(val: float, ndigits: int = 3) -> float:
    """Round float cleanly and normalize -0.0 to 0.0."""
    v = round(float(val), ndigits)
    return 0.0 if v == 0.0 else v


def _clean_text(raw: str) -> str:
    """Normalize whitespace while keeping single-line compactness."""
    cleaned = raw.replace("\r\n", "\n").replace("\r", "\n")
    lines = [ " ".join(line.split()) for line in cleaned.split("\n") ]
    return " | ".join(line for line in lines if line)


def _extract_entity_text(entity: Any) -> str:
    """Extract plain UTF-8 text from TEXT, MTEXT, MLEADER, or MULTILEADER."""
    dxftype = entity.dxftype()
    if dxftype in ("TEXT", "MTEXT", "ATTRIB", "ATTDEF"):
        try:
            return _clean_text(entity.plain_text())
        except Exception:
            return _clean_text(str(entity.dxf.get("text", "")))
    if dxftype in ("MLEADER", "MULTILEADER"):
        try:
            ctx = getattr(entity, "context", None)
            if ctx is not None and getattr(ctx, "mtext", None) is not None:
                raw = ctx.mtext.default_content or ""
                # Strip common MTEXT formatting escapes like \P and {\f...;...}
                raw = raw.replace("\\P", "\n").replace("\\p", "\n")
                raw = re.sub(r"\\[fFHWCQATSOoLlKk][^;]*;", "", raw)
                raw = raw.replace("{", "").replace("}", "")
                return _clean_text(raw)
        except Exception:
            return ""
    return ""


def _entity_xy(entity: Any) -> list[float] | None:
    """Best-effort 2D anchor coordinate for text/insert/geometry entities."""
    dxf = entity.dxf
    for attr in ("insert", "center", "start", "defpoint", "text_midpoint"):
        if dxf.hasattr(attr):
            pt = getattr(dxf, attr)
            return [_r(pt.x, 2), _r(pt.y, 2)]
    try:
        ctx = getattr(entity, "context", None)
        if ctx is not None and getattr(ctx, "mtext", None) is not None:
            pt = ctx.mtext.insert
            return [_r(pt.x, 2), _r(pt.y, 2)]
    except Exception:
        pass
    return None


def _lwpoly_metrics(entity: Any) -> tuple[float, float, bool, list[float] | None]:
    """Compute (length, closed_area, has_bulge, [xmin, ymin, xmax, ymax]) for LWPOLYLINE."""
    pts = list(entity.get_points("xyb"))
    n = len(pts)
    if n == 0:
        return 0.0, 0.0, False, None

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    box = [_r(min(xs), 2), _r(min(ys), 2), _r(max(xs), 2), _r(max(ys), 2)]

    closed = bool(entity.closed)
    if n >= 2 and not closed and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-6:
        closed = True

    total_len = 0.0
    has_bulge = False
    seg_count = n if closed else max(0, n - 1)
    for i in range(seg_count):
        x1, y1, bulge = pts[i]
        x2, y2, _ = pts[(i + 1) % n]
        chord = math.hypot(x2 - x1, y2 - y1)
        if abs(bulge) > 1e-7 and chord > 1e-9:
            has_bulge = True
            theta = 4.0 * math.atan(abs(bulge))
            radius = chord / (2.0 * math.sin(theta / 2.0))
            total_len += abs(radius * theta)
        else:
            total_len += chord

    poly_area_val = 0.0
    if closed and n >= 3:
        try:
            poly_area_val = abs(float(polygon_area([(p[0], p[1]) for p in pts])))
        except Exception:
            poly_area_val = 0.0

    return total_len, poly_area_val, has_bulge, box


def _bbox_update(cur: list[float] | None, box: list[float]) -> list[float]:
    if cur is None:
        return list(box)
    return [
        min(cur[0], box[0]),
        min(cur[1], box[1]),
        max(cur[2], box[2]),
        max(cur[3], box[3]),
    ]


def _header_extents(doc: Any) -> dict[str, list[float]] | None:
    try:
        extmin = doc.header.get("$EXTMIN")
        extmax = doc.header.get("$EXTMAX")
        if extmin is None or extmax is None:
            return None
        vals = [extmin.x, extmin.y, extmin.z, extmax.x, extmax.y, extmax.z]
        if any(math.isnan(v) or math.isinf(v) or abs(v) > 1e15 for v in vals):
            return None
        if extmin.x > extmax.x or extmin.y > extmax.y:
            return None
        return {
            "min": [_r(extmin.x, 3), _r(extmin.y, 3), _r(extmin.z, 3)],
            "max": [_r(extmax.x, 3), _r(extmax.y, 3), _r(extmax.z, 3)],
            "span": [
                _r(extmax.x - extmin.x, 3),
                _r(extmax.y - extmin.y, 3),
                _r(extmax.z - extmin.z, 3),
            ],
        }
    except Exception:
        return None


def dump_dxf(path: str | Path, *, max_samples: int = 5) -> dict[str, Any]:
    """Parse a DXF file into a compact, deterministic engineering summary dictionary."""
    fpath = Path(path)
    if not fpath.is_file():
        raise FileNotFoundError(f"DXF file not found: {fpath}")

    recovered = False
    try:
        doc = ezdxf.readfile(str(fpath))
    except (ezdxf.DXFStructureError, ezdxf.DXFValueError, UnicodeDecodeError):
        doc, _auditor = ezdxf_recover.readfile(str(fpath))
        recovered = True

    # 1. Header & Units
    insunits_code = int(doc.header.get("$INSUNITS", 0) or 0)
    lunits_code = int(doc.header.get("$LUNITS", 2) or 2)
    meas_raw = doc.header.get("$MEASUREMENT", None)
    if meas_raw == 0:
        meas_sys = "Imperial"
    elif meas_raw == 1:
        meas_sys = "Metric"
    else:
        meas_sys = "Unknown"

    units_info = {
        "insunits_code": insunits_code,
        "insunits": INSUNITS_MAP.get(insunits_code, f"Code_{insunits_code}"),
        "measurement_system": meas_sys,
        "lunits_code": lunits_code,
        "lunits": LUNITS_MAP.get(lunits_code, f"Code_{lunits_code}"),
    }

    # 2. Modelspace Extents
    msp = doc.modelspace()
    msp_extents: dict[str, list[float]] | None = None
    try:
        box = ezdxf_bbox.extents(msp, fast=True)
        if box.has_data:
            msp_extents = {
                "min": [_r(box.extmin.x, 3), _r(box.extmin.y, 3), _r(box.extmin.z, 3)],
                "max": [_r(box.extmax.x, 3), _r(box.extmax.y, 3), _r(box.extmax.z, 3)],
                "span": [
                    _r(box.size.x, 3),
                    _r(box.size.y, 3),
                    _r(box.size.z, 3),
                ],
            }
    except Exception:
        msp_extents = None

    hdr_extents = _header_extents(doc)

    # 3. Pre-scan block definitions for constant ATTDEFs and static symbol text
    block_defs_meta: dict[str, dict[str, Any]] = {}
    for blk in doc.blocks:
        bname = blk.name
        if blk.is_any_layout or bname.upper().startswith(("*MODEL_SPACE", "*PAPER_SPACE")):
            continue
        const_attribs: dict[str, str] = {}
        attdef_tags: list[str] = []
        static_texts: list[str] = []
        ent_count = 0
        for bent in blk:
            ent_count += 1
            btype = bent.dxftype()
            if btype == "ATTDEF":
                tag = str(bent.dxf.get("tag", "")).strip()
                val = _extract_entity_text(bent)
                if getattr(bent, "is_const", False):
                    if tag:
                        const_attribs[tag] = val
                else:
                    if tag and tag not in attdef_tags:
                        attdef_tags.append(tag)
            elif btype in ("TEXT", "MTEXT"):
                txt = _extract_entity_text(bent)
                if txt and len(static_texts) < 8 and txt not in static_texts:
                    static_texts.append(txt)
        bp = blk.block.dxf.base_point if blk.block is not None else (0.0, 0.0, 0.0)
        block_defs_meta[bname] = {
            "name": bname,
            "entity_count": ent_count,
            "base_point": [_r(bp[0], 2), _r(bp[1], 2)],
            "attdef_tags": attdef_tags,
            "const_attribs": const_attribs,
            "static_texts": static_texts,
        }

    # 4. Single-pass scan over all layouts (Modelspace + Paperspace sheets)
    layouts_summary: list[dict[str, Any]] = []
    entity_totals: Counter[str] = Counter()
    layer_entity_counts: dict[str, Counter[str]] = defaultdict(Counter)

    # Block INSERT accumulators
    block_insert_totals: Counter[str] = Counter()
    block_insert_layers: dict[str, Counter[str]] = defaultdict(Counter)
    block_insert_bbox: dict[str, list[float] | None] = defaultdict(lambda: None)
    # (block_name) -> (layer, frozen_attribs) -> {count, coords, rotations}
    block_groups: dict[str, dict[tuple[str, tuple[tuple[str, str], ...]], dict[str, Any]]] = defaultdict(dict)

    # Text/callout accumulators: layer -> (text, layout) -> {count, types, coords}
    text_groups: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
    total_text_count = 0

    # Revision highlights
    revision_highlights: list[dict[str, Any]] = []
    seen_rev_keys: set[tuple[Any, ...]] = set()

    # Dimension accumulators
    dim_groups: dict[tuple[str, str, float | None, str], dict[str, Any]] = {}
    total_dim_count = 0

    # Geometry accumulators per layer
    geom_stats: dict[str, dict[str, Any]] = defaultdict(dict)

    for layout in doc.layouts:
        lname = layout.name
        is_msp = lname.lower() == "model"
        l_count = 0

        for ent in layout:
            l_count += 1
            dxftype = ent.dxftype()
            layer = str(ent.dxf.get("layer", "0") or "0")
            entity_totals[dxftype] += 1
            layer_entity_counts[layer][dxftype] += 1

            # --- Block INSERTs & ATTRIBs ---
            if dxftype == "INSERT":
                bname = str(ent.dxf.get("name", ""))
                mcount = max(1, int(ent.dxf.get("row_count", 1) or 1))
                ccount = max(1, int(ent.dxf.get("column_count", 1) or 1))
                mult = mcount * ccount

                block_insert_totals[bname] += mult
                block_insert_layers[bname][layer] += mult

                xy = _entity_xy(ent)
                if xy is not None:
                    block_insert_bbox[bname] = _bbox_update(
                        block_insert_bbox[bname], [xy[0], xy[1], xy[0], xy[1]]
                    )

                merged_attribs: dict[str, str] = {}
                if bname in block_defs_meta:
                    merged_attribs.update(block_defs_meta[bname]["const_attribs"])
                for attrib in getattr(ent, "attribs", ()):
                    atag = str(attrib.dxf.get("tag", "")).strip()
                    aval = _extract_entity_text(attrib)
                    if atag:
                        merged_attribs[atag] = aval

                attrib_key = tuple(sorted(merged_attribs.items()))
                grp_key = (layer, attrib_key)
                grp = block_groups[bname].get(grp_key)
                if grp is None:
                    grp = {
                        "layer": layer,
                        "count": 0,
                        "attribs": merged_attribs,
                        "sample_coords": [],
                        "rotations": set(),
                    }
                    block_groups[bname][grp_key] = grp
                grp["count"] += mult
                if xy is not None and len(grp["sample_coords"]) < max_samples:
                    grp["sample_coords"].append(xy)
                rot = _r(float(ent.dxf.get("rotation", 0.0) or 0.0) % 360.0, 1)
                if len(grp["rotations"]) < 6:
                    grp["rotations"].add(rot)

                # Check if block or its attributes signal a revision/RFI/ASI/note
                attrib_blob = " ".join(f"{k}={v}" for k, v in merged_attribs.items())
                if (
                    HIGHLIGHT_RE.search(bname)
                    or CLOUD_LAYER_RE.search(layer)
                    or HIGHLIGHT_RE.search(attrib_blob)
                ):
                    rkey = ("INSERT", bname, layer, attrib_key)
                    if rkey not in seen_rev_keys:
                        seen_rev_keys.add(rkey)
                        revision_highlights.append(
                            {
                                "kind": "block_insert",
                                "layer": layer,
                                "layout": lname,
                                "block_name": bname,
                                "attribs": merged_attribs,
                                "coord": xy,
                            }
                        )

            # --- TEXT, MTEXT, MLEADER ---
            elif dxftype in ("TEXT", "MTEXT", "MLEADER", "MULTILEADER"):
                txt = _extract_entity_text(ent)
                if not txt:
                    continue
                total_text_count += 1
                xy = _entity_xy(ent)
                tkey = (txt, lname)
                tgrp = text_groups[layer].get(tkey)
                if tgrp is None:
                    is_hl = bool(HIGHLIGHT_RE.search(txt) or HIGHLIGHT_RE.search(layer))
                    tgrp = {
                        "text": txt,
                        "layout": lname,
                        "count": 0,
                        "types": set(),
                        "sample_coords": [],
                        "is_highlight": is_hl,
                    }
                    text_groups[layer][tkey] = tgrp
                tgrp["count"] += 1
                tgrp["types"].add(dxftype)
                if xy is not None and len(tgrp["sample_coords"]) < max_samples:
                    tgrp["sample_coords"].append(xy)

                if tgrp["is_highlight"]:
                    rkey = ("TEXT", layer, lname, txt)
                    if rkey not in seen_rev_keys:
                        seen_rev_keys.add(rkey)
                        revision_highlights.append(
                            {
                                "kind": "callout",
                                "layer": layer,
                                "layout": lname,
                                "dxftype": dxftype,
                                "text": txt,
                                "coord": xy,
                            }
                        )

            # --- DIMENSION ---
            elif dxftype == "DIMENSION":
                total_dim_count += 1
                raw_dtype = int(ent.dxf.get("dimtype", 0) or 0) & 7
                dtype_name = DIMTYPE_MAP.get(raw_dtype, f"type_{raw_dtype}")

                meas: float | None = None
                try:
                    mval = ent.get_measurement()
                    if mval is not None:
                        # Vec3 for ordinate/etc. vs float
                        meas = _r(float(mval), 4) if isinstance(mval, (int, float)) else None
                except Exception:
                    meas = None
                if meas is None:
                    act = ent.dxf.get("actual_measurement", None)
                    if isinstance(act, (int, float)):
                        meas = _r(float(act), 4)
                if meas is None and ent.dxf.hasattr("defpoint2") and ent.dxf.hasattr("defpoint3"):
                    p2 = ent.dxf.defpoint2
                    p3 = ent.dxf.defpoint3
                    meas = _r(math.hypot(p3.x - p2.x, p3.y - p2.y), 4)

                raw_text = _clean_text(str(ent.dxf.get("text", "") or ""))
                if raw_text in ("", "<>"):
                    resolved_text = ""
                elif "<>" in raw_text and meas is not None:
                    resolved_text = raw_text.replace("<>", f"{meas:g}")
                else:
                    resolved_text = raw_text

                dkey = (layer, dtype_name, meas, resolved_text)
                dgrp = dim_groups.get(dkey)
                if dgrp is None:
                    dgrp = {
                        "layer": layer,
                        "dimtype": dtype_name,
                        "measurement": meas,
                        "text_override": resolved_text,
                        "count": 0,
                        "sample_anchors": [],
                    }
                    dim_groups[dkey] = dgrp
                dgrp["count"] += 1
                if len(dgrp["sample_anchors"]) < max_samples:
                    anchor: dict[str, list[float]] = {}
                    for pname, key in (
                        ("defpoint2", "p1"),
                        ("defpoint3", "p2"),
                        ("defpoint", "defpoint"),
                        ("text_midpoint", "text_mid"),
                    ):
                        if ent.dxf.hasattr(pname):
                            pt = getattr(ent.dxf, pname)
                            anchor[key] = [_r(pt.x, 2), _r(pt.y, 2)]
                    if anchor:
                        dgrp["sample_anchors"].append(anchor)

            # --- GEOMETRY SUMMARY (LINE, LWPOLYLINE, POLYLINE, CIRCLE, ARC, etc.) ---
            elif dxftype == "LINE":
                s = ent.dxf.start
                e = ent.dxf.end
                seg_len = math.hypot(e.x - s.x, e.y - s.y, e.z - s.z)
                lbox = [min(s.x, e.x), min(s.y, e.y), max(s.x, e.x), max(s.y, e.y)]
                st = geom_stats[layer].get("LINE")
                if st is None:
                    st = {
                        "count": 0,
                        "total_length": 0.0,
                        "min_length": seg_len,
                        "max_length": seg_len,
                        "bbox": lbox,
                    }
                    geom_stats[layer]["LINE"] = st
                st["count"] += 1
                st["total_length"] += seg_len
                st["min_length"] = min(st["min_length"], seg_len)
                st["max_length"] = max(st["max_length"], seg_len)
                st["bbox"] = _bbox_update(st["bbox"], lbox)

            elif dxftype == "LWPOLYLINE":
                plen, parea, has_bulge, pbox = _lwpoly_metrics(ent)
                is_closed = bool(ent.closed) or parea > 0.0
                st = geom_stats[layer].get("LWPOLYLINE")
                if st is None:
                    st = {
                        "count": 0,
                        "closed_count": 0,
                        "bulge_poly_count": 0,
                        "total_length": 0.0,
                        "closed_area": 0.0,
                        "bbox": pbox,
                    }
                    geom_stats[layer]["LWPOLYLINE"] = st
                st["count"] += 1
                if is_closed:
                    st["closed_count"] += 1
                if has_bulge:
                    st["bulge_poly_count"] += 1
                st["total_length"] += plen
                st["closed_area"] += parea
                if pbox is not None:
                    st["bbox"] = _bbox_update(st["bbox"], pbox)

                # Highlight revision clouds with spatial bounding boxes
                if CLOUD_LAYER_RE.search(layer) and pbox is not None:
                    revision_highlights.append(
                        {
                            "kind": "revision_cloud",
                            "layer": layer,
                            "layout": lname,
                            "closed": is_closed,
                            "has_arc_bulges": has_bulge,
                            "area": _r(parea, 2),
                            "bbox": pbox,
                        }
                    )

            elif dxftype == "POLYLINE":
                verts = [v.dxf.location for v in ent.vertices]
                n = len(verts)
                is_closed = bool(ent.is_closed)
                plen = 0.0
                if n >= 2:
                    segs = n if is_closed else n - 1
                    for i in range(segs):
                        v1, v2 = verts[i], verts[(i + 1) % n]
                        plen += math.hypot(v2.x - v1.x, v2.y - v1.y, v2.z - v1.z)
                st = geom_stats[layer].get("POLYLINE")
                if st is None:
                    st = {"count": 0, "closed_count": 0, "total_length": 0.0}
                    geom_stats[layer]["POLYLINE"] = st
                st["count"] += 1
                if is_closed:
                    st["closed_count"] += 1
                st["total_length"] += plen

            elif dxftype == "CIRCLE":
                rad = _r(float(ent.dxf.get("radius", 0.0) or 0.0), 4)
                c = ent.dxf.center
                st = geom_stats[layer].get("CIRCLE")
                if st is None:
                    st = {"count": 0, "radii": Counter(), "sample_centers": []}
                    geom_stats[layer]["CIRCLE"] = st
                st["count"] += 1
                st["radii"][f"{rad:g}"] += 1
                if len(st["sample_centers"]) < max_samples:
                    st["sample_centers"].append([_r(c.x, 2), _r(c.y, 2)])

            elif dxftype == "ARC":
                rad = float(ent.dxf.get("radius", 0.0) or 0.0)
                sa = float(ent.dxf.get("start_angle", 0.0) or 0.0)
                ea = float(ent.dxf.get("end_angle", 0.0) or 0.0)
                sweep_deg = (ea - sa) % 360.0
                if sweep_deg == 0.0 and ea != sa:
                    sweep_deg = 360.0
                arc_len = abs(rad * math.radians(sweep_deg))
                st = geom_stats[layer].get("ARC")
                if st is None:
                    st = {"count": 0, "total_arc_length": 0.0, "radii": Counter()}
                    geom_stats[layer]["ARC"] = st
                st["count"] += 1
                st["total_arc_length"] += arc_len
                st["radii"][f"{_r(rad, 4):g}"] += 1

            elif dxftype in ("HATCH", "ELLIPSE", "SPLINE", "SOLID", "3DFACE"):
                st = geom_stats[layer].get(dxftype)
                if st is None:
                    st = {"count": 0}
                    geom_stats[layer][dxftype] = st
                st["count"] += 1

        layouts_summary.append(
            {
                "name": lname,
                "is_modelspace": is_msp,
                "entity_count": l_count,
            }
        )

    # 5. Finalize Layers Inventory
    table_layers: dict[str, Any] = {}
    for lyr in doc.layers:
        lname = lyr.dxf.name
        color = abs(int(lyr.color))
        table_layers[lname] = {
            "color": color,
            "color_name": ACI_COLOR_NAMES.get(color, f"ACI_{color}"),
            "linetype": str(lyr.dxf.get("linetype", "Continuous")),
            "is_on": bool(lyr.is_on()),
            "is_frozen": bool(lyr.is_frozen()),
            "is_locked": bool(lyr.is_locked()),
        }

    all_layer_names = set(table_layers.keys()) | set(layer_entity_counts.keys())
    layers_out: list[dict[str, Any]] = []
    for lname in all_layer_names:
        meta = table_layers.get(
            lname,
            {
                "color": 7,
                "color_name": "White/Black",
                "linetype": "Continuous",
                "is_on": True,
                "is_frozen": False,
                "is_locked": False,
            },
        )
        ecounts = layer_entity_counts.get(lname, Counter())
        tot = sum(ecounts.values())
        if tot == 0 and lname == "Defpoints":
            continue
        layers_out.append(
            {
                "name": lname,
                "entity_count": tot,
                "entity_types": dict(ecounts.most_common()),
                **meta,
                "is_revision_layer": bool(CLOUD_LAYER_RE.search(lname)),
            }
        )
    layers_out.sort(key=lambda d: (-d["entity_count"], d["name"]))

    # 6. Finalize Block Definitions & INSERT Takeoff Summaries
    defs_out: list[dict[str, Any]] = []
    for bname, bmeta in sorted(block_defs_meta.items()):
        icount = block_insert_totals.get(bname, 0)
        # Skip unreferenced internal anonymous dimension/hatch blocks (*D1, *X1, etc.)
        if bname.startswith("*") and icount == 0:
            continue
        defs_out.append({**bmeta, "insert_count": icount})
    defs_out.sort(key=lambda d: (-d["insert_count"], d["name"]))

    inserts_out: list[dict[str, Any]] = []
    for bname, tot_cnt in sorted(block_insert_totals.items(), key=lambda kv: (-kv[1], kv[0])):
        grps_raw = block_groups.get(bname, {})
        grps_list = []
        for grp in sorted(
            grps_raw.values(),
            key=lambda g: (-g["count"], g["layer"], json.dumps(g["attribs"], sort_keys=True)),
        ):
            grps_list.append(
                {
                    "layer": grp["layer"],
                    "count": grp["count"],
                    "attribs": grp["attribs"],
                    "sample_coords": grp["sample_coords"],
                    "rotations_deg": sorted(grp["rotations"]),
                }
            )
        ibbox = block_insert_bbox.get(bname)
        inserts_out.append(
            {
                "block_name": bname,
                "total_count": tot_cnt,
                "layers": dict(block_insert_layers[bname].most_common()),
                "bbox": (
                    {"min": [ibbox[0], ibbox[1]], "max": [ibbox[2], ibbox[3]]}
                    if ibbox is not None
                    else None
                ),
                "attribute_groups": grps_list,
            }
        )

    # 7. Finalize Text Callouts by Layer
    callouts_by_layer: dict[str, list[dict[str, Any]]] = {}
    for layer in sorted(text_groups.keys()):
        items = []
        for tgrp in sorted(
            text_groups[layer].values(),
            key=lambda g: (not g["is_highlight"], -g["count"], g["text"]),
        ):
            items.append(
                {
                    "text": tgrp["text"],
                    "count": tgrp["count"],
                    "types": sorted(tgrp["types"]),
                    "layout": tgrp["layout"],
                    "sample_coords": tgrp["sample_coords"],
                    "is_highlight": tgrp["is_highlight"],
                }
            )
        callouts_by_layer[layer] = items

    # 8. Finalize Dimensions
    dims_out = sorted(
        dim_groups.values(),
        key=lambda d: (d["layer"], d["dimtype"], d["measurement"] or 0.0),
    )

    # 9. Finalize Quantitative Geometry Summary
    geom_out: dict[str, dict[str, Any]] = {}
    for layer in sorted(geom_stats.keys()):
        lgeom: dict[str, Any] = {}
        for gtype, st in sorted(geom_stats[layer].items()):
            if gtype == "LINE":
                lgeom[gtype] = {
                    "count": st["count"],
                    "total_length": _r(st["total_length"], 2),
                    "min_length": _r(st["min_length"], 2),
                    "max_length": _r(st["max_length"], 2),
                    "bbox": [_r(v, 2) for v in st["bbox"]],
                }
            elif gtype == "LWPOLYLINE":
                lgeom[gtype] = {
                    "count": st["count"],
                    "closed_count": st["closed_count"],
                    "bulge_poly_count": st["bulge_poly_count"],
                    "total_length": _r(st["total_length"], 2),
                    "closed_area": _r(st["closed_area"], 2),
                    "bbox": [_r(v, 2) for v in st["bbox"]] if st["bbox"] else None,
                }
            elif gtype == "POLYLINE":
                lgeom[gtype] = {
                    "count": st["count"],
                    "closed_count": st["closed_count"],
                    "total_length": _r(st["total_length"], 2),
                }
            elif gtype == "CIRCLE":
                lgeom[gtype] = {
                    "count": st["count"],
                    "radii": dict(st["radii"].most_common(10)),
                    "sample_centers": st["sample_centers"],
                }
            elif gtype == "ARC":
                lgeom[gtype] = {
                    "count": st["count"],
                    "total_arc_length": _r(st["total_arc_length"], 2),
                    "radii": dict(st["radii"].most_common(10)),
                }
            else:
                lgeom[gtype] = dict(st)
        geom_out[layer] = lgeom

    return {
        "file": {
            "name": fpath.name,
            "path": str(fpath.resolve()),
            "size_bytes": fpath.stat().st_size,
            "dxf_version": str(doc.dxfversion),
            "acad_release": str(getattr(doc, "acad_release", doc.dxfversion)),
            "recovered": recovered,
        },
        "units": units_info,
        "extents": {
            "modelspace": msp_extents,
            "header": hdr_extents,
        },
        "layouts": layouts_summary,
        "entity_totals": {
            "total": sum(entity_totals.values()),
            "by_type": dict(entity_totals.most_common()),
        },
        "layers": layers_out,
        "blocks": {
            "definitions": defs_out,
            "inserts": inserts_out,
        },
        "text_callouts": {
            "total_count": total_text_count,
            "by_layer": callouts_by_layer,
        },
        "revision_highlights": revision_highlights,
        "dimensions": {
            "total_count": total_dim_count,
            "items": dims_out,
        },
        "geometry_summary": {
            "by_layer": geom_out,
        },
    }


def format_compact(data: dict[str, Any]) -> str:
    """Format parsed DXF dictionary into a token-dense, LLM-friendly engineering brief."""
    lines: list[str] = []
    f = data["file"]
    u = data["units"]
    ext = data["extents"]["modelspace"] or data["extents"]["header"]

    lines.append(
        f"# DXF SUMMARY: {f['name']} ({f['size_bytes'] / 1024:.1f} KiB, {f['acad_release']}"
        f"{', RECOVERED' if f['recovered'] else ''})"
    )
    lines.append(
        f"UNITS: $INSUNITS={u['insunits_code']} ({u['insunits']}) | "
        f"System={u['measurement_system']} | Format={u['lunits']}"
    )
    if ext:
        mn, mx, sp = ext["min"], ext["max"], ext["span"]
        lines.append(
            f"EXTENTS: min=({mn[0]:g}, {mn[1]:g}, {mn[2]:g}) "
            f"max=({mx[0]:g}, {mx[1]:g}, {mx[2]:g}) "
            f"span=({sp[0]:g} x {sp[1]:g} x {sp[2]:g} {u['insunits']})"
        )
    layout_bits = [f"{ly['name']}:{ly['entity_count']}" for ly in data["layouts"] if ly["entity_count"] > 0]
    etot = data["entity_totals"]
    type_bits = ", ".join(f"{k}:{v}" for k, v in etot["by_type"].items())
    lines.append(f"LAYOUTS: {', '.join(layout_bits)} | ENTITIES ({etot['total']}): {type_bits}")

    # Revision Clouds & Revision Block Highlights (spatial clouds + delta tags;
    # highlighted text callouts are flagged inline under TEXT & MTEXT CALLOUTS to avoid duplication)
    revs = [r for r in data.get("revision_highlights", []) if r["kind"] in ("revision_cloud", "block_insert")]
    hl_callout_count = sum(1 for r in data.get("revision_highlights", []) if r["kind"] == "callout")
    if revs:
        lines.append(
            f"\n## REVISION CLOUDS & DELTA TAGS ({len(revs)}; +{hl_callout_count} flagged text callouts below)"
        )
        for r in revs:
            kind = r["kind"]
            if kind == "revision_cloud":
                bx = r["bbox"]
                lines.append(
                    f"- [CLOUD] layer={r['layer']} bbox=({bx[0]:g},{bx[1]:g})..({bx[2]:g},{bx[3]:g}) "
                    f"area={r['area']:g}"
                )
            elif kind == "block_insert":
                astr = ", ".join(f"{k}={v}" for k, v in r["attribs"].items())
                c = r["coord"]
                cstr = f"@({c[0]:g},{c[1]:g})" if c else ""
                lines.append(f"- [BLOCK {r['block_name']}] layer={r['layer']} {cstr} {{{astr}}}")

    # Layers
    lines.append(f"\n## LAYERS ({len(data['layers'])})")
    for lyr in data["layers"]:
        flags = []
        if not lyr["is_on"]:
            flags.append("OFF")
        if lyr["is_frozen"]:
            flags.append("FROZEN")
        if lyr["is_revision_layer"]:
            flags.append("REV")
        fstr = f" [{'/'.join(flags)}]" if flags else ""
        tstr = ", ".join(f"{k}:{v}" for k, v in lyr["entity_types"].items())
        lines.append(
            f"- {lyr['name']}: {lyr['entity_count']} ents ({tstr}) | "
            f"color={lyr['color_name']} ltype={lyr['linetype']}{fstr}"
        )

    # Block Inserts & Attribute Takeoffs
    inserts = data["blocks"]["inserts"]
    if inserts:
        lines.append(f"\n## BLOCK TAKEOFF & ATTRIBUTES ({len(inserts)} block types)")
        def_lookup = {d["name"]: d for d in data["blocks"]["definitions"]}
        for ins in inserts:
            bname = ins["block_name"]
            bdef = def_lookup.get(bname, {})
            stxt = f" sym_text={bdef['static_texts']}" if bdef.get("static_texts") else ""
            lines.append(f"- {bname}: total={ins['total_count']} layers={ins['layers']}{stxt}")
            for grp in ins["attribute_groups"]:
                astr = ", ".join(f"{k}={v}" for k, v in grp["attribs"].items()) or "no-attribs"
                coords = ", ".join(f"({c[0]:g},{c[1]:g})" for c in grp["sample_coords"][:3])
                more = f" (+{grp['count'] - len(grp['sample_coords'][:3])} more)" if grp["count"] > 3 else ""
                lines.append(f"  * x{grp['count']} [{grp['layer']}] {{{astr}}} @ {coords}{more}")

    # Dimensions
    dims = data["dimensions"]["items"]
    if dims:
        lines.append(f"\n## DIMENSIONS ({data['dimensions']['total_count']})")
        for d in dims:
            mstr = f"{d['measurement']:g}" if d["measurement"] is not None else "N/A"
            ostr = f' "{d["text_override"]}"' if d["text_override"] else ""
            anch = ""
            if d["sample_anchors"]:
                a0 = d["sample_anchors"][0]
                if "p1" in a0 and "p2" in a0:
                    anch = f" ({a0['p1'][0]:g},{a0['p1'][1]:g})->({a0['p2'][0]:g},{a0['p2'][1]:g})"
                elif "defpoint" in a0:
                    anch = f" @({a0['defpoint'][0]:g},{a0['defpoint'][1]:g})"
            lines.append(f"- [{d['layer']}] {d['dimtype']}={mstr}{ostr} (x{d['count']}){anch}")

    # Text Callouts by Layer
    t_layers = data["text_callouts"]["by_layer"]
    if t_layers:
        lines.append(f"\n## TEXT & MTEXT CALLOUTS ({data['text_callouts']['total_count']})")
        for layer, items in t_layers.items():
            lines.append(f"- Layer {layer} ({sum(i['count'] for i in items)}):")
            for it in items:
                c0 = f"@({it['sample_coords'][0][0]:g},{it['sample_coords'][0][1]:g})" if it["sample_coords"] else ""
                cnt = f" x{it['count']}" if it["count"] > 1 else ""
                hl = " [★ REV/NOTE]" if it["is_highlight"] else ""
                lines.append(f"  * {hl + ' ' if hl else ''}{it['text']}{cnt} {c0}".rstrip())

    # Geometry Rollup
    geom = data["geometry_summary"]["by_layer"]
    if geom:
        lines.append("\n## GEOMETRY ROLLUP BY LAYER")
        for layer, gdict in geom.items():
            parts = []
            if "LINE" in gdict:
                st = gdict["LINE"]
                parts.append(
                    f"LINE x{st['count']} len={st['total_length']:g} "
                    f"(min={st['min_length']:g}, max={st['max_length']:g})"
                )
            if "LWPOLYLINE" in gdict:
                st = gdict["LWPOLYLINE"]
                area_bit = f" area={st['closed_area']:g}" if st["closed_count"] else ""
                parts.append(
                    f"LWPOLY x{st['count']} (closed={st['closed_count']}) len={st['total_length']:g}{area_bit}"
                )
            if "POLYLINE" in gdict:
                st = gdict["POLYLINE"]
                parts.append(f"POLY x{st['count']} len={st['total_length']:g}")
            if "CIRCLE" in gdict:
                st = gdict["CIRCLE"]
                rstr = ",".join(f"R{r}:{c}" for r, c in st["radii"].items())
                parts.append(f"CIRCLE x{st['count']} ({rstr})")
            if "ARC" in gdict:
                st = gdict["ARC"]
                parts.append(f"ARC x{st['count']} len={st['total_arc_length']:g}")
            for extra in ("HATCH", "ELLIPSE", "SPLINE", "SOLID", "3DFACE"):
                if extra in gdict:
                    parts.append(f"{extra} x{gdict[extra]['count']}")
            lines.append(f"- {layer}: {' | '.join(parts)}")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract a compact engineering summary or JSON dump from a DXF drawing."
    )
    parser.add_argument("dxf_path", type=Path, help="Path to input .dxf file")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output compact JSON instead of human/LLM compact text brief",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON with 2-space indentation (implies --json)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=5,
        help="Maximum sample coordinates per grouped entity/attribute set (default: 5)",
    )
    args = parser.parse_args(argv)

    data = dump_dxf(args.dxf_path, max_samples=args.max_samples)
    if args.json or args.pretty:
        if args.pretty:
            print(json.dumps(data, indent=2))
        else:
            print(json.dumps(data, separators=(",", ":")))
    else:
        print(format_compact(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
