"""JSON snapshot of the inference network (polled by the /compute shell's INF tab)."""

from __future__ import annotations

import json
import math
import time
from typing import Optional

from slashcompute.inference.config import GIB, InferenceSettings
from slashcompute.inference.coordinator import nodes, planner, registry


def _named(text: Optional[str], names: dict[str, str]) -> Optional[str]:
    for node_id, name in names.items():
        text = text.replace(node_id, name) if text else text
    return text


def _min_memory_gb(row, s: InferenceSettings) -> Optional[int]:
    """Whole GiB a Mac must lend to run the model alone at the default context (the LLMs tab
    says so before a chat fails for lack of memory)."""
    if row is None or row["status"] not in ("ready", "disabled") or not row["layout_json"]:
        return None
    try:
        need = planner.single_node_bytes(registry.model_layout(row), s)
    except (ValueError, KeyError, TypeError):
        return None
    return math.ceil(planner.commit_for(need, s) / GIB)


def _mac(row) -> tuple:
    """Node rows that are one Mac (it joined again under a new id): names are hostnames, not unique."""
    return row["name"], row["chip"], row["total_mem_bytes"]


def revision(row, upload) -> Optional[str]:
    """Which copy of a model the pool knows by its name: the hash of the one uploaded (None for a model only
    Macs reported, by name). Another model uploaded under the same name changes it."""
    return (row["sha256"] if row is not None else None) or (upload["sha256"] if upload is not None else None)


def _load(states: set[str]) -> Optional[str]:
    """A model's pipelines in one word: loaded (one serves), loading, unloading (only draining ones left)."""
    if "active" in states:
        return "loaded"
    if states & {"planned", "starting", "loading"}:
        return "loading"
    return "unloading" if "draining" in states else None


def snapshot(conn, s: InferenceSettings, removals: Optional[dict] = None,
             upload_errors: Optional[dict] = None, pool_id: Optional[str] = None) -> dict:
    """``removals``: the service's per-Mac removal state (model -> node id -> {removing, error, kept,
    kept_folder}); ``upload_errors``: removed model -> why its uploaded copy could not be deleted;
    ``pool_id``: this pool's identity, which the LLMs tab names back with a change (with a model's
    ``status`` and ``sha256``, see InferenceService.check_seen)."""
    now = time.time()
    removals, upload_errors = removals or {}, upload_errors or {}
    node_rows = conn.execute("SELECT * FROM nodes ORDER BY created_at").fetchall()
    names = {r["id"]: r["name"] for r in node_rows}

    pipes = conn.execute(
        "SELECT p.*, (SELECT COUNT(*) FROM json_each(m.layout_json, '$.layers')) AS n_layers FROM pipelines p "
        "JOIN models m ON m.id = p.model_id "
        "WHERE p.state NOT IN ('stopped', 'broken') OR p.stopped_at > ? ORDER BY p.created_at DESC LIMIT 12",
        (now - 120,)).fetchall()
    pipelines = []
    for p in pipes:
        members = conn.execute("SELECT * FROM pipeline_members WHERE pipeline_id=? ORDER BY position",
                               (p["id"],)).fetchall()
        pipelines.append({
            "id": p["id"], "model": p["model_id"], "state": p["state"], "ctx": p["ctx"],
            "n_layers": p["n_layers"], "est_tok_s": p["est_tok_s"], "live_tok_s": p["live_tok_s"],
            "explanation": _named(p["explanation"], names), "broken_reason": _named(p["broken_reason"], names),
            "tensor_split": json.loads(p["tensor_split"] or "[]"), "load_seconds": p["load_seconds"],
            "members": [{"node": names.get(m["node_id"], m["node_id"]), "node_id": m["node_id"], "role": m["role"],
                         "layer_start": m["layer_start"], "layer_end": m["layer_end"], "share": float(m["share"]),
                         "endpoint": m["endpoint"],
                         "memory_gb": round((m["full_bytes"] + m["kv_bytes"]) / 1e9, 1)} for m in members],
        })

    reserved = nodes.reserved_bytes(conn)
    online_macs = {_mac(r) for r in node_rows if nodes.is_online(r, s, now)}
    node_list = [{
        "id": r["id"], "name": r["name"], "chip": r["chip"],
        "online": nodes.is_online(r, s, now), "available": bool(r["available"]), "draining": bool(r["draining"]),
        "committed_gb": round((r["committed_bytes"] or 0) / GIB, 1),
        "in_use_gb": round(reserved.get(r["id"], 0) / 1e9, 1),
        "gen_score": r["gen_score"], "prompt_score": r["prompt_score"], "can_head": bool(r["can_head"]),
        "models_on_disk": json.loads(r["gguf_files_json"] or "[]"),
        "downloads": json.loads(r["downloads_json"] or "{}"),
        "reliability": r["reliability"], "build": r["llama_build"],
    } for r in node_rows]

    lat = nodes.latency_matrix(conn)
    ids = [r["id"] for r in node_rows]
    matrix = [[None if a == b else lat.get((a, b), lat.get((b, a))) for b in ids] for a in ids]

    jobs = [{
        "id": j["id"], "model": j["model_id"], "pipeline": j["pipeline_id"], "state": j["state"],
        "attempt": j["attempt"], "prompt_n": j["prompt_n"], "predicted_n": j["predicted_n"], "flops": j["flops"],
        "gen_weight": j["gen_weight"], "tok_s": j["tok_s"], "error": _named(j["error"], names),
    } for j in conn.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT 30").fetchall()]

    uploads = {r["name"]: r for r in conn.execute("SELECT * FROM model_files").fetchall()}
    model_ids = sorted({r["id"] for r in conn.execute("SELECT id FROM models")} | set(uploads))
    states: dict[str, set[str]] = {}
    for p in conn.execute(f"SELECT model_id, state FROM pipelines WHERE state IN "
                          f"({','.join('?' * len(nodes.LIVE_STATES))})", nodes.LIVE_STATES):
        states.setdefault(p["model_id"], set()).add(p["state"])
    models = []
    for mid in model_ids:
        row = registry.model_row(conn, mid)
        heads = [r["name"] for r in registry.holders(conn, s, mid, now)]
        downloading = {n["name"]: n["downloads"][mid] for n in node_list if mid in n["downloads"]}
        up = uploads.get(mid)
        load = _load(states.get(mid, set()))
        held_by = []
        for n, r in zip(node_list, node_rows):
            if mid in n["models_on_disk"]:
                rm = removals.get(mid, {}).get(n["id"]) or {}
                held_by.append({"name": n["name"], "online": n["online"], "removing": bool(rm.get("removing")),
                                "error": rm.get("error"), "kept": bool(rm.get("kept")),
                                "kept_folder": rm.get("kept_folder"),
                                # an old row of a Mac that is online under a new node id: not an offline Mac
                                "superseded": not n["online"] and _mac(r) in online_macs})
        removed = row is not None and row["status"] == "removed"
        if removed and not held_by and not load and up is None:
            continue   # gone everywhere: nothing left to show or do (an uploaded copy left is shown)
        models.append({
            "id": mid, "status": row["status"] if row else "pending",
            "status_reason": row["status_reason"] if row else None,
            "size_gb": round(((row["size_bytes"] if row else None) or (up["size"] if up else 0)) / 1e9, 2),
            "arch": row["arch"] if row else None, "uploaded": up is not None, "sha256": revision(row, up),
            "heads": heads, "downloading": downloading, "servable": bool(row and row["status"] == "ready" and heads),
            "min_memory_gb": _min_memory_gb(row, s),
            "load": load, "held_by": held_by, "restorable": bool(row and row["layout_json"]),
            # why the uploaded copy of a removed model is still there (None: it went, or not known any more)
            "upload_error": upload_errors.get(mid) if removed and up is not None else None,
        })

    return {
        "now": now, "pool_id": pool_id, "transport": s.TRANSPORT, "pinned_build": s.PINNED_LLAMA_BUILD,
        "uploads_enabled": bool(s.MODELS_DIR), "model_controls": True,
        "pipelines": pipelines, "nodes": node_list,
        "latency": {"nodes": [names[i] for i in ids], "matrix": matrix},
        "jobs": jobs, "models": models,
    }
