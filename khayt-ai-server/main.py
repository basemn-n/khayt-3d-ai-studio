from __future__ import annotations

import base64
import asyncio
from contextlib import asynccontextmanager
import io
import hashlib
import json
import logging
import math
import os
import re
import secrets
import time
from collections import deque
from typing import Any

import httpx

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Header, Query
from fastapi.responses import Response
import pyembroidery
from fastapi.middleware.cors import CORSMiddleware
from openai import AuthenticationError, OpenAI, RateLimitError
from pydantic import BaseModel, Field
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("khayt-ai")

APP_NAME = "khayt-ai"
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1")
TRANSCRIBE_MODEL = os.getenv("OPENAI_TRANSCRIBE_MODEL", "gpt-4o-mini-transcribe")
AI_PROVIDER = os.getenv("AI_PROVIDER", "cloudflare").strip().lower()
CF_TEXT_MODEL = os.getenv("CLOUDFLARE_TEXT_MODEL", "@cf/meta/llama-3.3-70b-instruct-fp8-fast")
CF_VISION_MODEL = os.getenv("CLOUDFLARE_VISION_MODEL", "@cf/meta/llama-3.2-11b-vision-instruct")
CF_AUDIO_MODEL = os.getenv("CLOUDFLARE_AUDIO_MODEL", "@cf/openai/whisper")
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_AUDIO_BYTES = 25 * 1024 * 1024
_IMAGE_DESCRIPTION_CACHE: dict[str, tuple[float, str]] = {}
_IMAGE_DESCRIPTION_LOCK = asyncio.Lock()
ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp"}
ALLOWED_AUDIO_TYPES = {
    "audio/webm", "audio/ogg", "audio/wav", "audio/mpeg",
    "audio/mp4", "audio/x-m4a", "audio/mp3",
}

mcp = FastMCP(
    "Khayt 3D Studio",
    instructions=(
        "Control only the user's currently paired Khayt 3D browser tab. "
        "Every tool requires the pairing code displayed by the studio. "
        "Never guess a pairing code. Ask before consequential changes. "
        "Use khayt_status first, then the narrowest action tool. "
        "Step numbers are 1 through 10."
    ),
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(
        allowed_hosts=["khayt-ai.onrender.com", "khayt-ai.onrender.com:*"],
        allowed_origins=["https://chatgpt.com", "https://chat.openai.com"],
    ),
)

@asynccontextmanager
async def app_lifespan(_app):
    async with mcp.session_manager.run():
        yield

app = FastAPI(
    title="Khayt 3D AI API",
    description="AI design assistant and scoped MCP control server for Khayt 3D.",
    version="1.1.0",
    lifespan=app_lifespan,
)

# The studio UI is hosted on a separate Render origin. Always allow it,
# even when CORS_ORIGINS is customized for ChatGPT/MCP clients.
studio_origin = "https://khayt-3d-ai-studio.onrender.com"
# Default to the actual studio origin instead of opening every API route to
# arbitrary browser origins. Explicit "*" remains available for deliberate deployments.
configured_origins = [
    item.strip()
    for item in os.getenv("CORS_ORIGINS", studio_origin).split(",")
    if item.strip()
]
origins = ["*"] if "*" in configured_origins else list(dict.fromkeys(configured_origins + [studio_origin]))
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or [studio_origin],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["Mcp-Session-Id", "Mcp-Protocol-Version"],
)


def get_client() -> OpenAI:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise HTTPException(
            status_code=503,
            detail="مفتاح OPENAI_API_KEY غير مضبوط في إعدادات خادم Render.",
        )
    return OpenAI(api_key=key, timeout=120.0, max_retries=2)

def cloudflare_credentials() -> tuple[str, str]:
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    if not account_id or not token:
        raise HTTPException(status_code=503, detail="أكمل إعداد Cloudflare AI بإضافة CLOUDFLARE_ACCOUNT_ID وCLOUDFLARE_API_TOKEN في Render.")
    return account_id, token


async def cloudflare_run(model: str, payload: dict[str, Any]) -> dict[str, Any]:
    account_id, token = cloudflare_credentials()
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    try:
        async with httpx.AsyncClient(timeout=150.0) as session:
            response = await session.post(url, headers={"Authorization": f"Bearer {token}"}, json=payload)
        if response.status_code == 429:
            raise HTTPException(status_code=429, detail="وصلت إلى الحصة المجانية اليومية لـ Cloudflare AI. انتظر إعادة ضبط الحصة اليومية ثم أعد المحاولة.")
        if response.status_code in (401, 403):
            logger.warning("Cloudflare AI rejected credentials or model access.")
            raise HTTPException(status_code=503, detail="تعذر التحقق من صلاحيات Cloudflare AI. راجع Account ID وصلاحية Workers AI في المفتاح.")
        response.raise_for_status()
        data = response.json()
        if not data.get("success", True):
            raise HTTPException(status_code=502, detail="أعادت خدمة Cloudflare AI خطأ أثناء معالجة الطلب.")
        result = data.get("result")
        # Some Workers AI inference responses expose task fields at the envelope
        # level; do not discard them when the nested result is empty.
        if isinstance(result, dict) and result:
            return result
        if isinstance(data, dict) and any(key in data for key in ("objects", "points", "answer", "caption")):
            logger.info("Cloudflare AI returned task fields at envelope level: %s", sorted(k for k in data.keys() if k != "result"))
            return data
        logger.warning(
            "Cloudflare AI returned an empty task result: model=%s envelope_keys=%s success=%s result_type=%s result_keys=%s errors=%s messages=%s",
            model,
            sorted(data.keys()) if isinstance(data, dict) else type(data).__name__,
            data.get("success") if isinstance(data, dict) else None,
            type(result).__name__,
            sorted(result.keys()) if isinstance(result, dict) else [],
            json.dumps(data.get("errors"), ensure_ascii=False)[:1200] if isinstance(data, dict) else None,
            json.dumps(data.get("messages"), ensure_ascii=False)[:1200] if isinstance(data, dict) else None,
        )
        return result if isinstance(result, dict) else {"response": result}
    except HTTPException:
        raise
    except httpx.HTTPError as exc:
        logger.warning("Cloudflare AI request failed: %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="تعذر الاتصال بخدمة Cloudflare AI. حاول مرة أخرى.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="أعادت Cloudflare استجابة غير مفهومة.") from exc


async def cloudflare_run_multipart(model: str, data: dict[str, str], files: dict[str, tuple[str, bytes, str]]) -> dict[str, Any]:
    account_id, token = cloudflare_credentials()
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
    try:
        async with httpx.AsyncClient(timeout=180.0) as session:
            response = await session.post(url, headers={"Authorization": f"Bearer {token}"}, data=data, files=files)
        if response.status_code == 429:
            raise HTTPException(status_code=429, detail="وصلت إلى الحصة المجانية اليومية لـ Cloudflare AI. انتظر إعادة ضبط الحصة اليومية ثم أعد المحاولة.")
        if response.status_code in (401, 403):
            logger.warning("Cloudflare image model rejected credentials or model access.")
            raise HTTPException(status_code=503, detail="حساب Cloudflare لم يمنح الخادم صلاحية استخدام نموذج توليد الصور FLUX.2 Klein 4B.")
        if response.status_code >= 400:
            logger.warning("Cloudflare image generation returned HTTP %s: %s", response.status_code, response.text[:500])
            raise HTTPException(status_code=502, detail="فشل نموذج الصور في إنشاء النقشة. تحقق من إتاحة النموذج في حساب Cloudflare ثم أعد المحاولة.")
        payload = response.json()
        if not payload.get("success", True):
            raise HTTPException(status_code=502, detail="أعاد نموذج الصور استجابة غير ناجحة.")
        result = payload.get("result")
        return result if isinstance(result, dict) else {}
    except HTTPException:
        raise
    except httpx.HTTPError as exc:
        logger.warning("Cloudflare image generation request failed: %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="انقطع الاتصال بنموذج توليد الصور. حاول مرة أخرى.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="أعاد نموذج الصور استجابة غير مفهومة.") from exc



class Point(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    curve: bool = False


class EmbroideryObject(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    type: str
    points: list[Point] = Field(min_length=2, max_length=256)
    closed: bool = False
    color: str = Field(pattern=r"^#[0-9A-Fa-f]{6}$")
    fill: str = "tatami"
    spacing: float = Field(default=0.45, ge=0.2, le=1.2)
    stitch_length: float = Field(default=3.2, ge=0.5, le=7)
    max_stitch_length: float = Field(default=7, ge=1, le=12)
    angle: float = Field(default=0, ge=-180, le=180)
    satin_width: float = Field(default=3, ge=0.5, le=12)


class DSTStitch(BaseModel):
    x: float = Field(default=0, ge=0, le=1200)
    y: float = Field(default=0, ge=0, le=1200)
    jump: bool = False
    command: str | None = None
    color: str | None = Field(default=None, pattern=r"^#[0-9A-Fa-f]{6}$")


class DSTExportRequest(BaseModel):
    name: str = Field(default="Khayt Design", min_length=1, max_length=80)
    width_mm: float = Field(gt=0, le=1200)
    height_mm: float = Field(gt=0, le=1200)
    initial_color: str = Field(default="#176447", pattern=r"^#[0-9A-Fa-f]{6}$")
    stitches: list[DSTStitch] = Field(min_length=2, max_length=150000)


ALLOWED_TYPES = {"tatami", "satin", "run", "triple", "backstitch"}




def parse_model_json(raw: str) -> dict[str, Any] | None:
    """Parse model JSON, including JSON wrapped in common provider response envelopes."""
    if not raw:
        return None

    decoder = json.JSONDecoder()
    pending: list[str] = [raw.strip()]
    seen: set[str] = set()

    while pending:
        text = pending.pop(0).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        cleaned = text.replace("```json", "").replace("```", "").strip()

        try:
            value = json.loads(cleaned)
            if isinstance(value, dict):
                # Some inference gateways wrap the model's actual JSON in a string field.
                if isinstance(value.get("objects"), list) and value["objects"]:
                    return value
                for key in ("response", "text", "output", "content", "generated_text"):
                    nested = value.get(key)
                    if isinstance(nested, str):
                        pending.append(nested)
                    elif isinstance(nested, dict):
                        pending.append(json.dumps(nested, ensure_ascii=False))
                if isinstance(value.get("choices"), list):
                    pending.append(json.dumps(value["choices"], ensure_ascii=False))
                # Keep a structurally valid object as a last resort.
                if not pending:
                    return value
            elif isinstance(value, str):
                pending.append(value)
        except (json.JSONDecodeError, TypeError):
            pass

        # Scan for embedded JSON objects, including responses prefixed by model tokens.
        for index, char in enumerate(cleaned):
            if char != "{":
                continue
            try:
                value, _end = decoder.raw_decode(cleaned[index:])
                if isinstance(value, dict):
                    if isinstance(value.get("objects"), list) and value["objects"]:
                        return value
                    for key in ("response", "text", "output", "content", "generated_text"):
                        nested = value.get(key)
                        if isinstance(nested, str):
                            pending.append(nested)
                break
            except json.JSONDecodeError:
                continue

    return None

def extract_model_text(result: dict[str, Any]) -> str:
    """Extract generated text from Cloudflare's response, including nested gateway envelopes."""
    preferred = ("response", "text", "output", "generated_text", "content", "choices", "message", "tool_calls", "function", "arguments", "input", "parameters")

    def walk(value: Any, depth: int = 0) -> str:
        if depth > 8 or value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, list):
            for item in value:
                found = walk(item, depth + 1)
                if found:
                    return found
            return ""
        if isinstance(value, dict):
            if isinstance(value.get("objects"), list) and value["objects"]:
                return json.dumps(value, ensure_ascii=False)
            for key in preferred:
                if key in value:
                    found = walk(value[key], depth + 1)
                    if found:
                        return found
            # Some providers return a nested result object under an undocumented key.
            for nested in value.values():
                if isinstance(nested, (dict, list)):
                    found = walk(nested, depth + 1)
                    if found:
                        return found
        return ""

    return walk(result)


def polygon_has_self_intersection(points: list[dict[str, Any]]) -> bool:
    def orient(a: dict[str, Any], b: dict[str, Any], c: dict[str, Any]) -> float:
        return (b["x"] - a["x"]) * (c["y"] - a["y"]) - (b["y"] - a["y"]) * (c["x"] - a["x"])

    count = len(points)
    for i in range(count):
        a, b = points[i], points[(i + 1) % count]
        for j in range(i + 1, count):
            if j == i or j == (i + 1) % count or (j + 1) % count == i:
                continue
            c, d = points[j], points[(j + 1) % count]
            o1, o2 = orient(a, b, c), orient(a, b, d)
            o3, o4 = orient(c, d, a), orient(c, d, b)
            if o1 * o2 < -1e-10 and o3 * o4 < -1e-10:
                return True
    return False


def normalize_design(payload: dict[str, Any], width: float, height: float, min_objects: int = 3) -> dict[str, Any]:
    raw_objects = payload.get("objects")
    raw_count = len(raw_objects) if isinstance(raw_objects, list) else -1
    if not isinstance(raw_objects, list) or not min_objects <= raw_count <= 250:
        logger.error(
            "Geometry normalization rejected object list: min_objects=%s raw_type=%s raw_count=%s keys=%s",
            min_objects, type(raw_objects).__name__, raw_count,
            list(payload.keys()) if isinstance(payload, dict) else type(payload).__name__,
        )
        raise HTTPException(
            status_code=502,
            detail=f"فشل فحص المسارات قبل التطريز: عدد الكائنات المستخرجة فعلياً {raw_count} (المطلوب {min_objects} إلى 250). لم يتم تعديل التصميم.",
        )

    objects: list[dict[str, Any]] = []
    geometry_fingerprints: set[tuple[tuple[float, float], ...]] = set()
    for index, raw in enumerate(raw_objects, start=1):
        if not isinstance(raw, dict):
            raise HTTPException(status_code=502, detail=f"الكائن {index} ليس بنية هندسية صحيحة.")
        kind = str(raw.get("type", ""))
        if kind not in ALLOWED_TYPES:
            raise HTTPException(status_code=502, detail=f"نوع غرزة غير مدعوم في الكائن {index}: {kind}. لم يتم تغيير النوع تلقائياً.")

        points = raw.get("points", [])
        if not isinstance(points, list) or not 4 <= len(points) <= 256:
            raise HTTPException(status_code=502, detail=f"عدد نقاط الكائن {index} يجب أن يكون بين 4 و40.")
        clean_points = []
        for point in points:
            if not isinstance(point, dict):
                raise HTTPException(status_code=502, detail=f"نقطة غير صالحة في الكائن {index}.")
            try:
                x = float(point["x"])
                y = float(point["y"])
            except (KeyError, TypeError, ValueError):
                raise HTTPException(status_code=502, detail=f"إحداثيات غير رقمية في الكائن {index}.")
            if not math.isfinite(x) or not math.isfinite(y) or not 0 <= x <= 1 or not 0 <= y <= 1:
                raise HTTPException(status_code=502, detail=f"إحداثيات الكائن {index} خارج النطاق 0 إلى 1.")
            clean_points.append({
                "x": round(x, 5),
                "y": round(y, 5),
                "curve": bool(point.get("curve", False)),
            })

        if not isinstance(raw.get("closed"), bool):
            raise HTTPException(status_code=502, detail=f"حالة الإغلاق مفقودة أو غير منطقية في الكائن {index}.")
        closed = raw["closed"]
        if closed and (kind != "tatami" or len(clean_points) < 9):
            raise HTTPException(status_code=502, detail=f"الكائن {index} يحتاج شكلاً مغلقاً من نوع tatami وبـ9 نقاط على الأقل.")
        if not closed and (kind not in {"satin", "run", "triple", "backstitch"} or len(clean_points) < 4):
            raise HTTPException(status_code=502, detail=f"الكائن {index} يحتاج مساراً مفتوحاً صالحاً من 4 نقاط على الأقل.")
        unique_points = {(p["x"], p["y"]) for p in clean_points}
        if len(unique_points) < (6 if closed else 4):
            raise HTTPException(status_code=502, detail=f"نقاط الكائن {index} مكررة ولا تصنع هندسة كافية.")
        if closed:
            area = abs(sum(clean_points[i]["x"] * clean_points[(i + 1) % len(clean_points)]["y"] - clean_points[(i + 1) % len(clean_points)]["x"] * clean_points[i]["y"] for i in range(len(clean_points))) / 2)
            if area < 0.00005:
                raise HTTPException(status_code=502, detail=f"مساحة الكائن {index} صغيرة جداً أو نقاطه على خط واحد.")
            if polygon_has_self_intersection(clean_points):
                raise HTTPException(status_code=502, detail=f"حدود الكائن {index} تتقاطع مع نفسها؛ لا يمكن تحويلها بأمان إلى غرز.")
        fingerprint = tuple(sorted((round(p["x"], 4), round(p["y"], 4)) for p in clean_points))
        if fingerprint in geometry_fingerprints:
            raise HTTPException(status_code=502, detail=f"الكائن {index} يكرر هندسة كائن آخر دون اختلاف فعلي.")
        geometry_fingerprints.add(fingerprint)

        color = str(raw.get("color", ""))
        if not (len(color) == 7 and color.startswith("#")):
            raise HTTPException(status_code=502, detail=f"لون غير صالح في الكائن {index}.")
        try:
            int(color[1:], 16)
        except ValueError:
            raise HTTPException(status_code=502, detail=f"لون غير صالح في الكائن {index}.")

        def bounded(key: str, default: float, low: float, high: float) -> float:
            try:
                value = float(raw.get(key, default))
            except (TypeError, ValueError):
                value = default
            return round(max(low, min(high, value)), 3)

        clean_holes: list[list[dict[str, Any]]] = []
        raw_holes = raw.get("holes", [])
        if raw_holes is not None:
            if not isinstance(raw_holes, list) or len(raw_holes) > 24:
                raise HTTPException(status_code=502, detail=f"عدد الفتحات الداخلية غير صالح في الكائن {index}.")
            for hole_index, raw_hole in enumerate(raw_holes, start=1):
                if not isinstance(raw_hole, list) or not 9 <= len(raw_hole) <= 256:
                    raise HTTPException(status_code=502, detail=f"حد الفتحة {hole_index} في الكائن {index} يحتاج 9 إلى 100 نقطة.")
                ring = []
                for hp in raw_hole:
                    try:
                        hx, hy = float(hp["x"]), float(hp["y"])
                    except (KeyError, TypeError, ValueError):
                        raise HTTPException(status_code=502, detail=f"إحداثيات الفتحة {hole_index} في الكائن {index} غير صالحة.")
                    if not math.isfinite(hx) or not math.isfinite(hy) or not 0 <= hx <= 1 or not 0 <= hy <= 1:
                        raise HTTPException(status_code=502, detail=f"إحداثيات الفتحة {hole_index} في الكائن {index} خارج النطاق.")
                    ring.append({"x": round(hx, 5), "y": round(hy, 5), "curve": True})
                if len({(p["x"], p["y"]) for p in ring}) < 9 or polygon_has_self_intersection(ring):
                    raise HTTPException(status_code=502, detail=f"حد الفتحة {hole_index} في الكائن {index} غير صالح.")
                clean_holes.append(ring)

        objects.append({
            "name": str(raw.get("name") or f"كائن {index}")[:80],
            "type": kind,
            "points": clean_points,
            "holes": clean_holes,
            "closed": closed,
            "color": color,
            "fill": {"tatami": "tatami", "satin": "satin", "run": "run", "triple": "triple", "backstitch": "backstitch"}[kind],
            "spacing": bounded("spacing", 0.45, 0.2, 1.2),
            "stitch_length": bounded("stitch_length", 3.2, 0.5, 7),
            "max_stitch_length": bounded("max_stitch_length", 7, 1, 12),
            "angle": bounded("angle", 0, -180, 180),
            "satin_width": bounded("satin_width", 3, 0.5, 12),
        })

    if not objects:
        raise HTTPException(
            status_code=502,
            detail="المخطط الناتج لا يحتوي على أشكال هندسية صالحة. جرّب وصفاً أكثر تحديداً.",
        )

    summary = str(payload.get("summary") or "مقترح تصميم تطريز قابل للمراجعة والتعديل.")[:1200]
    return {
        "ok": True,
        "summary": summary,
        "objects": objects,
        "fabric": {"width_mm": width, "height_mm": height},
        "model": OPENAI_MODEL,
    }


def _resample_geometry(points: list[dict[str, Any]], count: int, closed: bool) -> list[dict[str, Any]]:
    """Evenly resample a polyline so embroidery geometry has stable point density."""
    clean: list[dict[str, Any]] = []
    for point in points:
        try:
            x, y = float(point["x"]), float(point["y"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(x) or not math.isfinite(y):
            continue
        if not 0 <= x <= 1 or not 0 <= y <= 1:
            continue
        if not clean or math.hypot(x - clean[-1]["x"], y - clean[-1]["y"]) > 1e-5:
            clean.append({"x": x, "y": y, "curve": bool(point.get("curve", False))})
    if closed and len(clean) > 2 and math.hypot(clean[0]["x"] - clean[-1]["x"], clean[0]["y"] - clean[-1]["y"]) < 1e-5:
        clean.pop()
    if len(clean) < (3 if closed else 2):
        return []
    segments = []
    total = 0.0
    limit = len(clean) if closed else len(clean) - 1
    for index in range(limit):
        a, b = clean[index], clean[(index + 1) % len(clean)]
        length = math.hypot(b["x"] - a["x"], b["y"] - a["y"])
        segments.append((a, b, total, length))
        total += length
    if total < 1e-5:
        return []
    result = []
    for i in range(count):
        distance = total * (i / count if closed else i / max(1, count - 1))
        chosen = segments[-1]
        for segment in segments:
            if distance <= segment[2] + segment[3] or segment is segments[-1]:
                chosen = segment
                break
        a, b, start, length = chosen
        ratio = 0.0 if length <= 1e-9 else max(0.0, min(1.0, (distance - start) / length))
        result.append({
            "x": round(a["x"] + (b["x"] - a["x"]) * ratio, 6),
            "y": round(a["y"] + (b["y"] - a["y"]) * ratio, 6),
            "curve": bool(a.get("curve", False) or b.get("curve", False)),
        })
    return result


def repair_geometry_payload(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Repair common LLM geometry formatting defects without inventing new objects."""
    if not isinstance(payload, dict) or not isinstance(payload.get("objects"), list):
        return payload
    repaired: list[dict[str, Any]] = []
    fingerprints: set[tuple[tuple[float, float], ...]] = set()
    for raw in payload["objects"]:
        if not isinstance(raw, dict) or not isinstance(raw.get("points"), list):
            continue
        closed_value = raw.get("closed")
        closed = closed_value if isinstance(closed_value, bool) else raw.get("type") == "tatami"
        points = raw["points"]
        valid_points = []
        for point in points:
            if not isinstance(point, dict):
                continue
            try:
                x, y = float(point["x"]), float(point["y"])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(x) and math.isfinite(y) and 0 <= x <= 1 and 0 <= y <= 1:
                valid_points.append({"x": x, "y": y, "curve": bool(point.get("curve", False))})
        if closed:
            # LLMs occasionally return polygon vertices out of perimeter order.
            # Angular ordering converts that point cloud into a simple outline.
            if len(valid_points) >= 3:
                cx = sum(p["x"] for p in valid_points) / len(valid_points)
                cy = sum(p["y"] for p in valid_points) / len(valid_points)
                valid_points.sort(key=lambda p: math.atan2(p["y"] - cy, p["x"] - cx))
            kind = "tatami"
            valid_points = _resample_geometry(valid_points, 16, True)
        else:
            kind = raw.get("type") if raw.get("type") in {"satin", "run", "triple", "backstitch"} else "run"
            valid_points = _resample_geometry(valid_points, max(4, min(10, len(valid_points))), False)
        if not valid_points:
            continue
        fingerprint = tuple(sorted((round(p["x"], 4), round(p["y"], 4)) for p in valid_points))
        if fingerprint in fingerprints:
            continue
        fingerprints.add(fingerprint)
        item = dict(raw)
        item.update({
            "type": kind,
            "closed": closed,
            "points": valid_points,
        })
        repaired.append(item)
    result = dict(payload)
    result["objects"] = repaired
    return result


def fallback_flower_design() -> dict[str, Any]:
    """Deterministic, editable flower geometry used only when the AI fails."""
    def ellipse(cx: float, cy: float, rx: float, ry: float, count: int = 20, rotation: float = 0) -> list[dict[str, Any]]:
        points = []
        angle0 = math.radians(rotation)
        for i in range(count):
            t = 2 * math.pi * i / count
            x = rx * math.cos(t)
            y = ry * math.sin(t)
            points.append({
                "x": round(max(0.02, min(0.98, cx + x * math.cos(angle0) - y * math.sin(angle0))), 5),
                "y": round(max(0.02, min(0.98, cy + x * math.sin(angle0) + y * math.cos(angle0))), 5),
                "curve": False,
            })
        return points

    objects: list[dict[str, Any]] = []
    # Five red petals around the flower center.
    for i in range(5):
        angle = -90 + i * 72
        radians = math.radians(angle)
        cx = 0.5 + 0.145 * math.cos(radians)
        cy = 0.34 + 0.145 * math.sin(radians)
        objects.append({
            "name": f"بتلة {i + 1}", "type": "tatami",
            "points": ellipse(cx, cy, 0.083, 0.125, 24, angle + 90),
            "closed": True, "color": "#D92D45", "fill": "tatami",
            "angle": 45,
        })
    objects.extend([
        {
            "name": "قلب الوردة", "type": "tatami",
            "points": ellipse(0.5, 0.34, 0.065, 0.065, 24),
            "closed": True, "color": "#F5C542", "fill": "tatami",
        },
        {
            "name": "ساق خضراء", "type": "run",
            "points": [
                {"x": 0.5, "y": 0.43, "curve": False},
                {"x": 0.505, "y": 0.57, "curve": False},
                {"x": 0.495, "y": 0.72, "curve": False},
                {"x": 0.5, "y": 0.9, "curve": False},
            ],
            "closed": False, "color": "#23834B", "fill": "satin",
            "stitch_length": 2.5,
        },
        {
            "name": "ورقة يسرى", "type": "tatami",
            "points": [
                {"x": 0.495, "y": 0.68, "curve": False},
                {"x": 0.39, "y": 0.61, "curve": False},
                {"x": 0.32, "y": 0.64, "curve": False},
                {"x": 0.37, "y": 0.72, "curve": False},
                {"x": 0.455, "y": 0.73, "curve": False},
            ],
            "closed": True, "color": "#23834B", "fill": "tatami",
        },
        {
            "name": "ورقة يمنى", "type": "tatami",
            "points": [
                {"x": 0.5, "y": 0.78, "curve": False},
                {"x": 0.59, "y": 0.7, "curve": False},
                {"x": 0.68, "y": 0.72, "curve": False},
                {"x": 0.62, "y": 0.8, "curve": False},
                {"x": 0.53, "y": 0.83, "curve": False},
            ],
            "closed": True, "color": "#23834B", "fill": "tatami",
        },
    ])
    return {
        "summary": "تصميم وردة بخمس بتلات وساق وورقتين. استُخدم قالب هندسي احتياطي لأن نموذج الذكاء الاصطناعي لم يُرجع هندسة صالحة؛ يمكنك تعديل الأشكال والألوان داخل البرنامج.",
        "objects": objects,
    }


def standard_tulip_geometry() -> dict[str, Any]:
    """Create a deterministic tulip from smooth sampled Bézier outlines."""
    def bezier(p0, p1, p2, p3, count=10):
        points = []
        for i in range(count):
            t = i / count
            u = 1.0 - t
            x = u**3*p0[0] + 3*u*u*t*p1[0] + 3*u*t*t*p2[0] + t**3*p3[0]
            y = u**3*p0[1] + 3*u*u*t*p1[1] + 3*u*t*t*p2[1] + t**3*p3[1]
            points.append({"x": round(x, 6), "y": round(y, 6), "curve": True})
        return points

    def petal(cx, cy, rx, ry, rotation=0):
        segments = [
            ((cx, cy + ry), (cx-rx*.95, cy+ry*.55), (cx-rx*1.05, cy-ry*.65), (cx-rx*.55, cy-ry*.88)),
            ((cx-rx*.55, cy-ry*.88), (cx-rx*.20, cy-ry*1.10), (cx+rx*.20, cy-ry*1.10), (cx+rx*.55, cy-ry*.88)),
            ((cx+rx*.55, cy-ry*.88), (cx+rx*1.05, cy-ry*.65), (cx+rx*.95, cy+ry*.55), (cx, cy+ry)),
        ]
        pts = [p for seg in segments for p in bezier(*seg, count=10)]
        a = math.radians(rotation)
        for p in pts:
            x, y = p["x"]-cx, p["y"]-cy
            p["x"] = round(max(.02, min(.98, cx+x*math.cos(a)-y*math.sin(a))), 6)
            p["y"] = round(max(.02, min(.98, cy+x*math.sin(a)+y*math.cos(a))), 6)
        return pts

    def leaf(cx, cy, rx, ry, rotation):
        segs = [
            ((cx-rx, cy), (cx-rx*.65, cy-ry*.95), (cx+rx*.55, cy-ry*.95), (cx+rx, cy)),
            ((cx+rx, cy), (cx+rx*.55, cy+ry*.95), (cx-rx*.65, cy+ry*.95), (cx-rx, cy)),
        ]
        pts = [p for seg in segs for p in bezier(*seg, count=12)]
        a = math.radians(rotation)
        for p in pts:
            x, y = p["x"]-cx, p["y"]-cy
            p["x"] = round(max(.02, min(.98, cx+x*math.cos(a)-y*math.sin(a))), 6)
            p["y"] = round(max(.02, min(.98, cy+x*math.sin(a)+y*math.cos(a))), 6)
        return pts

    objects = [
        {"name": "بتلة التوليب اليسرى", "type": "tatami", "points": petal(.405, .285, .105, .205, -17), "closed": True, "color": "#C92F50", "fill": "tatami", "angle": 35},
        {"name": "بتلة التوليب اليمنى", "type": "tatami", "points": petal(.595, .285, .105, .205, 17), "closed": True, "color": "#D94360", "fill": "tatami", "angle": -35},
        {"name": "بتلة التوليب الوسطى", "type": "tatami", "points": petal(.5, .255, .112, .235, 0), "closed": True, "color": "#E65B70", "fill": "tatami", "angle": 45},
        {"name": "ورقة التوليب اليسرى", "type": "tatami", "points": leaf(.365, .69, .105, .055, -28), "closed": True, "color": "#287A4B", "fill": "tatami", "angle": 25},
        {"name": "ورقة التوليب اليمنى", "type": "tatami", "points": leaf(.635, .76, .12, .052, 22), "closed": True, "color": "#32915A", "fill": "tatami", "angle": -25},
        {"name": "ساق التوليب", "type": "satin", "points": [
            {"x": .5, "y": .45, "curve": True}, {"x": .49, "y": .56, "curve": True},
            {"x": .505, "y": .68, "curve": True}, {"x": .5, "y": .84, "curve": True}
        ], "closed": False, "color": "#287A4B", "fill": "satin", "satin_width": 3.2, "stitch_length": 2.8},
    ]
    return {"summary": "توليب مرسوم ببتلات منحنية وناعمة، وورقتين طبيعيتين وساق ساتان. هذه هندسة جاهزة للمعاينة والتعديل.", "objects": objects}


def offline_geometric_rosette_design() -> dict[str, Any]:
    """Build an editable oriental eight-petal embroidery motif without any AI provider."""
    def ellipse(cx: float, cy: float, rx: float, ry: float, count: int = 20, rotation: float = 0):
        a = math.radians(rotation)
        points = []
        for i in range(count):
            t = 2 * math.pi * i / count
            x, y = rx * math.cos(t), ry * math.sin(t)
            points.append({
                "x": round(max(.02, min(.98, cx + x * math.cos(a) - y * math.sin(a))), 6),
                "y": round(max(.02, min(.98, cy + x * math.sin(a) + y * math.cos(a))), 6),
                "curve": True,
            })
        return points

    objects: list[dict[str, Any]] = []
    colors = ["#B88732", "#9D263B", "#287A4B", "#F1D58A"]
    # Eight individually editable petals, rotated around a shared center.
    for i in range(8):
        angle = -90 + i * 45
        rad = math.radians(angle)
        objects.append({
            "name": f"بتلة هندسية {i + 1}", "type": "tatami",
            "points": ellipse(.5 + .125 * math.cos(rad), .47 + .125 * math.sin(rad), .068, .125, 24, angle - 90),
            "closed": True, "color": colors[1 if i % 2 == 0 else 0],
            "fill": "tatami", "spacing": .42, "stitch_length": 3.0, "angle": 45 if i % 2 == 0 else -45,
        })
    # Eight narrow leaves form a second ornamental ring between the petals and edge.
    for i in range(8):
        angle = -67.5 + i * 45
        rad = math.radians(angle)
        objects.append({
            "name": f"ورقة زخرفية {i + 1}", "type": "tatami",
            "points": ellipse(.5 + .255 * math.cos(rad), .47 + .255 * math.sin(rad), .067, .027, 20, angle),
            "closed": True, "color": colors[2], "fill": "tatami",
            "spacing": .42, "stitch_length": 2.8, "angle": angle,
        })
    objects.append({
        "name": "قلب الزهرة", "type": "tatami",
        "points": ellipse(.5, .47, .064, .064, 24), "closed": True,
        "color": colors[3], "fill": "tatami", "spacing": .38, "stitch_length": 2.5,
    })
    for i, angle in enumerate([0, 90, 180, 270]):
        rad = math.radians(angle)
        objects.append({
            "name": f"نقطة إطار {i + 1}", "type": "tatami",
            "points": ellipse(.5 + .345 * math.cos(rad), .47 + .345 * math.sin(rad), .025, .025, 16),
            "closed": True, "color": colors[0], "fill": "tatami", "spacing": .4,
        })
    return {
        "summary": "نقش زهرة شرقية هندسية متناظرة بثماني بتلات، وثماني أوراق زخرفية، وقلب مركزي ولمسات إطار. أُنشئ محلياً دون اتصال بأي خدمة ذكاء اصطناعي، وجميع أجزائه قابلة للتحرير.",
        "objects": objects,
    }



def reference_flower_geometry() -> dict[str, Any]:
    """Deterministic four-petal black ornamental flower inspired by the supplied beadwork photo."""
    def ellipse(cx: float, cy: float, rx: float, ry: float, count: int = 24, rotation: float = 0):
        a = math.radians(rotation)
        points = []
        for i in range(count):
            t = 2 * math.pi * i / count
            x, y = rx * math.cos(t), ry * math.sin(t)
            points.append({
                "x": round(max(.025, min(.975, cx + x * math.cos(a) - y * math.sin(a))), 6),
                "y": round(max(.025, min(.975, cy + x * math.sin(a) + y * math.cos(a))), 6),
                "curve": True,
            })
        return points

    black = "#171717"
    objects: list[dict[str, Any]] = []
    # Four elongated petals placed diagonally around a compact circular center.
    for index, angle in enumerate([-45, 45, 135, 225], start=1):
        rad = math.radians(angle)
        cx, cy = .5 + .145 * math.cos(rad), .5 + .145 * math.sin(rad)
        objects.append({
            "name": f"البتلة المزخرفة {index}", "type": "tatami",
            "points": ellipse(cx, cy, .075, .155, 28, angle + 90),
            "closed": True, "color": black, "fill": "tatami",
            "spacing": .32, "stitch_length": 2.4, "angle": angle,
        })
        # A narrow center vein gives each petal a bead-row appearance.
        vein = []
        for j in range(6):
            t = j / 5
            vein.append({
                "x": round(.5 + (cx - .5) * (0.40 + .95 * t), 6),
                "y": round(.5 + (cy - .5) * (0.40 + .95 * t), 6),
                "curve": True,
            })
        objects.append({
            "name": f"خط وسط البتلة {index}", "type": "run",
            "points": vein, "closed": False, "color": black,
            "fill": "run", "stitch_length": 1.8, "max_stitch_length": 4,
        })

    # Two concentric center rings and a small spiral-like running path.
    objects.append({
        "name": "الإطار الدائري الداخلي", "type": "tatami",
        "points": ellipse(.5, .5, .075, .075, 24), "closed": True,
        "color": black, "fill": "tatami", "spacing": .30, "angle": 0,
    })
    objects.append({
        "name": "الإطار الدائري الخارجي", "type": "tatami",
        "points": ellipse(.5, .5, .105, .105, 24), "closed": True,
        "color": black, "fill": "tatami", "spacing": .34, "angle": 45,
    })
    spiral = []
    for i in range(24):
        t = i / 23
        a = t * math.pi * 3.5
        r = .008 + .055 * t
        spiral.append({
            "x": round(.5 + r * math.cos(a), 6),
            "y": round(.5 + r * math.sin(a), 6),
            "curve": True,
        })
    objects.append({
        "name": "الحلزون المركزي", "type": "run", "points": spiral,
        "closed": False, "color": black, "fill": "run",
        "stitch_length": 1.6, "max_stitch_length": 3.5,
    })

    # Four small groups of radiating decorative strokes around the flower.
    for index, angle in enumerate([-135, -45, 45, 135], start=1):
        a = math.radians(angle)
        for ray in range(3):
            side = (ray - 1) * .045
            points = []
            for j in range(4):
                t = j / 3
                radius = .285 + .105 * t
                offset = side * (0.35 + t)
                points.append({
                    "x": round(.5 + radius * math.cos(a) - offset * math.sin(a), 6),
                    "y": round(.5 + radius * math.sin(a) + offset * math.cos(a), 6),
                    "curve": True,
                })
            objects.append({
                "name": f"شعاع زخرفي {index}-{ray + 1}", "type": "run",
                "points": points, "closed": False, "color": black,
                "fill": "run", "stitch_length": 1.8, "max_stitch_length": 4,
            })

    return {
        "summary": "مقترح هندسي محلي مستوحى من الصورة: زهرة بأربع بتلات سوداء، خطوط داخلية، قلب حلزوني وأشعة زخرفية. هذه مسارات خيط قابلة للتحرير وليست أوامر تثبيت خرز أو ترتر فعلي.",
        "objects": objects,
    }

def offline_design_for_prompt(prompt: str) -> dict[str, Any]:
    """Safe local fallback when a hosted text model is temporarily rate-limited."""
    if re.search(r"(توليب|tulip)", prompt, re.IGNORECASE):
        return standard_tulip_geometry()
    # A deterministic ornamental motif is preferable to blocking all text design work.
    result = offline_geometric_rosette_design()
    result["summary"] = (
        "تعذر الوصول إلى نموذج الذكاء الاصطناعي بسبب حد الاستخدام؛ لذلك أنشأ البرنامج "
        "نقشاً زخرفياً هندسياً محلياً قابلاً للتحرير كبديل مؤقت. قد يحتاج إلى تعديل ليتطابق "
        "تماماً مع وصفك الأصلي."
    )
    return result


@app.get("/")
async def root() -> dict[str, Any]:
    return {
        "ok": True,
        "service": APP_NAME,
        "message": "Khayt 3D AI API is running.",
        "health": "/health",
        "docs": "/docs",
    }


@app.get("/health")
async def health() -> dict[str, Any]:
    if AI_PROVIDER == "cloudflare":
        missing_settings = [
            key for key in ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN")
            if not os.getenv(key, "").strip()
        ]
        configured = not missing_settings
    else:
        missing_settings = ["OPENAI_API_KEY"] if not os.getenv("OPENAI_API_KEY", "").strip() else []
        configured = not missing_settings
    return {
        "ok": True,
        "service": APP_NAME,
        "api_key_configured": configured,
        "provider_configured": configured,
        "missing_settings": missing_settings,
        "provider": AI_PROVIDER,
        "model": CF_TEXT_MODEL if AI_PROVIDER == "cloudflare" else OPENAI_MODEL,
    }




async def auto_detect_and_segment_embroidery(raw_image: bytes) -> tuple[bytes, dict[str, Any]]:
    """Locate an embroidery motif with Moondream, then isolate its pixels with GrabCut."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="ميزة اكتشاف النقشة تحتاج مكتبة معالجة الصور.") from exc

    source = cv2.imdecode(np.frombuffer(raw_image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if source is None:
        raise HTTPException(status_code=415, detail="تعذر قراءة الصورة. استخدم PNG أو JPG أو WEBP.")
    source_h, source_w = source.shape[:2]
    if min(source_w, source_h) < 24:
        raise HTTPException(status_code=422, detail="الصورة صغيرة جداً لاكتشاف النقشة.")

    # Keep vision inference bounded and deterministic; detection coordinates are normalized.
    max_side = 1280
    factor = min(1.0, max_side / max(source_w, source_h))
    if factor < 1:
        source = cv2.resize(source, (max(24, int(source_w * factor)), max(24, int(source_h * factor))), interpolation=cv2.INTER_AREA)
    work_h, work_w = source.shape[:2]
    ok, encoded = cv2.imencode(".jpg", source, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise HTTPException(status_code=422, detail="تعذر تجهيز الصورة لتحليل النقشة.")
    image_url = "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")

    # Embroidery is often a collection of small flowers, beads and scrolling stems,
    # not one generic object. Ask the detector for several visual descriptions and
    # combine every valid region instead of trusting one broad object label.
    detection_targets = (
        "floral embroidery with flowers and leaves stitched on the garment",
        "decorative beadwork, sequins and rhinestones attached to the clothing",
        "ornamental embroidered pattern and curling decorative stems on the fabric",
    )
    valid = []
    successful_targets = 0
    for target in detection_targets:
        detection = await cloudflare_run("@cf/moondream/moondream3.1-9B-A2B", {
            "task": "detect",
            "image": image_url,
            "target": target,
            "max_objects": 30,
        })
        # Workers AI responses can wrap the model payload differently between
        # inference versions. Locate the detection array without logging image data.
        def find_detection_list(value: Any, depth: int = 0) -> list[Any] | None:
            if depth > 4:
                return None
            if isinstance(value, str):
                try:
                    decoded = json.loads(value)
                except (TypeError, ValueError):
                    return None
                return find_detection_list(decoded, depth + 1)
            if isinstance(value, dict):
                for key in ("objects", "detections"):
                    found = value.get(key)
                    if isinstance(found, list):
                        return found
                for key in ("result", "response", "output", "data"):
                    if key in value:
                        found = find_detection_list(value[key], depth + 1)
                        if found is not None:
                            return found
            return None

        candidates = find_detection_list(detection)
        logger.info(
            "Embroidery detector response shape: keys=%s objects_type=%s",
            sorted(detection.keys()) if isinstance(detection, dict) else type(detection).__name__,
            type(detection.get("objects")).__name__ if isinstance(detection, dict) and "objects" in detection else "missing",
        )
        if isinstance(candidates, list):
            successful_targets += 1
        for item in candidates or []:
            if not isinstance(item, dict):
                continue
            box = item.get("box") if isinstance(item.get("box"), dict) else item
            try:
                if all(k in box for k in ("x_min", "y_min", "x_max", "y_max")):
                    x0, y0, x1, y1 = (float(box[k]) for k in ("x_min", "y_min", "x_max", "y_max"))
                else:
                    x0, y0, x1, y1 = (float(box[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
            except (KeyError, TypeError, ValueError):
                continue
            if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
                continue
            x0, y0, x1, y1 = max(0.0, min(1.0, x0)), max(0.0, min(1.0, y0)), max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
            area = (x1 - x0) * (y1 - y0)
            if x1 > x0 and y1 > y0 and 0.00015 <= area <= 0.80:
                valid.append((area, x0, y0, x1, y1))
    # Moondream's Workers AI endpoint can return HTTP 200 with an empty result
    # for detect requests. In that case, use the already-configured vision model
    # as a single-box locator; this avoids treating an empty provider response as
    # evidence that the uploaded image contains no embroidery.
    if not valid:
        try:
            vision_result = await cloudflare_run(CF_VISION_MODEL, {
                # Cloudflare's REST model endpoint expects the image in the top-level
                # "image" field (a data: URI) alongside a text prompt. Sending only
                # an OpenAI-style image_url message can return HTTP 200 with no text.
                "prompt": (
                    "You are a computer-vision localization system. Inspect the attached image. "
                    "Return ONLY one valid JSON object, no markdown. Find the complete visible "
                    "embroidery/beadwork motif on the garment, including flowers, leaves, stems "
                    "and attached decorative details. Exclude as much plain garment fabric as possible. "
                    "Coordinates must be normalized from 0 to 1, origin at the top-left. "
                    'Return exactly {"x_min":0.0,"y_min":0.0,"x_max":1.0,"y_max":1.0} '
                    "with the tight outer rectangle adjusted to the actual motif."
                ),
                "image": image_url,
                "max_tokens": 180,
                "temperature": 0.0,
            })
            # Cloudflare may return the model's structured localization as a tool call.
            # extract_model_text intentionally returns text only, so inspect arguments
            # directly before attempting to parse a textual JSON response.
            vision_box: dict[str, Any] = {}
            tool_calls = vision_result.get("tool_calls", []) if isinstance(vision_result, dict) else []
            if isinstance(tool_calls, list):
                for tool_call in tool_calls:
                    if not isinstance(tool_call, dict):
                        continue
                    arguments = tool_call.get("arguments")
                    if isinstance(arguments, dict):
                        vision_box = arguments
                        break
                    if isinstance(arguments, str):
                        parsed_arguments = parse_model_json(arguments)
                        if isinstance(parsed_arguments, dict):
                            vision_box = parsed_arguments
                            break
            vision_text = extract_model_text(vision_result)
            if not vision_box:
                vision_box = parse_model_json(vision_text) or {}
            box = vision_box.get("box") if isinstance(vision_box.get("box"), dict) else vision_box.get("bbox", vision_box)
            if isinstance(box, list) and len(box) == 4:
                x0, y0, x1, y1 = (float(v) for v in box)
            elif isinstance(box, dict):
                # Accept common normalized box conventions from vision/chat models.
                key_sets = (
                    ("x_min", "y_min", "x_max", "y_max"),
                    ("xmin", "ymin", "xmax", "ymax"),
                    ("left", "top", "right", "bottom"),
                    ("x1", "y1", "x2", "y2"),
                )
                coords = next(
                    ([box[k] for k in keys] for keys in key_sets if all(k in box for k in keys)),
                    None,
                )
                if coords is not None:
                    x0, y0, x1, y1 = (float(v) for v in coords)
                elif all(k in box for k in ("x", "y", "width", "height")):
                    x0, y0 = float(box["x"]), float(box["y"])
                    x1, y1 = x0 + float(box["width"]), y0 + float(box["height"])
                else:
                    raise ValueError("unsupported bounding-box keys: " + ",".join(map(str, box.keys())))
            else:
                raise ValueError("vision model did not return a bounding rectangle")
            if all(math.isfinite(v) for v in (x0, y0, x1, y1)):
                x0, y0, x1, y1 = max(0.0, min(1.0, x0)), max(0.0, min(1.0, y0)), max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
                area = (x1 - x0) * (y1 - y0)
                if x1 > x0 and y1 > y0 and 0.00015 <= area <= 0.80:
                    valid.append((area, x0, y0, x1, y1))
                    logger.info("Embroidery region localized by fallback vision model %s.", CF_VISION_MODEL)
        except Exception as exc:
            logger.warning(
                "Fallback vision localization failed: %s: %s; response_keys=%s; parsed_text=%s",
                type(exc).__name__,
                str(exc)[:500],
                sorted(vision_result.keys()) if isinstance(vision_result, dict) else type(vision_result).__name__,
                (vision_text[:1000] if isinstance(vision_text, str) else repr(vision_text)[:1000]),
            )

    if not valid:
        logger.warning("Embroidery detection failed: Moondream returned no boxes and fallback vision localization found no valid box.")
        raise HTTPException(status_code=422, detail="تعذر تحديد حدود النقشة تلقائياً من استجابة نماذج الرؤية؛ لم يتم تعديل الصورة أو التصميم.")

    # Merge detections into one overall embroidery region so separated flowers,
    # leaves and connecting stems are not discarded by a largest-box-only choice.
    nx0 = min(item[1] for item in valid)
    ny0 = min(item[2] for item in valid)
    nx1 = max(item[3] for item in valid)
    ny1 = max(item[4] for item in valid)
    logger.info("Embroidery detection: %s boxes from %s targeted prompts.", len(valid), successful_targets)
    pad_x = max(0.025, (nx1 - nx0) * 0.10)
    pad_y = max(0.025, (ny1 - ny0) * 0.10)
    x0 = max(0, int((nx0 - pad_x) * work_w))
    y0 = max(0, int((ny0 - pad_y) * work_h))
    x1 = min(work_w, int((nx1 + pad_x) * work_w))
    y1 = min(work_h, int((ny1 + pad_y) * work_h))
    roi_w, roi_h = x1 - x0, y1 - y0
    if roi_w < 16 or roi_h < 16:
        raise HTTPException(status_code=422, detail="منطقة التطريز المكتشفة صغيرة جداً؛ ارفع صورة أقرب.")

    roi = source[y0:y1, x0:x1].copy()
    mask = np.full((roi_h, roi_w), cv2.GC_PR_FGD, dtype=np.uint8)
    # The narrow border around the AI box is definite background for GrabCut.
    border = max(2, int(min(roi_w, roi_h) * 0.025))
    mask[:border, :] = cv2.GC_BGD
    mask[-border:, :] = cv2.GC_BGD
    mask[:, :border] = cv2.GC_BGD
    mask[:, -border:] = cv2.GC_BGD
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(roi, mask, (border, border, max(1, roi_w - 2 * border), max(1, roi_h - 2 * border)), bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
    except cv2.error as exc:
        logger.warning("Automatic embroidery GrabCut failed: %s", type(exc).__name__)
        raise HTTPException(status_code=422, detail="تم تحديد مكان النقشة، لكن تعذر فصل خيوطها عن القماش بثقة. استخدم صورة أوضح وقريبة.") from exc

    alpha = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    alpha[:border, :] = 0
    alpha[-border:, :] = 0
    alpha[:, :border] = 0
    alpha[:, -border:] = 0
    foreground_ratio = float(np.count_nonzero(alpha)) / float(max(1, roi_w * roi_h))
    if foreground_ratio < 0.001 or foreground_ratio > 0.88:
        raise HTTPException(status_code=422, detail="اكتشف النظام موضعاً محتملاً للنقشة لكن عزلها لم يكن موثوقاً؛ لم يعتمد نتيجة ناقصة.")

    rgba = cv2.cvtColor(roi, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = cv2.GaussianBlur(alpha, (3, 3), 0.55)
    success, png = cv2.imencode(".png", rgba)
    if not success:
        raise HTTPException(status_code=500, detail="تعذر تجهيز النقشة المعزولة.")
    meta = {
        "model": "@cf/moondream/moondream3.1-9B-A2B",
        "source_width_px": source_w, "source_height_px": source_h,
        "region": {"x": round(x0 / work_w, 5), "y": round(y0 / work_h, 5), "w": round(roi_w / work_w, 5), "h": round(roi_h / work_h, 5)},
        "detected_regions": len(valid),
        "foreground_ratio": round(foreground_ratio, 4),
        "method": "Moondream object detection + OpenCV GrabCut",
    }
    return png.tobytes(), meta


def trace_line_art_image(raw_image: bytes, width_mm: float, height_mm: float, prompt: str = "", diagnostic_only: bool = False) -> dict[str, Any]:
    """Turn the uploaded reference into monochrome editable regions and centerline paths."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        logger.exception("OpenCV is required for deterministic image digitizing")
        raise HTTPException(status_code=503, detail="ميزة تحويل الصورة تحتاج مكتبة معالجة الصور.") from exc

    # Keep alpha when present. The output thread colour is monochrome, but source
    # segmentation must not discard hue differences that share the same luminance.
    image = cv2.imdecode(np.frombuffer(raw_image, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise HTTPException(status_code=415, detail="تعذر قراءة الصورة. استخدم PNG أو JPG أو WEBP.")
    if image.ndim == 2:
        color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        alpha = None
    elif image.ndim == 3 and image.shape[2] == 4:
        color = image[:, :, :3]
        alpha = image[:, :, 3]
    elif image.ndim == 3 and image.shape[2] == 3:
        color = image
        alpha = None
    else:
        raise HTTPException(status_code=415, detail="تركيب الصورة غير مدعوم. استخدم PNG أو JPG أو WEBP.")
    original_h, original_w = color.shape[:2]
    if min(original_w, original_h) < 20:
        raise HTTPException(status_code=422, detail="أبعاد الصورة صغيرة جداً للتحويل.")
    if max(original_h, original_w) > 1600:
        factor = 1600 / max(original_h, original_w)
        target_size = (max(20, int(original_w * factor)), max(20, int(original_h * factor)))
        color = cv2.resize(color, target_size, interpolation=cv2.INTER_AREA)
        if alpha is not None:
            alpha = cv2.resize(alpha, target_size, interpolation=cv2.INTER_AREA)
    h, w = color.shape[:2]

    # Alpha is the most reliable silhouette when the artwork has transparency.
    # Otherwise compare each pixel with the estimated edge/background colour in
    # Lab space. This is shape extraction, not palette clustering: every shape
    # is still emitted with one black thread colour.
    if alpha is not None:
        edge_alpha = np.concatenate((alpha[0, :], alpha[-1, :], alpha[:, 0], alpha[:, -1]))
    else:
        edge_alpha = None
    if edge_alpha is not None and float(np.median(edge_alpha)) < 245:
        binary = np.where(alpha > 8, 255, 0).astype(np.uint8)
    else:
        # Scanner-style segmentation: compare independent global-colour and local
        # contrast masks. Select the candidate that leaves the image border clean
        # and retains a plausible amount of artwork; do not segment by thread colour.
        lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB)
        edge_pixels = np.concatenate((lab[0, :, :], lab[-1, :, :], lab[:, 0, :], lab[:, -1, :]), axis=0)
        background_lab = np.median(edge_pixels, axis=0).astype(np.float32)
        delta = lab.astype(np.float32) - background_lab.reshape((1, 1, 3))
        distance = np.sqrt(np.sum(delta * delta, axis=2))
        distance_u8 = np.clip(distance, 0, 255).astype(np.uint8)
        distance_u8 = cv2.bilateralFilter(distance_u8, 5, 25, 25)
        _, colour_mask = cv2.threshold(distance_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        border_gray = np.concatenate((gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]))
        border_level = float(np.median(border_gray))
        image_level = float(np.median(gray))
        polarity = cv2.THRESH_BINARY_INV if border_level >= image_level else cv2.THRESH_BINARY
        _, global_mask = cv2.threshold(gray, 0, 255, polarity + cv2.THRESH_OTSU)

        block = max(15, min(51, (min(h, w) // 12) | 1))
        if block % 2 == 0:
            block += 1
        local_dark = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 7
        )
        candidates = [colour_mask, global_mask, local_dark]
        if border_level < image_level:
            candidates.append(cv2.bitwise_not(local_dark))

        def mask_score(candidate: Any) -> float:
            ratio = float(cv2.countNonZero(candidate)) / float(candidate.size)
            border = np.concatenate((candidate[0, :], candidate[-1, :], candidate[:, 0], candidate[:, -1]))
            border_ratio = float(np.count_nonzero(border)) / float(len(border))
            if ratio < 0.0005 or ratio > 0.68:
                return -1.0
            # Prefer a clean scan border; gently discourage masks that classify
            # almost the entire page as artwork without suppressing sparse ornaments.
            coverage_penalty = math.exp(-abs(math.log(max(ratio, 1e-6) / 0.12)) * 0.22)
            return (1.0 - border_ratio) ** 4 * coverage_penalty

        binary = max(candidates, key=mask_score)
        if mask_score(binary) < 0:
            raise HTTPException(status_code=422, detail="لم أستطع فصل النقش عن خلفية الصورة بثقة. استخدم صورة أوضح وخلفية أبسط.")

    # Remove isolated sensor specks only; do not close or merge neighboring artwork.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    clean = np.zeros_like(binary)
    for component_id in range(1, count):
        if int(stats[component_id, cv2.CC_STAT_AREA]) >= 3:
            clean[labels == component_id] = 255
    binary = clean
    ys, xs = np.where(binary > 0)
    if len(xs) < 20:
        raise HTTPException(status_code=422, detail="لم أعثر على خطوط واضحة في الصورة. استخدم صورة أوضح وخلفية أبسط.")

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    binary = binary[y0:y1, x0:x1]
    dh, dw = binary.shape
    scale = float(max(dw, dh))
    pad = 0.025

    def to_point(px: float, py: float) -> dict[str, Any]:
        return {
            "x": round(0.5 + ((float(px) - (dw - 1) / 2) / scale) * (1 - 2 * pad), 5),
            "y": round(0.5 + ((float(py) - (dh - 1) / 2) / scale) * (1 - 2 * pad), 5),
            "curve": True,
        }

    def sample_path(points: Any, limit: int = 256, minimum: int = 4) -> Any:
        arr = np.asarray(points, dtype=np.float32).reshape((-1, 2))
        if len(arr) < minimum:
            return arr
        if len(arr) <= limit:
            return arr
        distances = np.linalg.norm(np.diff(arr, axis=0), axis=1)
        cumulative = np.concatenate(([0.0], np.cumsum(distances)))
        if cumulative[-1] <= 0:
            return arr[:limit]
        targets = np.linspace(0, cumulative[-1], limit)
        return np.column_stack((
            np.interp(targets, cumulative, arr[:, 0]),
            np.interp(targets, cumulative, arr[:, 1]),
        ))

    def skeletonize(mask: Any) -> Any:
        skel = (mask > 0).astype(np.uint8)
        changed = True
        while changed:
            changed = False
            for phase in (0, 1):
                p = np.pad(skel, 1)
                p2, p3, p4 = p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:]
                p5, p6, p7 = p[2:, 2:], p[2:, 1:-1], p[2:, :-2]
                p8, p9 = p[1:-1, :-2], p[:-2, :-2]
                neighbors = p2+p3+p4+p5+p6+p7+p8+p9
                transitions = (
                    ((p2 == 0) & (p3 == 1)).astype(np.uint8) +
                    ((p3 == 0) & (p4 == 1)).astype(np.uint8) +
                    ((p4 == 0) & (p5 == 1)).astype(np.uint8) +
                    ((p5 == 0) & (p6 == 1)).astype(np.uint8) +
                    ((p6 == 0) & (p7 == 1)).astype(np.uint8) +
                    ((p7 == 0) & (p8 == 1)).astype(np.uint8) +
                    ((p8 == 0) & (p9 == 1)).astype(np.uint8) +
                    ((p9 == 0) & (p2 == 1)).astype(np.uint8)
                )
                if phase == 0:
                    cond_a = p2*p4*p6 == 0
                    cond_b = p4*p6*p8 == 0
                else:
                    cond_a = p2*p4*p8 == 0
                    cond_b = p2*p6*p8 == 0
                remove = (skel == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1) & cond_a & cond_b
                if np.any(remove):
                    skel[remove] = 0
                    changed = True
        return skel

    def skeleton_paths(mask: Any) -> list[Any]:
        skel = skeletonize(mask)
        coords = {tuple(p) for p in np.argwhere(skel > 0)}
        if not coords:
            return []
        neighbors = {}
        for y, x in coords:
            adjacent = []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    q = (y + dy, x + dx)
                    if not (dy or dx) or q not in coords:
                        continue
                    # Avoid diagonal shortcuts across an existing orthogonal
                    # connection; they create false graph junctions and fragment
                    # smooth embroidery strokes into many tiny paths.
                    if dy and dx and ((y, x + dx) in coords or (y + dy, x) in coords):
                        continue
                    adjacent.append(q)
            neighbors[(y, x)] = adjacent
        visited = set()
        paths = []

        def walk(start: Any, nxt: Any) -> list[Any]:
            # Follow the skeleton through junctions instead of stopping at every
            # degree-3/4 pixel. At a junction, continue along the straightest
            # unused edge; this preserves long ornamental strokes in connected
            # motifs while allowing the remaining branches to be traced later.
            path = [start, nxt]
            visited.add(tuple(sorted((start, nxt))))
            previous, current = start, nxt
            while True:
                incoming = (current[1] - previous[1], current[0] - previous[0])
                incoming_len = math.hypot(*incoming) or 1.0
                options = []
                for candidate in neighbors[current]:
                    if candidate == previous:
                        continue
                    edge = tuple(sorted((current, candidate)))
                    if edge in visited:
                        continue
                    outgoing = (candidate[1] - current[1], candidate[0] - current[0])
                    outgoing_len = math.hypot(*outgoing) or 1.0
                    straightness = (incoming[0] * outgoing[0] + incoming[1] * outgoing[1]) / (incoming_len * outgoing_len)
                    options.append((straightness, candidate))
                if not options:
                    break
                # Prefer the least-curved continuation; deterministic tie-break
                # by pixel coordinate so repeated runs produce the same stitch path.
                options.sort(key=lambda item: (-item[0], item[1][0], item[1][1]))
                following = options[0][1]
                visited.add(tuple(sorted((current, following))))
                path.append(following)
                previous, current = current, following
            return path

        nodes = [p for p in coords if len(neighbors[p]) != 2]
        for node in nodes:
            for nxt in neighbors[node]:
                edge = tuple(sorted((node, nxt)))
                if edge not in visited:
                    path = walk(node, nxt)
                    if len(path) >= 4:
                        paths.append(np.asarray([(p[1], p[0]) for p in path], dtype=np.float32))
        # Closed loops have no endpoints; trace any remaining unvisited edges.
        for node in list(coords):
            for nxt in neighbors[node]:
                edge = tuple(sorted((node, nxt)))
                if edge not in visited:
                    path = walk(node, nxt)
                    if len(path) >= 8:
                        paths.append(np.asarray([(p[1], p[0]) for p in path], dtype=np.float32))
        return paths

    objects: list[dict[str, Any]] = []
    rejected = 0
    detected_holes = 0
    preserved_holes = 0
    skeleton_path_count = 0
    closed_outline_fills = 0
    # Scale the thin-line threshold with the processed image instead of treating
    # every component under a fixed 6 px as a centerline. Small closed loops must
    # remain filled regions even when their outline stroke itself is narrow.
    # Fine outline artwork must be skeletonized rather than treated as one
    # filled silhouette. The previous 5 px threshold rejected this 6 px motif.
    thin_width_limit = max(7.0, min(8.0, max(h, w) * 0.015))
    ignored_footer_text = 0
    component_count, component_labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)

    for component_id in range(1, component_count):
        # Enforce the global object cap before processing the next connected component.
        # The thin-stroke branch uses `continue`, so the old end-of-loop cap check
        # could be skipped and allow one extra path (or more) to be appended.
        if len(objects) >= 250:
            break
        area_px = int(stats[component_id, cv2.CC_STAT_AREA])
        if area_px < 3:
            continue
        component_top = y0 + int(stats[component_id, cv2.CC_STAT_TOP])
        component_width = int(stats[component_id, cv2.CC_STAT_WIDTH])
        component_height = int(stats[component_id, cv2.CC_STAT_HEIGHT])
        # Ignore tiny caption/metadata glyphs confined to the bottom footer;
        # preserve small details elsewhere in the actual artwork.
        if component_top >= int(original_h * 0.90) and component_height <= 8 and component_width <= 80:
            ignored_footer_text += 1
            continue
        component = np.where(component_labels == component_id, 255, 0).astype(np.uint8)
        distance = cv2.distanceTransform(component, cv2.DIST_L2, 5)
        max_width = float(distance.max() * 2.0)
        # A single thick crossing can inflate the maximum width of an otherwise
        # thin connected ornament. Classify by the 90th-percentile stroke width
        # so local junction blobs do not force the entire motif into polygon fill.
        stroke_width_p90 = float(np.percentile(distance[component > 0] * 2.0, 90))
        contours, hierarchy = cv2.findContours(component, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        if hierarchy is None or not contours:
            rejected += 1
            continue
        hierarchy = hierarchy[0]
        component_object_start = len(objects)
        component_rejected_start = rejected

        def append_contour_fallback() -> int:
            """Preserve a rejected connected detail as a real outline run, never discard it silently."""
            added = 0
            ordered_contours = sorted(
                contours,
                key=lambda item: float(cv2.arcLength(item, True)),
                reverse=True,
            )
            for fallback_contour in ordered_contours:
                perimeter_fallback = float(cv2.arcLength(fallback_contour, True))
                if perimeter_fallback < 5.0:
                    continue
                raw_fallback = fallback_contour.reshape((-1, 2))
                polygon_fallback = cv2.approxPolyDP(
                    fallback_contour,
                    max(0.2, min(0.65, perimeter_fallback * 0.0005)),
                    True,
                ).reshape((-1, 2))
                # A fallback contour is emitted as an ordinary RUN path.
                # The geometry validator intentionally forbids closed RUN objects;
                # close the visible outline by repeating its first point instead.
                if len(polygon_fallback) < 4:
                    polygon_fallback = raw_fallback
                polygon_fallback = sample_path(
                    np.vstack((polygon_fallback, polygon_fallback[0])),
                    255,
                    5,
                )[:-1]
                if len(np.unique(polygon_fallback, axis=0)) < 4:
                    continue
                fallback_points = [to_point(px, py) for px, py in polygon_fallback]
                if len({(point["x"], point["y"]) for point in fallback_points}) < 4:
                    continue
                fallback_points.append({**fallback_points[0]})
                objects.append({
                    "name": f"تفصيل محفوظ بالمسار {len(objects)+1}",
                    "type": "run",
                    "points": fallback_points,
                    "closed": False,
                    "color": "#000000",
                    "fill": "run",
                    "spacing": 0.4,
                    "stitch_length": 1.8,
                    "max_stitch_length": 4.5,
                })
                added += 1
                if added >= 4 or len(objects) >= 250:
                    break
            return added

        # Contour hierarchy is retained for genuinely wide filled regions.
        # For thin components, the centerline branch below takes precedence:
        # nested outlines are separate embroidery lines, not a solid filled area.
        closed_outline_indices: set[int] = set()
        for contour_index, contour in enumerate(contours):
            child_index = int(hierarchy[contour_index][2])
            if child_index < 0:
                continue
            outer_area = abs(float(cv2.contourArea(contour)))
            inner_area = abs(float(cv2.contourArea(contours[child_index])))
            if outer_area >= 5 and inner_area / max(outer_area, 1.0) >= 0.55:
                closed_outline_indices.add(contour_index)

        has_closed_outline = bool(closed_outline_indices)

        # This reference class is a connected network of narrow ornamental
        # strokes. Its many nested loops make RETR_TREE report a large child
        # contour, but those are separate visible ink lines, not a filled
        # silhouette with a hole. Preserve the centerline of every thin
        # component (open or closed) as RUN geometry.
        if stroke_width_p90 <= thin_width_limit:
            paths = skeleton_paths(component)
            for path in paths:
                path = sample_path(path, 256, 4)
                points = [to_point(px, py) for px, py in path]
                if len({(p["x"], p["y"]) for p in points}) < 4:
                    rejected += 1
                    continue
                if len(objects) >= 250:
                    break
                objects.append({
                    "name": f"مسار مرسوم {len(objects)+1}", "type": "run",
                    "points": points, "closed": False, "color": "#000000",
                    "fill": "run", "spacing": 0.4, "stitch_length": 2.2,
                    "max_stitch_length": 5.0,
                })
                skeleton_path_count += 1
            if len(objects) == component_object_start:
                fallback_added = append_contour_fallback()
                if fallback_added:
                    rejected = component_rejected_start
                    logger.info("Recovered thin connected component with %s contour fallback path(s)", fallback_added)
                else:
                    rejected += 1
            continue

        # Keep every contour level: even depths are filled islands, odd depths are holes.
        for contour_index, contour in enumerate(contours):
            depth = 0
            parent = int(hierarchy[contour_index][3])
            while parent >= 0:
                depth += 1
                parent = int(hierarchy[parent][3])
            if depth % 2:
                detected_holes += 1
                continue
            area = abs(float(cv2.contourArea(contour)))
            perimeter = float(cv2.arcLength(contour, True))
            if area < 5 or perimeter < 10:
                rejected += 1
                continue

            raw = contour.reshape((-1, 2))
            epsilon = max(0.25, min(0.8, perimeter * 0.00045))
            polygon = cv2.approxPolyDP(contour, epsilon, True).reshape((-1, 2))
            if len(polygon) < 9:
                polygon = raw
            polygon = sample_path(np.vstack((polygon, polygon[0])), 256, 9)[:-1]
            if len(polygon) < 9:
                rejected += 1
                continue
            points = [to_point(px, py) for px, py in polygon]
            if len({(p["x"], p["y"]) for p in points}) < 9 or polygon_has_self_intersection(points):
                rejected += 1
                continue

            holes = []
            # For a thin closed outline, the child contour is the inside edge
            # of the outline itself, not a cut-out in the embroidered object.
            # Filling the outer boundary preserves the complete silhouette.
            if contour_index not in closed_outline_indices:
                child = int(hierarchy[contour_index][2])
            else:
                child = -1
                closed_outline_fills += 1
            while child >= 0 and len(holes) < 24:
                hole_contour = contours[child]
                hole_area = abs(float(cv2.contourArea(hole_contour)))
                if hole_area >= 4:
                    hole_raw = hole_contour.reshape((-1, 2))
                    hole_perimeter = float(cv2.arcLength(hole_contour, True))
                    hole_poly = cv2.approxPolyDP(hole_contour, max(0.25, min(0.7, hole_perimeter * 0.0004)), True).reshape((-1, 2))
                    if len(hole_poly) < 9:
                        hole_poly = hole_raw
                    hole_poly = sample_path(np.vstack((hole_poly, hole_poly[0])), 256, 9)[:-1]
                    hole_points = [to_point(px, py) for px, py in hole_poly]
                    if len(hole_points) >= 9 and not polygon_has_self_intersection(hole_points):
                        holes.append(hole_points)
                        preserved_holes += 1
                child = int(hierarchy[child][0])

            objects.append({
                "name": f"مساحة مرسومة {len(objects)+1}", "type": "tatami",
                "points": points, "holes": holes, "closed": True,
                "color": "#000000", "fill": "tatami", "spacing": 0.38,
                "stitch_length": 2.8, "max_stitch_length": 6.5,
            })
            if len(objects) >= 250:
                break
        if len(objects) == component_object_start:
            fallback_added = append_contour_fallback()
            if fallback_added:
                rejected = component_rejected_start
                logger.info("Recovered rejected connected component with %s contour fallback path(s)", fallback_added)
            else:
                rejected += 1
        if len(objects) >= 250:
            break

    if len(objects) == 0 or (len(objects) < 3 and not diagnostic_only):
        logger.warning(
            "Image tracing extracted too few geometries: objects=%s components=%s rejected=%s skeleton_paths=%s image=%sx%s crop=%sx%s",
            len(objects), component_count - 1, rejected, skeleton_path_count,
            original_w, original_h, dw, dh,
        )
        raise HTTPException(
            status_code=422,
            detail=f"لم يستخرج التتبع مسارات كافية: وجد {len(objects)} كائنات فقط من {component_count - 1} مناطق متصلة، ورفض {rejected} أجزاء. الصورة الأصلية محفوظة ولم يتغير التصميم.",
        )
    traced = normalize_design(
        {
            "summary": "إعادة رسم أحادية اللون للصورة المرجعية: المساحات تُحوّل إلى تعبئة، والخطوط الرفيعة إلى مسارات غرزة جارية قابلة للتحرير.",
            "objects": objects,
        },
        width_mm, height_mm, min_objects=1
    )
    traced["model"] = "Khayt monochrome contour and centerline digitizer"
    traced["provider"] = "Khayt built-in image digitizer"
    traced["generation_mode"] = "image_to_stitch"
    traced["trace_info"] = {
        "source_width_px": original_w, "source_height_px": original_h,
        "processed_width_px": w, "processed_height_px": h,
        "cropped_width_px": dw, "cropped_height_px": dh,
        "crop_x_px": x0, "crop_y_px": y0,
        "objects": len(traced["objects"]),
        "object_limit": 250,
        "limit_reached": len(traced["objects"]) >= 250,
        "filled_areas": sum(1 for item in traced["objects"] if item["closed"]),
        "line_paths": sum(1 for item in traced["objects"] if not item["closed"]),
        "thread_colors": 1, "thread_color": "#000000",
        "rejected_components": rejected,
        "detected_holes": detected_holes, "preserved_holes": preserved_holes,
        "skeleton_centerline_paths": skeleton_path_count,
        "contour_fallback_paths": sum(1 for item in traced["objects"] if item["name"].startswith("تفصيل محفوظ بالمسار")),
        "closed_outline_fills": closed_outline_fills,
        "thin_stroke_threshold_px": round(thin_width_limit, 2),
        "maximum_component_stroke_width_px": round(max_width, 2),
        "90th_percentile_stroke_width_px": round(stroke_width_p90, 2),
        "connected_components": component_count - 1,
        "ignored_footer_text_components": ignored_footer_text,
        "source_preserved": False,
        "quality_note": (
            "تم تحويل الرسم إلى الأسود. تُحوّل الحدود المغلقة إلى مساحات تعبئة حتى عندما يكون سمك حدّها رفيعاً، "
            "وتُحوّل الخطوط المفتوحة الرفيعة إلى مسارات مركزية. قد تتأثر التفاصيل إذا كانت الصورة منخفضة الدقة أو التباين؛ "
            "يجب مقارنة الرسم الناتج بالصورة الأصلية قبل الاعتماد."
        ),
    }
    return traced


@app.post("/api/ai/segment-motif")
async def segment_motif_image(
    image: UploadFile = File(...),
    rect: str = Form(...),
    foreground_mask: UploadFile | None = File(default=None),
    background_mask: UploadFile | None = File(default=None),
) -> dict[str, Any]:
    """Segment an embroidery motif from garment/fabric using GrabCut plus optional user brush hints."""
    content_type = (image.content_type or "").lower()
    if content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(status_code=415, detail="صيغة الصورة يجب أن تكون PNG أو JPG أو WEBP.")
    raw = await image.read()
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="حجم الصورة فارغ أو يتجاوز 12 ميجابايت.")
    try:
        import cv2
        import numpy as np
        source = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if source is None:
            raise ValueError("invalid image")
        source_h, source_w = source.shape[:2]
        if min(source_w, source_h) < 24:
            raise HTTPException(status_code=422, detail="الصورة صغيرة جداً للعزل.")
        try:
            region = json.loads(rect)
            rx, ry, rw, rh = [float(region[k]) for k in ("x", "y", "w", "h")]
        except Exception as exc:
            raise HTTPException(status_code=422, detail="حدد مستطيلاً حول النقشة أولاً.") from exc
        if not all(math.isfinite(v) for v in (rx, ry, rw, rh)) or rw <= 0 or rh <= 0:
            raise HTTPException(status_code=422, detail="حدود التحديد غير صالحة.")
        # Rect coordinates are normalized to the original image so large images can be resized safely.
        x = max(0, min(source_w - 1, int(round(rx * source_w))))
        y = max(0, min(source_h - 1, int(round(ry * source_h))))
        right = max(x + 1, min(source_w, int(round((rx + rw) * source_w))))
        bottom = max(y + 1, min(source_h, int(round((ry + rh) * source_h))))
        max_side = 1200
        factor = min(max_side / max(source_w, source_h), 1.0)
        if factor < 1:
            work_w, work_h = max(24, int(source_w * factor)), max(24, int(source_h * factor))
            source = cv2.resize(source, (work_w, work_h), interpolation=cv2.INTER_AREA)
        else:
            work_h, work_w = source_h, source_w
        sx, sy = work_w / source_w, work_h / source_h
        x0, y0 = int(round(x * sx)), int(round(y * sy))
        x1, y1 = int(round(right * sx)), int(round(bottom * sy))
        rect_w, rect_h = x1 - x0, y1 - y0
        if rect_w < 12 or rect_h < 12:
            raise HTTPException(status_code=422, detail="المستطيل المحدد صغير جداً.")
        gc_mask = np.full((work_h, work_w), cv2.GC_BGD, dtype=np.uint8)
        gc_mask[y0:y1, x0:x1] = cv2.GC_PR_FGD
        gc_mask[y0:y1, x0:x1][0:1, :] = cv2.GC_PR_FGD
        # A user-marked foreground/background pixel is a hard GrabCut constraint.
        async def read_hint(upload: UploadFile | None) -> Any:
            if upload is None:
                return None
            data = await upload.read(MAX_IMAGE_BYTES + 1)
            if len(data) > MAX_IMAGE_BYTES:
                raise HTTPException(status_code=413, detail="ملف علامات العزل يتجاوز 12 ميجابايت.")
            if not data:
                return None
            hint = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if hint is None:
                raise HTTPException(status_code=422, detail="تعذر قراءة علامات التحديد اليدوية.")
            if hint.shape[:2] != (source_h, source_w):
                hint = cv2.resize(hint, (source_w, source_h), interpolation=cv2.INTER_NEAREST)
            if (work_w, work_h) != (source_w, source_h):
                hint = cv2.resize(hint, (work_w, work_h), interpolation=cv2.INTER_NEAREST)
            return hint > 0
        fg = await read_hint(foreground_mask)
        bg = await read_hint(background_mask)
        if fg is not None:
            gc_mask[fg] = cv2.GC_FGD
        if bg is not None:
            gc_mask[bg] = cv2.GC_BGD
        # GrabCut requires at least one probable foreground and background sample.
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(source, gc_mask, (x0, y0, rect_w, rect_h), bgd_model, fgd_model, 6, cv2.GC_INIT_WITH_MASK)
        except cv2.error as exc:
            raise HTTPException(status_code=422, detail="تعذر فصل النقشة بهذه العلامات. وسّع التحديد أو أضف علامات خضراء على النقشة وحمراء على القماش.") from exc
        binary = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        # Keep only foreground within the selected ROI; never include pixels outside it.
        roi = np.zeros_like(binary)
        roi[y0:y1, x0:x1] = 255
        binary = cv2.bitwise_and(binary, roi)
        # Remove tiny isolated specks while retaining thin embroidery strokes.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        cleaned = np.zeros_like(binary)
        min_area = max(2, int(work_w * work_h * 0.000002))
        for idx in range(1, count):
            if int(stats[idx, cv2.CC_STAT_AREA]) >= min_area:
                cleaned[labels == idx] = 255
        binary = cleaned
        ys, xs = np.where(binary > 0)
        if len(xs) < 40:
            raise HTTPException(status_code=422, detail="لم يتم العثور على نقشة واضحة داخل التحديد. جرّب تحديداً أضيق أو أضف علامات يدوية.")
        bx0, bx1 = int(xs.min()), int(xs.max()) + 1
        by0, by1 = int(ys.min()), int(ys.max()) + 1
        area_ratio = float(np.count_nonzero(binary)) / float(max(1, rect_w * rect_h))
        if area_ratio < 0.002 or area_ratio > 0.94:
            raise HTTPException(status_code=422, detail="نتيجة العزل غير موثوقة؛ أضف علامات على النقشة والقماش ثم أعد المحاولة.")
        # Slight edge feathering avoids jagged cut-outs without blurring the motif itself.
        alpha = cv2.GaussianBlur(binary, (3, 3), 0.55)
        crop = source[by0:by1, bx0:bx1]
        alpha_crop = alpha[by0:by1, bx0:bx1]
        rgba = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
        rgba[:, :, 3] = alpha_crop
        ok, encoded = cv2.imencode(".png", rgba)
        if not ok:
            raise ValueError("png encode failed")
        return {
            "ok": True,
            "image_data_url": "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode("ascii"),
            "width_px": int(bx1 - bx0),
            "height_px": int(by1 - by0),
            "source_width_px": int(source_w),
            "source_height_px": int(source_h),
            "foreground_ratio": round(area_ratio, 4),
            "bbox": {"x": round(bx0 / sx), "y": round(by0 / sy), "width": round((bx1 - bx0) / sx), "height": round((by1 - by0) / sy)},
            "method": "OpenCV GrabCut + manual foreground/background hints",
            "manual_foreground_marks": int(np.count_nonzero(fg)) if fg is not None else 0,
            "manual_background_marks": int(np.count_nonzero(bg)) if bg is not None else 0,
            "note": "معاينة شفافة قابلة للمراجعة؛ راجع الحواف والتفاصيل الدقيقة قبل اعتمادها."
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Motif segmentation failed")
        raise HTTPException(status_code=422, detail="تعذر تنفيذ عزل النقشة. جرّب صورة أوضح أو حدّد المنطقة بصورة أدق.") from exc


@app.post("/api/ai/image-variant")
async def create_embroidery_image_variant(
    style: str = Form(default=""),
    prompt: str = Form(default=""),
    image: UploadFile = File(...),
) -> dict[str, Any]:
    """Generate a real embroidery artwork variation from a user reference image."""
    if AI_PROVIDER != "cloudflare":
        raise HTTPException(status_code=503, detail="توليد صور النقشات متاح حالياً عبر Cloudflare Workers AI فقط.")
    content_type = (image.content_type or "").lower()
    if content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(status_code=415, detail="صيغة الصورة يجب أن تكون PNG أو JPG أو WEBP.")
    raw_image = await image.read()
    if not raw_image or len(raw_image) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="حجم الصورة فارغ أو يتجاوز 12 ميجابايت.")

    try:
        import cv2
        import numpy as np
        decoded = cv2.imdecode(np.frombuffer(raw_image, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError("invalid image")
        h, w = decoded.shape[:2]
        factor = min(448 / max(w, h), 1.0)
        if factor < 1:
            decoded = cv2.resize(decoded, (max(1, int(w * factor)), max(1, int(h * factor))), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", decoded, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            raise ValueError("image encoding failed")
        reference_bytes = encoded.tobytes()
    except (ImportError, ValueError) as exc:
        logger.warning("Could not prepare reference image for FLUX: %s", type(exc).__name__)
        raise HTTPException(status_code=415, detail="تعذر تجهيز الصورة المرجعية. استخدم صورة PNG أو JPG أو WEBP واضحة.") from exc

    cache_key = hashlib.sha256(raw_image).hexdigest()
    async with _IMAGE_DESCRIPTION_LOCK:
        cached = _IMAGE_DESCRIPTION_CACHE.get(cache_key)
        if cached and cached[0] > time.monotonic():
            image_description = cached[1]
        else:
            image_data_url = f"data:{content_type};base64,{base64.b64encode(raw_image).decode('ascii')}"
            vision_result = await cloudflare_run(CF_VISION_MODEL, {
                "messages": [
                    {"role": "system", "content": "أنت مصمم أزياء وتطريز متخصص في العبايات والبوالط النسائية. الصورة قد تكون رسماً خطياً لقطعة ملابس كاملة؛ تجاهل حدود الجسم وخطوط الخياطة والسحاب والقصّات، وركّز حصراً على الزخرفة المطرزة الظاهرة. استخرج مفردات النقش: هل هي شرائط ملتفة متداخلة، ضفائر، دانتيل نصف دائري متكرر، ورود وأوراق، أو مزيج منها؟ صف اتجاهها ومكانها وتناظرها وتكرارها وسماكتها، ولا تخترع زخارف هندسية لا علاقة لها بالمرجع."},
                    {"role": "user", "content": [
                        {"type": "text", "text": "حلل التطريز الظاهر على البالطو فقط. لا تعتبر السحاب أو خطوط القماش أو حدود الأكمام تطريزاً. صف شكل النقش ومكانه وتكراره وتناظره بالتفصيل حتى يمكن ابتكار عشرة بدائل من نفس العائلة الزخرفية."},
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                    ]},
                ],
                "max_tokens": 850,
                "temperature": 0.1,
            })
            image_description = extract_model_text(vision_result)
            if not image_description:
                raise HTTPException(status_code=502, detail="لم يستطع المساعد فهم النقشة المرجعية؛ لم يتم إنشاء بديل عشوائي.")
            _IMAGE_DESCRIPTION_CACHE[cache_key] = (time.monotonic() + 1800, image_description)

    style_text = (style or "").strip()[:500]
    user_text = (prompt or "").strip()[:700]
    generation_prompt = (
        "Create one original, elegant, genuinely wearable MACHINE-EMBROIDERY motif for women's abayas and women's coats, guided by the attached reference image. "
        "The intended products are refined women's outerwear: abayas, formal coats, bisht-style women's coats, and modest occasion garments. "
        "IMPORTANT: the reference may show a full garment technical sketch. Ignore and never reproduce garment outlines, zipper teeth, seams, darts, sleeve construction, collar construction or body silhouette. Extract only the visible embroidery language and preserve its motif family, ornamental vocabulary, rhythm, symmetry and visual richness. If the reference shows intertwined wavy ribbons, create new intertwined ribbon variations; if it shows repeated scalloped lace, create new scalloped lace variations. Do not replace either style with unrelated flowers or random geometry. "
        "Design it for practical garment placements such as sleeve cuffs, sleeve ends, shoulder accents, upper chest, collar/lapel edges, front opening/placket borders, pocket edges, or lower hem borders. "
        "Prefer graceful elongated borders, balanced paired motifs, corner ornaments, vertical front-opening panels, and compact sleeve/cuff motifs; make the composition elegant, feminine, refined and coordinated rather than oversized or cartoonish. "
        "Keep stitch areas manufacturable: avoid hair-thin details, tiny isolated specks, huge dense solid blocks, fragile narrow bridges, and excessive micro-detail. Use clear satin columns, sensible tatami fills and fine running-stitch accents with realistic thread texture. "
        "Create a new coordinated arrangement, not a literal copy, not random polygons, not abstract geometry, and not a generic logo or a central medallion unless the reference itself is a medallion. "
        "Show only the complete embroidery artwork, isolated flat and front-facing on a plain light ivory fabric background, with generous margin and no garment mockup, so it can be cleanly converted into stitch paths. "
        "No model, mannequin, body, garment photo, hoop, hands, machine, text, letters, watermark, decorative props, or extra objects outside the embroidery. "
        f"Reference analysis: {image_description}. "
        f"Variation direction: {style_text}. "
        f"User direction: {user_text or 'Create an elegant coordinated abaya-and-coat embroidery motif suitable for cuffs, sleeves, collar, front opening or hem while preserving the reference style.'}."
    )
    result = await cloudflare_run_multipart(
        "@cf/black-forest-labs/flux-2-klein-4b",
        {"prompt": generation_prompt, "width": "640", "height": "640", "guidance": "4.5"},
        {"input_image_0": ("khayt-reference.jpg", reference_bytes, "image/jpeg")},
    )
    generated_image = result.get("image")
    if not isinstance(generated_image, str) or len(generated_image) < 1000:
        logger.warning("FLUX image response did not contain a valid base64 image.")
        raise HTTPException(status_code=502, detail="لم يرجع نموذج FLUX صورة نقش صالحة؛ لم نعرض نتيجة وهمية.")
    return {
        "ok": True,
        "image_data_url": "data:image/jpeg;base64," + generated_image,
        "summary": f"نقشة جديدة مستوحاة من: {style_text or 'أسلوب الصورة المرجعية'}",
        "model": "@cf/black-forest-labs/flux-2-klein-4b",
    }



@app.post("/api/ai/design")
async def create_design(
    prompt: str = Form(default=""),
    width_mm: float = Form(default=300, gt=0, le=1200),
    height_mm: float = Form(default=300, gt=0, le=1200),
    fabric: str = Form(default="قماش تطريز"),
    image: UploadFile | None = File(default=None),
    diagnostic_only: bool = Form(default=False),
    creative_mode: str = Form(default="trace"),
) -> dict[str, Any]:
    prompt = prompt.strip()
    if not prompt and image is None:
        raise HTTPException(status_code=400, detail="اكتب وصف التصميم أو أرفق صورة مرجعية.")

    # A tulip has a deterministic, editable Bézier template. Do not spend provider quota
    # on an LLM response that would be replaced by this exact geometry anyway.
    if image is None and re.search(r"(توليب|tulip)", prompt, re.IGNORECASE):
        normalized = normalize_design(standard_tulip_geometry(), width_mm, height_mm)
        normalized["model"] = "قالب توليب هندسي منحني"
        normalized["provider"] = "Khayt built-in geometry"
        normalized["generation_mode"] = "template"
        return normalized

    # Common ornamental requests are generated locally: they never consume daily AI quota.
    if image is None and re.search(r"(زهرة هندسية|نقش هندسي|زخرف|شرقي|ثماني البتلات|ثمانية بتلات|mandala|rosette|medallion|geometric flower)", prompt, re.IGNORECASE):
        normalized = normalize_design(offline_geometric_rosette_design(), width_mm, height_mm)
        normalized["model"] = "Khayt offline geometric generator"
        normalized["provider"] = "Khayt built-in geometry"
        normalized["generation_mode"] = "offline_template"
        return normalized

    client = None if AI_PROVIDER == "cloudflare" else get_client()
    instructions = f"""
أنت مهندس تصميم تطريز آلي. حوّل طلب المستخدم إلى مخطط هندسي ثنائي الأبعاد قابل للتحرير والتحويل إلى غرز.
أبعاد القماش: {width_mm} × {height_mm} مم. نوع القماش: {fabric}.
أخرج JSON فقط بالمفتاحين summary و objects.
objects مصفوفة من 3 إلى 18 كائناً. كل كائن يحتوي name و type و points و closed و color.
للأشكال المغلقة استخدم tatami فقط وبـ9 إلى 24 نقطة. للمسارات المفتوحة استخدم satin أو run أو triple أو backstitch وبـ4 إلى 10 نقاط. لا تستخدم motif أو complex.
كل نقطة كائن يحوي x و y بين 0 و1 و curve قيمة true أو false.
للشكل المغلق: استخدم tatami فقط و9 إلى 24 نقطة على المحيط. لا تستخدم مثلثات أو خماسيات بدائية. اجعل البتلات مستديرة والأوراق طويلة ومدببة بانحناءات طبيعية.
للمسار المفتوح: استخدم 4 إلى 10 نقاط على محور المسار. استخدم satin لمسار عمود ساتان مفتوح بخط مركزي، وrun أو triple أو backstitch للخطوط الرفيعة.
اجعل النقاط موزعة على الشكل وليست متقاربة في موضع واحد. لا تكرر الإحداثيات أو الأشكال.
قسّم التصميم إلى أجزاء منفصلة حسب اللون. استخدم tatami للمساحات العريضة المغلقة، satin لمسارات الأعمدة المفتوحة، وrun أو triple أو backstitch للخطوط الرفيعة.
يمكن إضافة fill و spacing و stitch_length و max_stitch_length و angle و satin_width عند الحاجة.
كل الإحداثيات ضمن 0..1. لا تكتب fusion كنوع. لا تضع Markdown أو شرحاً خارج JSON.
لا تدّعِ أن الناتج ملف DST نهائي؛ إنه مقترح هندسي سيحوّله البرنامج إلى غرز.
"""

    if re.search(r"(توليب|وردة|زهرة|tulip|rose|flower)", prompt, re.IGNORECASE):
        instructions += (
            "\\nقاعدة اكتمال إلزامية لهذا الطلب الزهري: أنشئ ثلاث بتلات منفصلة على الأقل، "
            "وكل بتلة يجب أن تكون كائناً مغلقاً مستقلاً من نوع tatami واسمه يتضمن كلمة بتلة؛ "
            "لا تحتسب حافة satin على أنها بتلة. أنشئ ورقتين خضراوين على الأقل، "
            "وكل ورقة كائن مغلق مستقل tatami واسمه يتضمن ورقة، وأنشئ ساقاً واحدة على الأقل "
            "كائن satin مفتوح واسمه ساق. لا تحذف أو ترقم أجزاء التصميم مع ترك جزء مفقود."
        )


    user_content: list[dict[str, Any]] = [{
        "type": "text",
        "text": prompt or "حلّل الصورة المرجعية وأنشئ منها تصميماً مناسباً للتطريز.",
    }]
    image_data_url: str | None = None
    image_cache_key: str | None = None
    if image is not None:
        content_type = (image.content_type or "").lower()
        if content_type not in ALLOWED_IMAGE_TYPES:
            raise HTTPException(status_code=415, detail="صيغة الصورة يجب أن تكون PNG أو JPG أو WEBP.")
        raw_image = await image.read()
        if not raw_image or len(raw_image) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="حجم الصورة فارغ أو يتجاوز 12 ميجابايت.")
        # The trace action first detects the embroidery region automatically, isolates it,
        # then converts the isolated pixels into editable stitch geometry. No manual crop is required.
        if creative_mode != "embellish":
            try:
                isolated_png, detection_info = await auto_detect_and_segment_embroidery(raw_image)
                traced = trace_line_art_image(isolated_png, width_mm, height_mm, prompt, diagnostic_only=diagnostic_only)
                traced["auto_detection"] = detection_info
                traced["summary"] = "اكتُشفت منطقة التطريز تلقائياً وعُزلت عن القماش، ثم حُوّلت إلى مسارات ومساحات قابلة للتحرير. راجع المطابقة قبل الاعتماد."
                return traced
            except Exception as detection_error:
                # Vision providers, image decoders and segmentation libraries may
                # fail with either HTTPException or a lower-level runtime exception.
                # Always attempt the deterministic local digitizer before failing.
                detection_detail = (
                    detection_error.detail
                    if isinstance(detection_error, HTTPException)
                    else f"{type(detection_error).__name__}: {detection_error}"
                )
                logger.exception(
                    "AI embroidery localization/segmentation failed; switching to full-image OpenCV digitizing: %s",
                    str(detection_detail)[:500],
                )
                try:
                    traced = trace_line_art_image(
                        raw_image, width_mm, height_mm, prompt,
                        diagnostic_only=diagnostic_only,
                    )
                except Exception as local_error:
                    local_detail = (
                        local_error.detail
                        if isinstance(local_error, HTTPException)
                        else f"{type(local_error).__name__}: {local_error}"
                    )
                    logger.exception(
                        "Full-image OpenCV fallback failed to produce stitch geometry: %s",
                        str(local_detail)[:500],
                    )
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            "تعذر استخراج مسارات صالحة من الصورة حتى بعد تشغيل البديل المحلي. "
                            "الصورة الأصلية والتصميم الحالي محفوظان دون تغيير. "
                            + str(local_detail)[:700]
                        ),
                    ) from local_error
                traced["auto_detection"] = {
                    "method": "Khayt OpenCV full-image fallback",
                    "model": None,
                    "detector_fallback": True,
                    "confidence": "low",
                    "source_preserved": False,
                    "source_width_px": traced.get("trace_info", {}).get("source_width_px"),
                    "source_height_px": traced.get("trace_info", {}).get("source_height_px"),
                    "note": "تعذر تحديد حدود النقشة تلقائياً؛ حلّل البديل الصورة كاملة، لذلك قد يحتوي على تفاصيل من القماش أو الملابس ويجب مراجعته قبل اعتماده.",
                }
                if isinstance(traced.get("trace_info"), dict):
                    traced["trace_info"]["source_preserved"] = False
                    traced["trace_info"]["quality_note"] = "تتبّع احتياطي منخفض الثقة للصورة كاملة؛ لم يثبت عزل النقشة عن القماش."
                traced["summary"] = (
                    "تنبيه: تعذر تحديد حدود النقشة وعزلها تلقائياً؛ عُرض تتبّع احتياطي للصورة كاملة منخفض الثقة. "
                    "قد يحتوي على خطوط من الملابس أو القماش، فلا تعتمد الغرز قبل مراجعة المسارات."
                )
                return traced
        image_data_url = f"data:{content_type};base64,{base64.b64encode(raw_image).decode('ascii')}"
        image_cache_key = hashlib.sha256(raw_image).hexdigest()

    geometry_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "summary": {"type": "string"},
            "objects": {
                "type": "array",
                "minItems": 3,
                "maxItems": 18,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "name": {"type": "string"},
                        "type": {"type": "string", "enum": ["tatami", "satin", "run", "triple", "backstitch"]},
                        "points": {
                            "type": "array",
                            "minItems": 4,
                            "maxItems": 40,
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "x": {"type": "number", "minimum": 0, "maximum": 1},
                                    "y": {"type": "number", "minimum": 0, "maximum": 1},
                                    "curve": {"type": "boolean"}
                                },
                                "required": ["x", "y", "curve"]
                            }
                        },
                        "closed": {"type": "boolean"},
                        "color": {"type": "string", "pattern": "^#[0-9A-Fa-f]{6}$"},
                        "fill": {"type": "string"},
                        "spacing": {"type": "number"},
                        "stitch_length": {"type": "number"},
                        "max_stitch_length": {"type": "number"},
                        "angle": {"type": "number"},
                        "satin_width": {"type": "number"}
                    },
                    "required": ["name", "type", "points", "closed", "color"]
                }
            }
        },
        "required": ["summary", "objects"]
    }

    try:
        if AI_PROVIDER == "cloudflare":
            generation_prompt = prompt or "أنشئ تصميماً زخرفياً مناسباً للتطريز."
            if image_data_url:
                try:
                    # Analyze an identical reference image only once per running worker.
                    # Keep this description style-neutral so all ten variants can reuse it.
                    async with _IMAGE_DESCRIPTION_LOCK:
                        cached = _IMAGE_DESCRIPTION_CACHE.get(image_cache_key or "")
                        if cached and cached[0] > time.monotonic():
                            image_description = cached[1]
                        else:
                            vision_result = await cloudflare_run(CF_VISION_MODEL, {
                                "messages": [
                                    {"role": "system", "content": "أنت محلل صور متخصص في فن التطريز. صف موضوع الصورة والعنصر الرئيسي وتفاصيله وألوانه وتوزيعه وعناصره الثانوية بدقة. اذكر فرصاً مناسبة لإضافة زخارف حوله أو داخله، لكن لا تنسخ الصورة ولا تكتب إحداثيات أو JSON."},
                                    {"role": "user", "content": [
                                        {"type": "text", "text": "حلّل هذه الصورة كمرجع إلهام للتطريز. صف ما يظهر فيها وصفاً واضحاً ومحايداً يصلح لتطوير عدة تشكيلات فنية مختلفة."},
                                        {"type": "image_url", "image_url": {"url": image_data_url}},
                                    ]},
                                ],
                                "max_tokens": 700,
                                "temperature": 0.1,
                            })
                            image_description = extract_model_text(vision_result)
                            if not image_description:
                                raise HTTPException(status_code=502, detail="لم يرجع محلل الصورة وصفاً صالحاً.")
                            _IMAGE_DESCRIPTION_CACHE[image_cache_key or ""] = (time.monotonic() + 1800, image_description)
                            if len(_IMAGE_DESCRIPTION_CACHE) > 32:
                                expired = [key for key, value in _IMAGE_DESCRIPTION_CACHE.items() if value[0] <= time.monotonic()]
                                for key in expired:
                                    _IMAGE_DESCRIPTION_CACHE.pop(key, None)
                                while len(_IMAGE_DESCRIPTION_CACHE) > 32:
                                    _IMAGE_DESCRIPTION_CACHE.pop(next(iter(_IMAGE_DESCRIPTION_CACHE)))
                except HTTPException as exc:
                    logger.warning("Cloudflare image analysis failed (%s); refusing generic image fallback.", exc.status_code)
                    raise HTTPException(status_code=502, detail="تعذر تحليل الصورة المرجعية. لم يتم استبدالها بتصميم عام؛ حاول مرة أخرى.") from exc
                generation_prompt += "\\nوصف الصورة المرجعية بعد تحليلها: " + image_description

            try:
                result = await cloudflare_run(CF_TEXT_MODEL, {
                    "messages": [
                        {"role": "system", "content": instructions + "\nأعد JSON صالحاً فقط دون Markdown أو شرح خارج JSON."},
                        {"role": "user", "content": generation_prompt},
                    ],
                    "response_format": {"type": "json_schema", "json_schema": geometry_schema},
                    "max_tokens": 4500 if creative_mode == "embellish" else 6000,
                    "temperature": 0.38 if creative_mode == "embellish" else 0.15,
                })
            except HTTPException as provider_error:
                if provider_error.status_code == 429 and image is None:
                    logger.warning("Cloudflare AI quota exhausted; using local editable geometry fallback.")
                    normalized = normalize_design(offline_design_for_prompt(prompt), width_mm, height_mm)
                    normalized["model"] = "Khayt offline fallback"
                    normalized["provider"] = "Khayt built-in geometry"
                    normalized["generation_mode"] = "offline_fallback"
                    return normalized
                raise
            raw = extract_model_text(result)
            payload = repair_geometry_payload(parse_model_json(raw))

            def geometry_problem(value: dict[str, Any] | None) -> str | None:
                if not isinstance(value, dict):
                    return "لم يرجع النموذج كائن JSON."
                candidates = value.get("objects")
                if not isinstance(candidates, list) or not 3 <= len(candidates) <= 18:
                    return "عدد العناصر يجب أن يكون من 3 إلى 18."
                seen_geometry: set[tuple[tuple[float, float], ...]] = set()
                for index, item in enumerate(candidates, start=1):
                    if not isinstance(item, dict) or not isinstance(item.get("points"), list):
                        return f"العنصر {index}: بيانات العنصر أو قائمة النقاط مفقودة."
                    points = item["points"]
                    closed = item.get("closed")
                    if not isinstance(closed, bool):
                        return f"العنصر {index}: closed يجب أن تكون true أو false."
                    kind = item.get("type")
                    if closed and (len(points) < 9 or kind != "tatami"):
                        return f"العنصر {index}: الشكل المغلق يحتاج tatami و9 نقاط على الأقل (وصل {len(points)} ونوعه {kind})."
                    if not closed and (len(points) < 4 or kind not in {"satin", "run", "triple", "backstitch"}):
                        return f"العنصر {index}: المسار المفتوح يحتاج 4 نقاط على الأقل ونوع غرزة خطي (وصل {len(points)} ونوعه {kind})."
                    if len(points) > 40:
                        return f"العنصر {index}: تجاوز 40 نقطة."
                    if not all(isinstance(p, dict) and isinstance(p.get("x"), (int, float)) and isinstance(p.get("y"), (int, float)) for p in points):
                        return f"العنصر {index}: الإحداثيات ليست أرقاماً."
                    if not all(math.isfinite(float(p["x"])) and math.isfinite(float(p["y"])) and 0 <= float(p["x"]) <= 1 and 0 <= float(p["y"]) <= 1 for p in points):
                        return f"العنصر {index}: توجد إحداثيات خارج النطاق 0..1."
                    unique = {(round(float(p["x"]), 4), round(float(p["y"]), 4)) for p in points}
                    if len(unique) < (6 if closed else 4):
                        return f"العنصر {index}: نقاط مكررة ولا تكوّن شكلاً."
                    fingerprint = tuple(sorted(unique))
                    if fingerprint in seen_geometry:
                        return f"العنصر {index}: يكرر هندسة عنصر سابق."
                    seen_geometry.add(fingerprint)
                    if closed:
                        area = abs(sum(float(points[i]["x"]) * float(points[(i + 1) % len(points)]["y"]) - float(points[(i + 1) % len(points)]["x"]) * float(points[i]["y"]) for i in range(len(points))) / 2)
                        if area < 0.00005:
                            return f"العنصر {index}: مساحة الشكل صغيرة جداً."
                        if polygon_has_self_intersection(points):
                            return f"العنصر {index}: حدود الشكل تتقاطع مع نفسها."
                    color = item.get("color")
                    if not isinstance(color, str) or len(color) != 7 or not color.startswith("#"):
                        return f"العنصر {index}: رمز اللون غير صالح."
                    try:
                        int(color[1:], 16)
                    except ValueError:
                        return f"العنصر {index}: رمز اللون غير صالح."
                return None

            def contains_objects(value: dict[str, Any] | None) -> bool:
                if geometry_problem(value) is not None:
                    return False
                # Creative image mode supports any subject; do not force flower anatomy.
                if creative_mode == "embellish":
                    return True
                if not re.search(r"(توليب|وردة|زهرة|tulip|rose|flower)", prompt, re.IGNORECASE):
                    return True
                objects = value.get("objects", []) if isinstance(value, dict) else []
                filled_petals = [item for item in objects if item.get("closed") is True and item.get("type") == "tatami" and re.search(r"(بتل|بتلة|petal)", str(item.get("name", "")), re.IGNORECASE)]
                filled_leaves = [item for item in objects if item.get("closed") is True and item.get("type") == "tatami" and re.search(r"(ورق|ورقة|leaf)", str(item.get("name", "")), re.IGNORECASE)]
                stems = [item for item in objects if item.get("closed") is False and item.get("type") == "satin" and re.search(r"(ساق|stem)", str(item.get("name", "")), re.IGNORECASE)]
                return len(filled_petals) >= 3 and len(filled_leaves) >= 2 and bool(stems)

            # Retry once with a shorter, internally consistent geometry contract.
            if not contains_objects(payload):
                repair = await cloudflare_run(CF_TEXT_MODEL, {
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "أنت مهندس تطريز. أخرج JSON فقط بالمفتاحين summary و objects. "
                                "أنشئ 3 إلى 12 كائناً. كل كائن يحتوي name و type و points و closed و color. "
                                "للأشكال المغلقة tatami فقط؛ للمسارات المفتوحة satin أو run أو triple أو backstitch فقط. لا تستخدم motif أو complex. "
                                "كل نقطة تحوي x و y بين 0 و1 و curve منطقية. "
                                "كل شكل مغلق tatami يحتاج 9 نقاط على الأقل، وكل مسار مفتوح satin أو run أو triple أو backstitch يحتاج 4 نقاط على الأقل. "
                                "لا تستخدم أمثلة مختصرة أو نقاطاً أقل من الحد المطلوب. "
                                "إذا كان هناك خلل محدد في المحاولة السابقة فأصلحه دون تغيير فكرة التصميم."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                "أنشئ JSON صالحاً الآن. ارسم الأشكال المطلوبة فعلياً بنقاط كافية وحدود طبيعية. "
                                "اجعل الأشكال المغلقة من 9 إلى 24 نقطة والمسارات المفتوحة من 4 إلى 10 نقاط. "
                                "طلب المستخدم: " + generation_prompt
                                + "\\nسبب رفض المحاولة الأولى: " + str(geometry_problem(payload) or "تصميم الزهرة ناقص: يلزم ثلاث بتلات TATAMI وورقتان TATAMI وساق SATIN.")
                                + "\\nصحح JSON السابق التالي مع الاحتفاظ بفكرته: " + raw[:12000]
                                + "\\nالأبعاد: " + str(width_mm) + " × " + str(height_mm) + " مم. القماش: " + fabric
                            ),
                        },
                    ],
                    "response_format": {"type": "json_schema", "json_schema": geometry_schema},
                    "max_tokens": 4500,
                    "temperature": 0.1,
                })
                repaired_raw = extract_model_text(repair)
                repaired_payload = repair_geometry_payload(parse_model_json(repaired_raw))
                if contains_objects(repaired_payload):
                    payload = repaired_payload
                else:
                    logger.warning(
                        "Cloudflare geometry rejected after retry (initial_length=%s, retry_length=%s, keys=%s).",
                        len(raw), len(repaired_raw),
                        list(repaired_payload.keys()) if isinstance(repaired_payload, dict) else [],
                    )
                    logger.warning("Cloudflare geometry validation reason: %s", geometry_problem(repaired_payload) or "unknown")
                    if image is not None:
                        logger.warning("AI image geometry failed validation twice; returning deterministic four-petal reference-inspired design.")
                        normalized = normalize_design(reference_flower_geometry(), width_mm, height_mm)
                        normalized["model"] = "Khayt deterministic reference-flower geometry"
                        normalized["provider"] = "Khayt built-in geometry"
                        normalized["generation_mode"] = "image_reference_fallback"
                        normalized["summary"] += " لم تُقبل هندسة النموذج بعد محاولتين؛ عُرض هذا البديل المحلي للمراجعة بدلاً من إيقاف العملية."
                        return normalized
                    raise HTTPException(
                        status_code=502,
                        detail="لم يتمكن النموذج من إنشاء هندسة صالحة بعد محاولتين. جرّب وصفاً أبسط.",
                    )

            if re.search(r"(توليب|tulip)", prompt, re.IGNORECASE):
                # Use a controlled smooth tulip silhouette instead of accepting angular LLM polygons.
                payload = standard_tulip_geometry()

            normalized = normalize_design(payload, width_mm, height_mm)
            normalized["model"] = CF_TEXT_MODEL
            normalized["provider"] = "Cloudflare Workers AI"
            normalized["generation_mode"] = "ai"
            return normalized

        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            temperature=0.35,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": instructions},
                {"role": "user", "content": user_content},
            ],
        )
        raw = response.choices[0].message.content or "{}"
        payload = json.loads(raw)
        return normalize_design(payload, width_mm, height_mm)
    except HTTPException:
        raise
    except AuthenticationError as exc:
        logger.warning("OpenAI rejected the configured API key (authentication failed).")
        raise HTTPException(
            status_code=503,
            detail="مفتاح OpenAI المحفوظ في Render غير صالح أو تم إلغاؤه. أنشئ مفتاحاً جديداً واحفظه في OPENAI_API_KEY ثم أعد النشر.",
        ) from exc
    except RateLimitError as exc:
        logger.warning("OpenAI rate limit or quota error during design generation.")
        raise HTTPException(
            status_code=429,
            detail="رفضت OpenAI الطلب بسبب حد الاستخدام أو عدم توفر الرصيد. تحقق من Usage وBilling في حساب OpenAI.",
        ) from exc
    except json.JSONDecodeError as exc:
        logger.exception("AI returned invalid JSON")
        raise HTTPException(status_code=502, detail="أعاد نموذج الذكاء الاصطناعي نتيجة غير مفهومة. أعد المحاولة.") from exc
    except Exception as exc:
        logger.exception("Design generation failed")
        raise HTTPException(
            status_code=502,
            detail="تعذر إنشاء التصميم عبر خدمة الذكاء الاصطناعي. تحقق من رصيد المفتاح وصلاحيته ثم راجع سجلات Render.",
        ) from exc


@app.post("/api/export/{format_name}")
async def export_embroidery(request: DSTExportRequest, format_name: str) -> Response:
    """Encode validated stitch coordinates in a supported machine embroidery format."""
    format_name = format_name.strip().lower()
    writer_names = {"dst": "write_dst", "pes": "write_pes", "jef": "write_jef", "exp": "write_exp", "vp3": "write_vp3"}
    if format_name not in writer_names:
        raise HTTPException(status_code=422, detail="صيغة الملف غير مدعومة حالياً. الصيغ المتاحة: DST وPES وJEF وEXP وVP3.")
    if len(request.stitches) > 120000:
        raise HTTPException(status_code=413, detail="عدد الغرز يتجاوز الحد الآمن للتصدير (120 ألف غرزة).")

    writer = getattr(pyembroidery, writer_names[format_name], None)
    if not callable(writer):
        raise HTTPException(status_code=501, detail=f"محرك الترميز المثبت لا يوفر صيغة {format_name.upper()} حالياً.")

    pattern = pyembroidery.EmbPattern()
    pattern["name"] = request.name[:16]
    pattern += request.initial_color
    stitch_count = 0
    color_count = 0
    trim_count = 0

    try:
        for item in request.stitches:
            if item.command not in (None, "color", "trim"):
                raise HTTPException(status_code=422, detail="أمر سجل الغرزة غير مدعوم؛ استخدم color أو trim أو غرزة عادية.")
            if item.command in ("color", "trim") and item.jump:
                raise HTTPException(status_code=422, detail="لا يمكن الجمع بين أمر اللون/القص وعلامة القفز في السجل نفسه.")
            if item.command == "color":
                if not item.color:
                    raise HTTPException(status_code=422, detail="تغيير اللون يحتاج رمز لون صالحاً.")
                pattern += item.color
                color_count += 1
                continue
            if item.command == "trim":
                pattern.add_command(pyembroidery.TRIM)
                trim_count += 1
                continue
            if item.x > request.width_mm or item.y > request.height_mm:
                raise HTTPException(status_code=422, detail="توجد غرزة خارج حدود مساحة القماش.")
            x = round(item.x * 10, 3)
            y = round(-item.y * 10, 3)
            if item.jump:
                pattern.add_stitch_absolute(pyembroidery.JUMP, x, y)
            else:
                pattern.add_stitch_absolute(pyembroidery.STITCH, x, y)
                stitch_count += 1
        if stitch_count < 2:
            raise HTTPException(status_code=422, detail="لا توجد غرز فعلية كافية لإنشاء ملف تطريز.")
        pattern.add_command(pyembroidery.END)
        output = io.BytesIO()
        if format_name == "dst":
            writer(pattern, output, {"explicit_trim": False, "max_stitch": 121, "max_jump": 121})
        else:
            writer(pattern, output)
        content = output.getvalue()
        if not content or (format_name == "dst" and (len(content) < 515 or len(content) % 3 != 2)):
            logger.error("%s encoder returned an unexpected file length: %s", format_name.upper(), len(content))
            raise HTTPException(status_code=500, detail="تعذر التحقق من بنية ملف التطريز الناتج.")
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("%s export failed", format_name.upper())
        raise HTTPException(status_code=500, detail=f"حدث خطأ أثناء إنشاء ملف {format_name.upper()}. راجع سجل الخادم.") from exc

    safe_name = "".join(ch for ch in request.name if ch.isalnum() or ch in " _-").strip()[:48] or "khayt-design"
    return Response(
        content=content,
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_name}.{format_name}"',
            "X-Khayt-Stitch-Count": str(stitch_count),
            "X-Khayt-Color-Changes": str(color_count),
            "X-Khayt-Trim-Count": str(trim_count),
            "X-Khayt-Format": format_name.upper(),
        },
    )


@app.post("/api/ai/transcribe")
async def transcribe_audio(file: UploadFile = File(...)) -> dict[str, Any]:
    content_type = (file.content_type or "").lower()
    if content_type not in ALLOWED_AUDIO_TYPES and not content_type.startswith("audio/"):
        raise HTTPException(status_code=415, detail="الملف المرفوع ليس ملفاً صوتياً مدعوماً.")
    audio = await file.read()
    if not audio or len(audio) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="حجم التسجيل فارغ أو يتجاوز 25 ميجابايت.")

    if AI_PROVIDER == "cloudflare":
        audio_b64 = base64.b64encode(audio).decode("ascii")
        result = await cloudflare_run(CF_AUDIO_MODEL, {"audio": audio_b64, "task": "transcribe"})
        return {"ok": True, "text": result.get("text", "")}

    client = get_client()
    try:
        result = client.audio.transcriptions.create(
            model=TRANSCRIBE_MODEL,
            file=(file.filename or "voice-request.webm", audio, content_type or "audio/webm"),
        )
        return {"ok": True, "text": getattr(result, "text", "")}
    except Exception as exc:
        logger.exception("Audio transcription failed")
        raise HTTPException(
            status_code=502,
            detail="تعذر تحويل التسجيل الصوتي إلى نص. تحقق من إعدادات خدمة الصوت ومفتاح API.",
        ) from exc


# Scoped Khayt app-control relay. Commands are limited to an allowlist and paired browser.
from threading import Lock
from pydantic import BaseModel, Field
from fastapi import Header

_agent_lock = Lock()
_agent_browsers: dict[str, dict[str, Any]] = {}
_agent_queues: dict[str, deque] = {}
_agent_results: dict[str, dict[str, Any]] = {}
_AGENT_ALLOWED = {"status", "go_to_step", "set_tool", "show_trace", "inspect", "recalculate", "save_project", "deduplicate_trace"}
_AGENT_TOOLS = {"select", "nodes", "fusion", "complex", "inputA", "inputB", "inputC", "run", "triple", "motifLine", "backstitch", "satinWide", "applique", "circle", "star", "ring", "erase"}
_AGENT_MODES = {"compare", "paths", "source"}


class AssistantInterpretRequest(BaseModel):
    message: str = Field(min_length=2, max_length=1200)
    status: dict[str, Any] = Field(default_factory=dict)

@app.post("/api/assistant/interpret")
async def assistant_interpret(request: AssistantInterpretRequest) -> dict[str, Any]:
    """Translate Arabic instructions into a small, allow-listed Khayt UI action."""
    # Deterministic image-import routing prevents confusion with drawing tools.
    image_intent = re.search(r"(استورد|استيراد|ارفع|رفع|اختر|اختيار|افتح|فتح).{0,35}(صورة|الصورة|نقش|النقش)|(صورة|الصورة|نقش|النقش).{0,35}(استورد|استيراد|ارفع|رفع|اختر|اختيار|افتح|فتح)", request.message)
    if image_intent:
        return {"ok": True, "plan": {"action": "open_image_import", "args": {}, "explanation": "فتح المرحلة الثانية ونافذة اختيار صورة النقش من جهازك. لن يتم اختيار أي أداة رسم.", "requires_confirmation": True}}
    dedupe_intent = re.search(r"(احذف|أحذف|حذف|إزالة|ازالة|أزل|ازل|نظف|نظّف|عالج).{0,55}(التكرار|التكرارات|المكرر|المكررة|المكررات|النسخ المتطابقة)|(التكرار|التكرارات|العناصر المكررة|النسخ المتطابقة).{0,55}(احذف|أحذف|حذف|إزالة|ازالة|أزل|ازل|نظف|نظّف|عالج)", request.message)
    if dedupe_intent:
        return {"ok": True, "plan": {"action": "deduplicate_trace", "args": {}, "explanation": "إزالة هندسات التتبع المتطابقة تماماً فقط، مع الإبقاء على نسخة واحدة من كل شكل وإعادة حساب الغرز. لن يتم وصل المسارات أو تعديل هندستها.", "requires_confirmation": True}}
    image_diagnostic_intent = re.search(r"(افحص|فحص|شخّص|شخص|حلل|تحليل|لماذا|ليش|سبب).{0,70}(الصورة|صورة|النقش|النقشة|التتبع|المسارات|الخطوط|خطين|الخلل)|(الصورة|صورة|النقش|النقشة|التتبع|المسارات|الخلل).{0,70}(افحص|فحص|شخّص|شخص|حلل|تحليل|لماذا|ليش|سبب)", request.message)
    if image_diagnostic_intent or (request.status.get("imageLoaded") and re.search(r"(افحص|فحص|شخّص|شخص|حلل|تحليل|لماذا|ليش|سبب|خطين|خطّين|الخلل)", request.message)):
        return {"ok": True, "plan": {"action": "inspect_image", "args": {}, "explanation": "فحص تشخيصي للصورة المحمّلة: سيعيد تشغيل خوارزمية الاستخراج في وضع القراءة فقط، ويعرض أبعاد الصورة والمناطق المتصلة والمساحات والخطوط والأجزاء المرفوضة. لن يضيف أو يحذف أو يستبدل أي عنصر في التصميم.", "requires_confirmation": False}}
    analyze_intent = re.search(r"(حلل|تحليل|افحص|فحص|تتبع|مسح).{0,35}(الصورة|صورة|النقش)|(الصورة|صورة|النقش).{0,35}(حلل|تحليل|افحص|فحص|تتبع|مسح)", request.message)
    if analyze_intent:
        return {"ok": True, "plan": {"action": "analyze_image", "args": {}, "explanation": "إعادة استخراج المسارات وإضافتها إلى مساحة التصميم بعد مراجعة النتيجة.", "requires_confirmation": True}}
    system_prompt = (
        "أنت مساعد تشغيل داخل برنامج خيط 3D للتطريز. حلل طلب المستخدم وأعد JSON فقط. "
        "لا تقترح إنشاء أو حذف أو تعديل هندسة التصميم ولا تشغيل أي كود. "
        "الأوامر المسموحة action: status, inspect, inspect_image, go_to_step, set_tool, show_trace, recalculate, save_project, analyze_image, help. "
        "go_to_step args.step رقم المرحلة من 1 إلى 10. "
        "set_tool args.tool واحد من select,nodes,fusion,complex,inputA,inputB,inputC,run,triple,motifLine,backstitch,satinWide,applique,circle,star,ring,erase. "
        "show_trace args.mode واحد من compare,paths,source. "
        "استخدم status للاستعلام عن حالة البرنامج، inspect لفحص التصميم، recalculate لإعادة حساب الغرز، save_project لحفظ نسخة JSON بالتنزيل. "
        "إذا لم يكن الطلب واضحاً استخدم help. "
        "المخطط: {action:string,args:object,explanation:string,requires_confirmation:boolean}. "
        "اجعل requires_confirmation=true دائماً لأوامر recalculate وsave_project وgo_to_step وset_tool وshow_trace. "
        "لا تخترع بيانات عن حالة المشروع. اللغة عربية موجزة."
    )
    try:
        if AI_PROVIDER == "cloudflare":
            result = await cloudflare_run(CF_TEXT_MODEL, {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": "حالة البرنامج الحالية: " + json.dumps(request.status, ensure_ascii=False) + "\\nطلب المستخدم: " + request.message},
                ],
                "response_format": {"type": "json_object"},
                "max_tokens": 350,
                "temperature": 0.1,
            })
            raw = extract_model_text(result)
        else:
            client = get_client()
            completion = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[{"role":"system","content":system_prompt},{"role":"user","content":request.message}],
                response_format={"type":"json_object"},
                temperature=0.1,
            )
            raw = completion.choices[0].message.content or ""
        plan = parse_model_json(raw)
        if not isinstance(plan, dict):
            raise HTTPException(status_code=502, detail="لم يرجع المساعد أمراً مفهوماً. أعد صياغة طلبك.")
        action = str(plan.get("action", "help"))
        allowed = {"status", "inspect", "inspect_image", "go_to_step", "set_tool", "show_trace", "recalculate", "save_project", "open_image_import", "analyze_image", "deduplicate_trace", "help"}
        if action not in allowed:
            action = "help"
        args = plan.get("args") if isinstance(plan.get("args"), dict) else {}
        if action == "go_to_step":
            try:
                step = int(args.get("step", 0))
            except (TypeError, ValueError):
                step = 0
            if not 1 <= step <= 10:
                action, args = "help", {}
            else:
                args = {"step": step}
        elif action == "set_tool":
            if args.get("tool") not in _AGENT_TOOLS:
                action, args = "help", {}
            else:
                args = {"tool": args["tool"]}
        elif action == "show_trace":
            if args.get("mode") not in _AGENT_MODES:
                action, args = "help", {}
            else:
                args = {"mode": args["mode"]}
        else:
            args = {}
        needs_confirmation = action in {"go_to_step", "set_tool", "show_trace", "recalculate", "save_project", "open_image_import", "analyze_image", "deduplicate_trace"}
        return {
            "ok": True,
            "plan": {
                "action": action,
                "args": args,
                "explanation": str(plan.get("explanation") or "تم فهم طلبك.")[:500],
                "requires_confirmation": needs_confirmation,
            },
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Assistant interpretation failed: %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="تعذر فهم الأمر حالياً. تحقق من اتصال خدمة الذكاء الاصطناعي ثم أعد المحاولة.")

class AgentPairRequest(BaseModel):
    label: str = Field(default="Khayt browser", max_length=60)

class AgentCommandRequest(BaseModel):
    browser_id: str = Field(min_length=32, max_length=128)
    action: str = Field(min_length=2, max_length=32)
    args: dict[str, Any] = Field(default_factory=dict)

class AgentResultRequest(BaseModel):
    browser_id: str = Field(min_length=32, max_length=128)
    command_id: str = Field(min_length=16, max_length=80)
    ok: bool
    result: dict[str, Any] = Field(default_factory=dict)
    error: str | None = Field(default=None, max_length=500)

def _agent_auth(authorization: str | None) -> None:
    expected = os.getenv("KHAYT_AGENT_API_TOKEN", "").strip()
    if not expected:
        raise HTTPException(status_code=503, detail="التحكم عن بعد غير مهيأ: أضف KHAYT_AGENT_API_TOKEN إلى إعدادات الخادم.")
    supplied = (authorization or "").removeprefix("Bearer ").strip()
    if not secrets.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="بيانات اتصال الوكيل غير صحيحة.")

@app.post("/api/agent/pair")
async def agent_pair(request: AgentPairRequest) -> dict[str, Any]:
    browser_id = secrets.token_urlsafe(36)
    with _agent_lock:
        _agent_browsers[browser_id] = {"label": request.label, "created": time.time(), "last_seen": time.time()}
        _agent_queues[browser_id] = deque()
    return {"ok": True, "browser_id": browser_id, "expires_in": 28800}

class AgentUnpairRequest(BaseModel):
    browser_id: str = Field(min_length=32, max_length=128)

@app.post("/api/agent/unpair")
async def agent_unpair(request: AgentUnpairRequest) -> dict[str, Any]:
    with _agent_lock:
        _agent_browsers.pop(request.browser_id, None)
        _agent_queues.pop(request.browser_id, None)
        for command_id, result in list(_agent_results.items()):
            if result.get("browser_id") == request.browser_id:
                _agent_results.pop(command_id, None)
    return {"ok": True}

@app.post("/api/agent/commands")
async def agent_enqueue(request: AgentCommandRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _agent_auth(authorization)
    if request.action not in _AGENT_ALLOWED:
        raise HTTPException(status_code=422, detail="الأمر غير مسموح.")
    with _agent_lock:
        browser = _agent_browsers.get(request.browser_id)
        if not browser or time.time() - browser["created"] > 28800:
            raise HTTPException(status_code=404, detail="جلسة خيط غير مقترنة أو انتهت. أعد تفعيل الاتصال من داخل البرنامج.")
        if len(_agent_queues[request.browser_id]) >= 20:
            raise HTTPException(status_code=429, detail="قائمة أوامر خيط ممتلئة؛ انتظر تنفيذ الأوامر السابقة.")
        args = request.args
        if request.action == "go_to_step" and (not isinstance(args.get("step"), int) or not 0 <= args["step"] <= 9):
            raise HTTPException(status_code=422, detail="رقم المرحلة يجب أن يكون من 0 إلى 9.")
        if request.action == "set_tool" and args.get("tool") not in _AGENT_TOOLS:
            raise HTTPException(status_code=422, detail="أداة غير مسموح بها.")
        if request.action == "show_trace" and args.get("mode") not in _AGENT_MODES:
            raise HTTPException(status_code=422, detail="وضع عرض غير مسموح.")
        command_id = secrets.token_urlsafe(18)
        _agent_queues[request.browser_id].append({"id": command_id, "action": request.action, "args": args, "created": time.time()})
    return {"ok": True, "command_id": command_id, "state": "queued"}

@app.get("/api/agent/commands/next")
async def agent_next(browser_id: str = Query(min_length=32, max_length=128)) -> dict[str, Any]:
    with _agent_lock:
        browser = _agent_browsers.get(browser_id)
        if not browser or time.time() - browser["created"] > 86400:
            raise HTTPException(status_code=404, detail="جلسة الاتصال انتهت.")
        browser["last_seen"] = time.time()
        queue = _agent_queues.get(browser_id)
        command = queue.popleft() if queue else None
    return {"ok": True, "command": command}

@app.post("/api/agent/commands/result")
async def agent_result(request: AgentResultRequest) -> dict[str, Any]:
    with _agent_lock:
        browser = _agent_browsers.get(request.browser_id)
        if not browser:
            raise HTTPException(status_code=404, detail="جلسة الاتصال غير موجودة.")
        _agent_results[request.command_id] = {"ok": request.ok, "result": request.result, "error": request.error, "at": time.time()}
    return {"ok": True}

@app.get("/api/agent/commands/{command_id}")
async def agent_command_result(command_id: str, browser_id: str = Query(min_length=32, max_length=128), authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _agent_auth(authorization)
    with _agent_lock:
        if browser_id not in _agent_browsers:
            raise HTTPException(status_code=404, detail="جلسة خيط غير موجودة.")
        result = _agent_results.get(command_id)
    if not result:
        return {"ok": True, "state": "pending"}
    return {"ok": True, "state": "completed", **result}

@app.get("/api/agent/health")
async def agent_health() -> dict[str, Any]:
    return {"ok": True, "service": "khayt-agent-relay", "version": 1, "auth_configured": bool(os.getenv("KHAYT_AGENT_API_TOKEN", "").strip())}


# MCP tools: every call is scoped to a high-entropy pairing code generated by
# the Khayt browser UI. No arbitrary JavaScript or unrestricted browser access.
async def _mcp_agent_call(pairing_code: str, action: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    if not isinstance(pairing_code, str) or not 32 <= len(pairing_code) <= 128:
        raise ValueError("رمز الربط غير صالح. أنشئ رمزاً جديداً من زر اتصال ChatGPT داخل خيط.")
    args = args or {}
    with _agent_lock:
        browser = _agent_browsers.get(pairing_code)
        if not browser or time.time() - browser["created"] > 86400:
            raise ValueError("رمز الربط غير موجود أو انتهت صلاحيته. أعد الربط من داخل خيط.")
        if len(_agent_queues.get(pairing_code, ())) >= 20:
            raise ValueError("قائمة أوامر خيط ممتلئة. انتظر الأوامر السابقة.")
        if action == "go_to_step" and (not isinstance(args.get("step"), int) or not 0 <= args["step"] <= 9):
            raise ValueError("رقم المرحلة الداخلي غير صالح.")
        if action == "set_tool" and args.get("tool") not in _AGENT_TOOLS:
            raise ValueError("الأداة المطلوبة غير مسموح بها.")
        if action == "show_trace" and args.get("mode") not in _AGENT_MODES:
            raise ValueError("وضع عرض المسارات غير مسموح.")
        command_id = secrets.token_urlsafe(18)
        _agent_queues[pairing_code].append({
            "id": command_id, "action": action, "args": args, "created": time.time()
        })
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        with _agent_lock:
            result = _agent_results.pop(command_id, None)
        if result:
            if not result.get("ok"):
                raise ValueError(result.get("error") or "تعذر تنفيذ الأمر داخل خيط.")
            return result.get("result") or {}
        await asyncio.sleep(0.25)
    raise TimeoutError("لم يرد متصفح خيط خلال 25 ثانية. تأكد أن صفحة خيط مفتوحة وأن الاتصال نشط.")


@mcp.tool()
async def khayt_status(pairing_code: str) -> dict[str, Any]:
    """اقرأ حالة مشروع خيط المفتوح حالياً: الاسم والمرحلة وعدد العناصر والغرز وحالة الصورة."""
    return await _mcp_agent_call(pairing_code, "status")


@mcp.tool()
async def khayt_go_to_step(pairing_code: str, step_number: int) -> dict[str, Any]:
    """انتقل إلى مرحلة محددة في خيط. step_number من 1 إلى 10 كما تظهر في الشريط الجانبي."""
    if not 1 <= step_number <= 10:
        raise ValueError("رقم المرحلة يجب أن يكون من 1 إلى 10.")
    return await _mcp_agent_call(pairing_code, "go_to_step", {"step": step_number - 1})


@mcp.tool()
async def khayt_select_tool(pairing_code: str, tool_name: str) -> dict[str, Any]:
    """اختر أداة من أدوات خيط المسموح بها: select, nodes, fusion, complex, inputA, inputB, inputC, run, triple, motifLine, backstitch, satinWide, applique, circle, star, ring, erase."""
    return await _mcp_agent_call(pairing_code, "set_tool", {"tool": tool_name})


@mcp.tool()
async def khayt_show_trace(pairing_code: str, mode: str) -> dict[str, Any]:
    """بدّل عرض تتبع الصورة إلى compare أو paths أو source."""
    return await _mcp_agent_call(pairing_code, "show_trace", {"mode": mode})


@mcp.tool()
async def khayt_inspect_design(pairing_code: str) -> dict[str, Any]:
    """افحص عناصر التصميم الحالي وعدد نقاطها والغرز ومشكلات الجودة دون تعديل التصميم."""
    return await _mcp_agent_call(pairing_code, "inspect")


@mcp.tool()
async def khayt_recalculate(pairing_code: str) -> dict[str, Any]:
    """أعد حساب الغرز للمشروع المفتوح في خيط."""
    return await _mcp_agent_call(pairing_code, "recalculate")


@mcp.tool()
async def khayt_save_project(pairing_code: str) -> dict[str, Any]:
    """اطلب من صفحة خيط المفتوحة تنزيل نسخة JSON من المشروع الحالي. لا يرفع الملف إلى خادم."""
    return await _mcp_agent_call(pairing_code, "save_project")


# ChatGPT connects to this public HTTPS Streamable HTTP endpoint.
# Restrict Host routing to the Render API hostname; pairing codes scope each tool call.
_mcp_asgi = mcp.streamable_http_app()
app.mount("/", _mcp_asgi)
