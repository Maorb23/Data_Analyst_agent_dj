"""Django views for the interactive analyst UI."""

from __future__ import annotations

import json
import time
from typing import Any

from django.conf import settings
from django.http import HttpRequest, HttpResponseBadRequest, JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_GET, require_POST

from analyst_ui.agent_registry import agent_health, get_agent


@require_GET
@ensure_csrf_cookie
def index(request: HttpRequest):
    """Render the interactive web application."""

    return render(
        request,
        "analyst_ui/index.html",
        {
            "default_data_path": settings.DATA_AGENT_DEFAULT_PATH,
            "default_session": "django_session",
            "default_user_id": "django_user",
        },
    )


@require_GET
def health(request: HttpRequest) -> JsonResponse:
    """Return dataset and agent readiness metadata."""

    data_path = request.GET.get("data_path") or settings.DATA_AGENT_DEFAULT_PATH
    try:
        return JsonResponse(agent_health(data_path))
    except Exception as exc:
        return JsonResponse({"ok": False, "error": str(exc)}, status=500)


@require_POST
def ask(request: HttpRequest) -> JsonResponse:
    """Run one analyst turn and return answer plus trace steps."""

    try:
        payload = json.loads(request.body.decode("utf-8"))
    except json.JSONDecodeError:
        return HttpResponseBadRequest("Expected JSON request body.")

    query = str(payload.get("query") or "").strip()
    if not query:
        return HttpResponseBadRequest("Missing query.")

    data_path = str(payload.get("data_path") or settings.DATA_AGENT_DEFAULT_PATH)
    session = str(payload.get("session") or "django_session")
    user_id = str(payload.get("user_id") or "django_user")

    start = time.perf_counter()
    print(f"[django] ask start session={session} user_id={user_id} query={query!r}", flush=True)
    try:
        agent = get_agent(data_path)
        result = agent.ask(query, session=session, user_id=user_id)
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000
        print(f"[django] ask failed elapsed_ms={elapsed_ms:.0f} error={exc}", flush=True)
        return JsonResponse({"ok": False, "error": str(exc)}, status=500)

    elapsed_ms = (time.perf_counter() - start) * 1000
    _log_steps(result.steps)
    print(f"[django] ask done elapsed_ms={elapsed_ms:.0f} route={result.route}", flush=True)
    return JsonResponse(
        {
            "ok": True,
            "route": result.route,
            "answer": result.answer,
            "steps": result.steps,
            "elapsed_ms": round(elapsed_ms, 2),
        }
    )


def _log_steps(steps: list[dict[str, Any]]) -> None:
    """Print node/tool trace lines for terminal visibility."""

    for index, step in enumerate(steps, start=1):
        if step.get("node"):
            print(f"[django:step:{index}] node={step['node']} route={step.get('route')}", flush=True)
        if step.get("tool"):
            print(
                f"[django:step:{index}] tool={step['tool']} "
                f"args={step.get('args')} observation={step.get('observation')}",
                flush=True,
            )
