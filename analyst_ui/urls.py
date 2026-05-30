"""URL routes for the analyst UI."""

from __future__ import annotations

from django.urls import path

from analyst_ui import views

urlpatterns = [
    path("", views.index, name="analyst-index"),
    path("api/ask/", views.ask, name="analyst-ask"),
    path("api/health/", views.health, name="analyst-health"),
]
