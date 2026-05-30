"""Root URL routing for the Django analyst UI."""

from __future__ import annotations

from django.urls import include, path

urlpatterns = [
    path("", include("analyst_ui.urls")),
]
