"""App configuration for analyst_ui."""

from __future__ import annotations

from django.apps import AppConfig


class AnalystUiConfig(AppConfig):
    """Django app metadata."""

    default_auto_field = "django.db.models.BigAutoField"
    name = "analyst_ui"
