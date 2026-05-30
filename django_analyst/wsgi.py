"""WSGI config for the Django analyst UI."""

from __future__ import annotations

import os

from django.core.wsgi import get_wsgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "django_analyst.settings")

application = get_wsgi_application()
