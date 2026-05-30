"""Django management entry point for the Bitext analyst web UI."""

from __future__ import annotations

import os
import sys


def main() -> None:
    """Run Django administrative tasks."""

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "django_analyst.settings")
    from django.core.management import execute_from_command_line

    execute_from_command_line(sys.argv)


if __name__ == "__main__":
    main()
