"""Portable entry point for Mind Heist – The Perfect Crime."""

from __future__ import annotations

from mindheist.ui.app import MindHeistApp


def main() -> None:
    app = MindHeistApp()
    app.run()


if __name__ == "__main__":
    main()
