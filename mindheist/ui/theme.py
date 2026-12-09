"""Lightweight Pygame UI theme, typography, and reusable widgets."""

from __future__ import annotations

from typing import Callable

import pygame

from mindheist.config import PALETTE, WINDOW_HEIGHT, WINDOW_WIDTH


class FontCache:
    """Cached system fonts for crisp, fast rendering with zero external font files."""

    def __init__(self) -> None:
        self._fonts: dict[tuple[int, bool], pygame.font.Font] = {}

    def get(self, size: int, bold: bool = False) -> pygame.font.Font:
        key = (size, bold)
        if key not in self._fonts:
            self._fonts[key] = pygame.font.SysFont("segoeui,arial,sans-serif", size, bold=bold)
        return self._fonts[key]


def draw_card(
    surface: pygame.Surface,
    rect: pygame.Rect,
    bg_color: tuple[int, int, int] = PALETTE["panel"],
    border_color: tuple[int, int, int] = PALETTE["border"],
    radius: int = 8,
    border_width: int = 1,
) -> None:
    pygame.draw.rect(surface, bg_color, rect, border_radius=radius)
    if border_width > 0:
        pygame.draw.rect(surface, border_color, rect, width=border_width, border_radius=radius)


def draw_badge(
    surface: pygame.Surface,
    font: pygame.font.Font,
    text: str,
    pos: tuple[int, int],
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = PALETTE["text_primary"],
) -> pygame.Rect:
    surf = font.render(text, True, text_color)
    rect = pygame.Rect(pos[0], pos[1], surf.get_width() + 16, surf.get_height() + 8)
    pygame.draw.rect(surface, bg_color, rect, border_radius=5)
    surface.blit(surf, (rect.x + 8, rect.y + 4))
    return rect


def wrap_text(text: str, font: pygame.font.Font, max_width: int) -> list[str]:
    words = text.split(" ")
    lines: list[str] = []
    current = ""
    for w in words:
        test = f"{current} {w}".strip()
        if font.size(test)[0] <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = w
    if current:
        lines.append(current)
    return lines or [""]


def draw_wrapped_text(
    surface: pygame.Surface,
    text: str,
    font: pygame.font.Font,
    color: tuple[int, int, int],
    rect: pygame.Rect,
    line_spacing: int = 4,
) -> int:
    y = rect.y
    line_h = font.get_height() + line_spacing
    for para in text.splitlines():
        for line in wrap_text(para, font, rect.width):
            if y + line_h > rect.bottom:
                return y
            surf = font.render(line, True, color)
            surface.blit(surf, (rect.x, y))
            y += line_h
    return y


def draw_progress_bar(
    surface: pygame.Surface,
    rect: pygame.Rect,
    ratio: float,
    fill_color: tuple[int, int, int] = PALETTE["gold"],
    bg_color: tuple[int, int, int] = PALETTE["bg_navy"],
) -> None:
    clamped = max(0.0, min(1.0, ratio))
    pygame.draw.rect(surface, bg_color, rect, border_radius=4)
    if clamped > 0:
        fill_rect = pygame.Rect(rect.x, rect.y, max(4, int(rect.width * clamped)), rect.height)
        pygame.draw.rect(surface, fill_color, fill_rect, border_radius=4)
    pygame.draw.rect(surface, PALETTE["border"], rect, width=1, border_radius=4)


class Button:
    """Interactive clickable button with hover, disabled, and active states."""

    def __init__(
        self,
        rect: pygame.Rect,
        label: str,
        on_click: Callable[[], None],
        accent: bool = False,
        danger: bool = False,
        disabled: bool = False,
        selected: bool = False,
        font_size: int = 16,
    ) -> None:
        self.rect = rect
        self.label = label
        self.on_click = on_click
        self.accent = accent
        self.danger = danger
        self.disabled = disabled
        self.selected = selected
        self.font_size = font_size

    def draw(self, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> None:
        hovered = (not self.disabled) and self.rect.collidepoint(mouse_pos)
        if self.disabled:
            bg = (28, 34, 48)
            border = (48, 56, 74)
            fg = (105, 114, 130)
        elif self.danger:
            bg = (165, 58, 58) if hovered else PALETTE["red_muted"]
            border = (225, 110, 110)
            fg = PALETTE["text_primary"]
        elif self.accent:
            bg = (228, 192, 72) if hovered else PALETTE["gold"]
            border = (245, 215, 115)
            fg = PALETTE["text_dark"]
        elif self.selected:
            bg = PALETTE["panel_alt"]
            border = PALETTE["gold"]
            fg = PALETTE["gold"]
        else:
            bg = PALETTE["panel_alt"] if hovered else PALETTE["panel"]
            border = PALETTE["gold_dim"] if hovered else PALETTE["border"]
            fg = PALETTE["text_primary"]

        pygame.draw.rect(surface, bg, self.rect, border_radius=6)
        pygame.draw.rect(surface, border, self.rect, width=2 if self.selected else 1, border_radius=6)

        font = fonts.get(self.font_size, bold=self.accent or self.selected)
        txt = font.render(self.label, True, fg)
        surface.blit(txt, (self.rect.centerx - txt.get_width() // 2, self.rect.centery - txt.get_height() // 2))

    def handle_event(self, event: pygame.event.Event) -> bool:
        if self.disabled:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.on_click()
                return True
        return False


class Toast:
    """Transient bottom banner showing action feedback."""

    def __init__(self) -> None:
        self.message: str = ""
        self.is_warning: bool = False
        self.timer_ms: int = 0

    def show(self, message: str, is_warning: bool = False, duration_ms: int = 3200) -> None:
        self.message = message
        self.is_warning = is_warning
        self.timer_ms = duration_ms

    def update(self, dt_ms: int) -> None:
        if self.timer_ms > 0:
            self.timer_ms = max(0, self.timer_ms - dt_ms)

    def draw(self, surface: pygame.Surface, fonts: FontCache) -> None:
        if self.timer_ms <= 0 or not self.message:
            return
        font = fonts.get(15, bold=True)
        txt = font.render(self.message, True, PALETTE["text_primary"])
        w = min(WINDOW_WIDTH - 80, txt.get_width() + 36)
        rect = pygame.Rect((WINDOW_WIDTH - w) // 2, WINDOW_HEIGHT - 54, w, 36)
        bg = (130, 42, 42) if self.is_warning else (32, 48, 74)
        border = PALETTE["red_muted"] if self.is_warning else PALETTE["gold"]
        draw_card(surface, rect, bg_color=bg, border_color=border, radius=8, border_width=2)
        surface.blit(txt, (rect.centerx - txt.get_width() // 2, rect.centery - txt.get_height() // 2))


class ConfirmModal:
    """Confirmation dialog before abandoning an active investigation."""

    def __init__(
        self,
        title: str,
        body: str,
        on_confirm: Callable[[], None],
        on_cancel: Callable[[], None],
        confirm_label: str = "Abandon Case",
        cancel_label: str = "Keep Investigating",
    ) -> None:
        self.title = title
        self.body = body
        self.on_confirm = on_confirm
        self.on_cancel = on_cancel
        box = pygame.Rect(WINDOW_WIDTH // 2 - 240, WINDOW_HEIGHT // 2 - 110, 480, 220)
        self.box = box
        self.btn_confirm = Button(
            pygame.Rect(box.x + 40, box.bottom - 62, 180, 40),
            confirm_label,
            on_confirm,
            danger=True,
        )
        self.btn_cancel = Button(
            pygame.Rect(box.right - 220, box.bottom - 62, 180, 40),
            cancel_label,
            on_cancel,
            accent=True,
        )

    def draw(self, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> None:
        overlay = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        overlay.fill((5, 8, 16, 190))
        surface.blit(overlay, (0, 0))
        draw_card(surface, self.box, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["gold"], border_width=2)
        t_surf = fonts.get(22, bold=True).render(self.title, True, PALETTE["gold"])
        surface.blit(t_surf, (self.box.x + 24, self.box.y + 22))
        draw_wrapped_text(
            surface,
            self.body,
            fonts.get(16),
            PALETTE["text_primary"],
            pygame.Rect(self.box.x + 24, self.box.y + 66, self.box.width - 48, 84),
        )
        self.btn_confirm.draw(surface, fonts, mouse_pos)
        self.btn_cancel.draw(surface, fonts, mouse_pos)

    def handle_event(self, event: pygame.event.Event) -> bool:
        if self.btn_confirm.handle_event(event):
            return True
        if self.btn_cancel.handle_event(event):
            return True
        return True  # Modal blocks background clicks
