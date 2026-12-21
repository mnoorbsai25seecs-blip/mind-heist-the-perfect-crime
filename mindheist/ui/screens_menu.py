"""Menu, setup, briefing, settings, and tutorial screens (Screens 1-6, 16, 17)."""

from __future__ import annotations

import pygame

from mindheist.ai.difficulty import get_difficulty_profile
from mindheist.config import (
    AIAgentType,
    AI_MODEL_LABELS,
    APP_SUBTITLE,
    APP_TITLE,
    Difficulty,
    GameMode,
    PALETTE,
    SEARCH_STRATEGY_LABELS,
    SearchStrategy,
    VERSION,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
)
from mindheist.ui.theme import (
    Button,
    FontCache,
    draw_badge,
    draw_card,
    draw_wrapped_text,
)


def _draw_header(surface: pygame.Surface, fonts: FontCache, title: str, subtitle: str = "") -> None:
    t = fonts.get(30, bold=True).render(title, True, PALETTE["gold"])
    surface.blit(t, (48, 32))
    if subtitle:
        s = fonts.get(16).render(subtitle, True, PALETTE["text_muted"])
        surface.blit(s, (48, 70))
    pygame.draw.line(surface, PALETTE["border"], (48, 102), (WINDOW_WIDTH - 48, 102), 1)


def render_splash(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    surface.fill(PALETTE["bg_navy"])
    card = pygame.Rect(WINDOW_WIDTH // 2 - 340, WINDOW_HEIGHT // 2 - 190, 680, 380)
    draw_card(surface, card, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["gold"], radius=12, border_width=2)

    badge = fonts.get(14, bold=True).render("NUST SEECS  |  CS272 ARTIFICIAL INTELLIGENCE  |  FALL 2026", True, PALETTE["gold"])
    surface.blit(badge, (card.centerx - badge.get_width() // 2, card.y + 38))

    title = fonts.get(44, bold=True).render("MIND HEIST", True, PALETTE["text_primary"])
    surface.blit(title, (card.centerx - title.get_width() // 2, card.y + 92))

    sub = fonts.get(22, bold=True).render("THE PERFECT CRIME", True, PALETTE["gold"])
    surface.blit(sub, (card.centerx - sub.get_width() // 2, card.y + 148))

    desc = fonts.get(16).render(
        "Three Player-vs-AI Modes  •  Five Cases  •  Bayesian & Rule-Based Agents",
        True,
        PALETTE["text_muted"],
    )
    surface.blit(desc, (card.centerx - desc.get_width() // 2, card.y + 205))

    btn = Button(
        pygame.Rect(card.centerx - 130, card.bottom - 90, 260, 48),
        "Enter Investigation HQ",
        lambda: app.navigate("main_menu"),
        accent=True,
        font_size=18,
    )
    btn.draw(surface, fonts, mouse_pos)
    return [btn]


def render_main_menu(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    surface.fill(PALETTE["bg_navy"])
    _draw_header(surface, fonts, APP_TITLE, f"{APP_SUBTITLE}  •  v{VERSION}")

    # Left panel: menu buttons
    buttons: list[Button] = []
    menu_items = [
        ("New Investigation", lambda: app.navigate("mode_select"), True, False),
        ("Resume Last Saved Case", app.resume_saved_case, False, not app.has_saved_case()),
        ("AI Training & Learning", lambda: app.navigate("training_center"), False, False),
        ("Instructions & Tutorial", lambda: app.navigate("instructions"), False, False),
        ("Settings & AI Engine", lambda: app.navigate("settings"), False, False),
        ("Quit Game", app.quit_game, False, False),
    ]
    y = 138
    for label, cb, accent, disabled in menu_items:
        b = Button(pygame.Rect(64, y, 360, 48), label, cb, accent=accent, disabled=disabled, font_size=17)
        b.draw(surface, fonts, mouse_pos)
        buttons.append(b)
        y += 60

    # Right panel: Project & Mode summary card
    info_rect = pygame.Rect(470, 148, WINDOW_WIDTH - 534, 460)
    draw_card(surface, info_rect, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["border"], radius=10)

    h = fonts.get(22, bold=True).render("Case Briefing & AI Architecture", True, PALETTE["gold"])
    surface.blit(h, (info_rect.x + 28, info_rect.y + 24))

    overview = (
        "Investigate five interconnected crimes—each with five distinct suspects, hidden motives, "
        "unrelated personal secrets, and forensic clues. Every case is playable in all three Player-vs-AI modes:\n\n"
        "• Mode 1 — The Detective: Interrogate AI suspects, uncover contradictions, and accuse the culprit.\n"
        "• Mode 2 — The Suspect: Play as one of the 5 suspects (guilty or innocent) against an AI Detective.\n"
        "• Mode 3 — Rival Investigation: Race a competing AI Detective to solve the case fairly.\n\n"
        f"Active AI Engine: {app.settings['ai_agent'].title()}  |  "
        f"Selected Mode: {app.selected_mode.value.title()}  |  "
        f"Difficulty: {app.selected_difficulty.value.title()}"
    )
    draw_wrapped_text(
        surface,
        overview,
        fonts.get(16),
        PALETTE["text_primary"],
        pygame.Rect(info_rect.x + 28, info_rect.y + 68, info_rect.width - 56, 310),
        line_spacing=6,
    )

    team_txt = (
        "Team BSAI-22K25 (NUST SEECS): Muhammad Asad Nor (542036) • "
        "Moaz Abdul Momin (546018) • Jalilurehman Saeed (578322)"
    )
    surface.blit(fonts.get(13).render(team_txt, True, PALETTE["text_muted"]), (info_rect.x + 28, info_rect.bottom - 38))
    return buttons


def render_mode_select(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    surface.fill(PALETTE["bg_navy"])
    _draw_header(surface, fonts, "Select Gameplay Mode", "Choose human-vs-AI investigation or AI-vs-AI algorithm arena.")

    modes = [
        (
            GameMode.DETECTIVE,
            "MODE 1: DETECTIVE",
            "Player vs 5 AI Suspects",
            "Search locations, examine forensic & digital evidence, interrogate suspects (Friendly/Press/Confront), spot contradictions, and accuse.",
        ),
        (
            GameMode.SUSPECT,
            "MODE 2: SUSPECT",
            "Player vs AI Detective",
            "Assume a suspect's identity (guilty or innocent). Respond to AI Detective questioning—tell truth, evade, conceal secrets, or challenge.",
        ),
        (
            GameMode.RIVAL,
            "MODE 3: RIVAL",
            "Player vs Rival AI",
            "Compete turn-by-turn against a Rival AI Detective on the same public case. Both sides share equal legal actions.",
        ),
        (
            GameMode.AI_VS_AI,
            "MODE 4: AI vs AI",
            "AI 1 vs AI 2 Arena",
            "Watch two AI Detectives (e.g. Minimax + A* vs Baseline + BFS) compete head-to-head on the same case with live search & belief diagnostics.",
        ),
    ]

    buttons: list[Button] = []
    card_w = 282
    gap = 18
    start_x = (WINDOW_WIDTH - (4 * card_w + 3 * gap)) // 2

    for i, (mode, title, roles, desc) in enumerate(modes):
        rect = pygame.Rect(start_x + i * (card_w + gap), 140, card_w, 430)
        selected = app.selected_mode == mode
        draw_card(
            surface,
            rect,
            bg_color=PALETTE["bg_charcoal"],
            border_color=PALETTE["gold"] if selected else PALETTE["border"],
            border_width=2 if selected else 1,
        )
        surface.blit(fonts.get(18, bold=True).render(title, True, PALETTE["gold"]), (rect.x + 18, rect.y + 22))
        surface.blit(fonts.get(13, bold=True).render(roles, True, PALETTE["blue_accent"]), (rect.x + 18, rect.y + 54))
        draw_wrapped_text(
            surface,
            desc,
            fonts.get(15),
            PALETTE["text_primary"],
            pygame.Rect(rect.x + 18, rect.y + 92, rect.width - 36, 240),
            line_spacing=5,
        )
        btn = Button(
            pygame.Rect(rect.x + 18, rect.bottom - 64, rect.width - 36, 44),
            "Selected" if selected else "Choose Mode",
            lambda m=mode: app.select_mode(m),
            accent=selected,
        )
        btn.draw(surface, fonts, mouse_pos)
        buttons.append(btn)

    back = Button(pygame.Rect(48, WINDOW_HEIGHT - 74, 150, 44), "← Back", lambda: app.navigate("main_menu"))
    nxt = Button(
        pygame.Rect(WINDOW_WIDTH - 248, WINDOW_HEIGHT - 74, 200, 44),
        "Next: Difficulty →",
        lambda: app.navigate("difficulty_select"),
        accent=True,
    )
    back.draw(surface, fonts, mouse_pos)
    nxt.draw(surface, fonts, mouse_pos)
    buttons.extend([back, nxt])
    return buttons


def render_difficulty_select(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    surface.fill(PALETTE["bg_navy"])
    _draw_header(
        surface,
        fonts,
        "Select AI Difficulty",
        f"Mode: {app.selected_mode.value.title()}  •  Difficulty alters actual AI reasoning & suspect strategy.",
    )

    buttons: list[Button] = []
    card_w = 370
    gap = 28
    start_x = (WINDOW_WIDTH - (3 * card_w + 2 * gap)) // 2

    for i, diff in enumerate([Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD]):
        prof = get_difficulty_profile(diff)
        rect = pygame.Rect(start_x + i * (card_w + gap), 120, card_w, 345)
        selected = app.selected_difficulty == diff
        draw_card(
            surface,
            rect,
            bg_color=PALETTE["bg_charcoal"],
            border_color=PALETTE["gold"] if selected else PALETTE["border"],
            border_width=2 if selected else 1,
        )
        surface.blit(fonts.get(22, bold=True).render(prof.label.upper(), True, PALETTE["gold"]), (rect.x + 22, rect.y + 18))
        details = (
            f"{prof.description}\n\n"
            f"• Reliability Weighting: {int(prof.reliability_weighting * 100)}%\n"
            f"• Observation Noise: {int(prof.observation_noise * 100)}%\n"
            f"• Contradiction Weight: {prof.contradiction_weight:.2f}x\n"
            f"• Accuse Threshold: {int(prof.accuse_threshold * 100)}%\n"
            f"• Suspect Evasion Skill: {int(prof.suspect_evasion_skill * 100)}%"
        )
        draw_wrapped_text(
            surface,
            details,
            fonts.get(14),
            PALETTE["text_primary"],
            pygame.Rect(rect.x + 22, rect.y + 58, rect.width - 44, 215),
            line_spacing=4,
        )
        btn = Button(
            pygame.Rect(rect.x + 22, rect.bottom - 58, rect.width - 44, 40),
            "Selected" if selected else f"Select {prof.label}",
            lambda d=diff: app.select_difficulty(d),
            accent=selected,
        )
        btn.draw(surface, fonts, mouse_pos)
        buttons.append(btn)

    # AI Model & Search Strategy quick-selector strip
    strip = pygame.Rect(start_x, 480, 3 * card_w + 2 * gap, 182)
    draw_card(surface, strip, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["border"])
    cur_model = app.get_active_agent_type()
    cur_search = app.get_active_search_strategy()

    surface.blit(fonts.get(15, bold=True).render("AI Decision Model (CS-272):", True, PALETTE["gold"]), (strip.x + 18, strip.y + 12))
    mx = strip.x + 18
    mw = (strip.width - 36 - 4 * 10) // 5
    for m in (AIAgentType.IMPROVED, AIAgentType.MINIMAX, AIAgentType.EXPECTIMAX, AIAgentType.EXPECTIMINIMAX, AIAgentType.BASELINE):
        bm = Button(
            pygame.Rect(mx, strip.y + 38, mw, 38),
            AI_MODEL_LABELS[m],
            lambda mt=m: app.select_ai_model(mt),
            selected=(cur_model == m),
            font_size=13,
        )
        bm.draw(surface, fonts, mouse_pos)
        buttons.append(bm)
        mx += mw + 10

    surface.blit(fonts.get(15, bold=True).render("Search Algorithm:", True, PALETTE["blue_accent"]), (strip.x + 18, strip.y + 92))
    sx = strip.x + 18
    for s_alg in (SearchStrategy.ASTAR, SearchStrategy.GREEDY, SearchStrategy.UCS, SearchStrategy.BFS, SearchStrategy.DFS):
        bs = Button(
            pygame.Rect(sx, strip.y + 118, mw, 38),
            SEARCH_STRATEGY_LABELS[s_alg],
            lambda sa=s_alg: app.select_search_strategy(sa),
            selected=(cur_search == s_alg),
            font_size=13,
        )
        bs.draw(surface, fonts, mouse_pos)
        buttons.append(bs)
        sx += mw + 10

    back = Button(pygame.Rect(48, WINDOW_HEIGHT - 74, 150, 44), "← Back", lambda: app.navigate("mode_select"))
    nxt = Button(
        pygame.Rect(WINDOW_WIDTH - 248, WINDOW_HEIGHT - 74, 200, 44),
        "Next: Choose Case →",
        lambda: app.navigate("case_select"),
        accent=True,
    )
    back.draw(surface, fonts, mouse_pos)
    nxt.draw(surface, fonts, mouse_pos)
    buttons.extend([back, nxt])
    return buttons


def render_case_select(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    surface.fill(PALETTE["bg_navy"])
    _draw_header(
        surface,
        fonts,
        "Select Crime Case",
        f"Mode: {app.selected_mode.value.title()}  •  Difficulty: {app.selected_difficulty.value.title()}",
    )

    buttons: list[Button] = []
    y = 114
    for idx, bundle in enumerate(app.cases):
        if y > 560:
            break
        selected = app.selected_case_index == idx
        card = pygame.Rect(48, y, 640, 86)
        draw_card(
            surface,
            card,
            bg_color=PALETTE["panel_alt"] if selected else PALETTE["bg_charcoal"],
            border_color=PALETTE["gold"] if selected else PALETTE["border"],
            border_width=2 if selected else 1,
        )
        surface.blit(fonts.get(18, bold=True).render(f"{idx + 1}. {bundle.public.title}", True, PALETTE["gold"]), (card.x + 18, card.y + 10))
        surface.blit(fonts.get(13).render(bundle.public.setting, True, PALETTE["blue_accent"]), (card.x + 18, card.y + 34))
        draw_wrapped_text(
            surface,
            bundle.public.crime_summary,
            fonts.get(12),
            PALETTE["text_muted"],
            pygame.Rect(card.x + 18, card.y + 52, card.width - 140, 30),
        )
        btn = Button(
            pygame.Rect(card.right - 118, card.y + 24, 100, 38),
            "Selected" if selected else "Select",
            lambda i=idx: app.select_case(i),
            accent=selected,
            font_size=14,
        )
        btn.draw(surface, fonts, mouse_pos)
        buttons.append(btn)
        y += 94

    # Procedural case generator button
    b_gen = Button(
        pygame.Rect(48, y + 4, 340, 42),
        "Generate New Procedural Case (Anti-Repeat)",
        app.generate_procedural_case,
        accent=True,
        font_size=14,
    )
    b_gen.draw(surface, fonts, mouse_pos)
    buttons.append(b_gen)
    if len(app.cases) > 5:
        latest = app.cases[-1]
        is_sel = app.selected_case_index == len(app.cases) - 1
        b_latest = Button(
            pygame.Rect(404, y + 4, 284, 42),
            f"Generated: {latest.public.title}",
            lambda i=len(app.cases) - 1: app.select_case(i),
            selected=is_sel,
            font_size=13,
        )
        b_latest.draw(surface, fonts, mouse_pos)
        buttons.append(b_latest)

    # Right preview panel (and Suspect Role selector if Mode 2)
    bundle = app.cases[app.selected_case_index]
    right = pygame.Rect(716, 122, WINDOW_WIDTH - 764, 548)
    draw_card(surface, right, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["border"])
    surface.blit(fonts.get(20, bold=True).render(bundle.public.title, True, PALETTE["gold"]), (right.x + 22, right.y + 18))
    surface.blit(fonts.get(14).render(f"Target: {bundle.public.victim_or_target}", True, PALETTE["text_muted"]), (right.x + 22, right.y + 48))

    if app.selected_mode == GameMode.SUSPECT:
        surface.blit(fonts.get(16, bold=True).render("Choose Your Suspect Identity (Mode 2):", True, PALETTE["blue_accent"]), (right.x + 22, right.y + 84))
        sy = right.y + 118
        for s in bundle.public.suspects:
            is_sel = app.selected_player_suspect_id == s.id
            b = Button(
                pygame.Rect(right.x + 22, sy, right.width - 44, 46),
                f"{s.name} — {s.role}",
                lambda sid=s.id: app.select_player_suspect(sid),
                selected=is_sel,
                font_size=14,
            )
            b.draw(surface, fonts, mouse_pos)
            buttons.append(b)
            sy += 56
        note = "Note: Guilt or innocence is preserved from the case truth—play strategically!"
        draw_wrapped_text(surface, note, fonts.get(14), PALETTE["text_muted"], pygame.Rect(right.x + 22, sy + 12, right.width - 44, 60))
    else:
        surface.blit(fonts.get(16, bold=True).render("Suspects Involved:", True, PALETTE["blue_accent"]), (right.x + 22, right.y + 84))
        sy = right.y + 118
        for s in bundle.public.suspects:
            surface.blit(fonts.get(15, bold=True).render(f"• {s.name} ({s.role})", True, PALETTE["text_primary"]), (right.x + 22, sy))
            surface.blit(fonts.get(13).render(f"  Personality: {s.personality}", True, PALETTE["text_muted"]), (right.x + 22, sy + 20))
            sy += 48
        surface.blit(
            fonts.get(15, bold=True).render(
                f"Locations: {len(bundle.public.locations)}   |   Evidence Items: {len(bundle.public.evidence_catalog)}",
                True,
                PALETTE["gold"],
            ),
            (right.x + 22, right.bottom - 52),
        )

    back = Button(pygame.Rect(48, WINDOW_HEIGHT - 74, 150, 44), "← Back", lambda: app.navigate("difficulty_select"))
    nxt = Button(
        pygame.Rect(WINDOW_WIDTH - 248, WINDOW_HEIGHT - 74, 200, 44),
        "Case Briefing →",
        lambda: app.navigate("case_briefing"),
        accent=True,
    )
    back.draw(surface, fonts, mouse_pos)
    nxt.draw(surface, fonts, mouse_pos)
    buttons.extend([back, nxt])
    return buttons


def render_case_briefing(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    surface.fill(PALETTE["bg_navy"])
    bundle = app.cases[app.selected_case_index]
    _draw_header(
        surface,
        fonts,
        f"Case Briefing: {bundle.public.title}",
        f"{bundle.public.setting}  •  Mode: {app.selected_mode.value.title()}  •  Difficulty: {app.selected_difficulty.value.title()}",
    )

    card = pygame.Rect(48, 124, WINDOW_WIDTH - 96, 520)
    draw_card(surface, card, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["gold_dim"])

    draw_badge(surface, fonts.get(14, bold=True), f"TARGET: {bundle.public.victim_or_target}", (card.x + 28, card.y + 24), PALETTE["panel_alt"], PALETTE["gold"])

    draw_wrapped_text(
        surface,
        bundle.public.crime_summary,
        fonts.get(18),
        PALETTE["text_primary"],
        pygame.Rect(card.x + 28, card.y + 74, card.width - 56, 110),
        line_spacing=6,
    )

    surface.blit(fonts.get(18, bold=True).render("Key Locations & Suspects", True, PALETTE["gold"]), (card.x + 28, card.y + 190))
    loc_text = "Locations: " + ", ".join(loc.name for loc in bundle.public.locations)
    draw_wrapped_text(surface, loc_text, fonts.get(15), PALETTE["blue_accent"], pygame.Rect(card.x + 28, card.y + 224, card.width - 56, 40))

    sy = card.y + 272
    for s in bundle.public.suspects:
        line = f"• {s.name} ({s.role}) — Alibi: {s.public_alibi}"
        surface.blit(fonts.get(15).render(line, True, PALETTE["text_primary"]), (card.x + 28, sy))
        sy += 34

    back = Button(pygame.Rect(48, WINDOW_HEIGHT - 74, 150, 44), "← Back", lambda: app.navigate("case_select"))
    start = Button(
        pygame.Rect(WINDOW_WIDTH - 280, WINDOW_HEIGHT - 74, 232, 44),
        "Begin Investigation →",
        app.start_new_investigation,
        accent=True,
        font_size=17,
    )
    back.draw(surface, fonts, mouse_pos)
    start.draw(surface, fonts, mouse_pos)
    return [back, start]


def render_settings(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    surface.fill(PALETTE["bg_navy"])
    _draw_header(surface, fonts, "Settings & AI Configuration", "Customize AI decision model, search algorithm, hints, and interface options.")

    card = pygame.Rect(48, 120, WINDOW_WIDTH - 96, 535)
    draw_card(surface, card, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["border"])

    buttons: list[Button] = []
    surface.blit(fonts.get(19, bold=True).render("Detective AI Model (Assistant & Rival)", True, PALETTE["gold"]), (card.x + 28, card.y + 22))
    cur_agent = app.get_active_agent_type()
    model_order = (
        AIAgentType.IMPROVED,
        AIAgentType.MINIMAX,
        AIAgentType.EXPECTIMAX,
        AIAgentType.EXPECTIMINIMAX,
        AIAgentType.BASELINE,
    )
    bw = (card.width - 56 - 4 * 12) // 5
    bx = card.x + 28
    for m in model_order:
        bm = Button(
            pygame.Rect(bx, card.y + 58, bw, 44),
            AI_MODEL_LABELS[m],
            lambda mt=m: app.select_ai_model(mt),
            selected=(cur_agent == m),
            font_size=13,
        )
        bm.draw(surface, fonts, mouse_pos)
        buttons.append(bm)
        bx += bw + 12

    surface.blit(fonts.get(19, bold=True).render("Investigation Search Algorithm (CS-272)", True, PALETTE["gold"]), (card.x + 28, card.y + 126))
    cur_search = app.get_active_search_strategy()
    search_order = (
        SearchStrategy.ASTAR,
        SearchStrategy.GREEDY,
        SearchStrategy.UCS,
        SearchStrategy.BFS,
        SearchStrategy.DFS,
    )
    sx = card.x + 28
    for s_alg in search_order:
        bs = Button(
            pygame.Rect(sx, card.y + 162, bw, 44),
            SEARCH_STRATEGY_LABELS[s_alg],
            lambda sa=s_alg: app.select_search_strategy(sa),
            selected=(cur_search == s_alg),
            font_size=13,
        )
        bs.draw(surface, fonts, mouse_pos)
        buttons.append(bs)
        sx += bw + 12

    surface.blit(fonts.get(19, bold=True).render("Interface Preferences", True, PALETTE["gold"]), (card.x + 28, card.y + 232))
    hints_on = bool(app.settings.get("show_ai_hints", True))
    b_hints = Button(
        pygame.Rect(card.x + 28, card.y + 268, 300, 44),
        f"AI Reasoning Hints: {'ON' if hints_on else 'OFF'}",
        lambda: app.update_setting("show_ai_hints", not hints_on),
        selected=hints_on,
    )
    b_hints.draw(surface, fonts, mouse_pos)
    buttons.append(b_hints)

    sfx_on = bool(app.settings.get("sound_effects", True))
    b_sfx = Button(
        pygame.Rect(card.x + 348, card.y + 268, 300, 44),
        f"UI Feedback Chimes: {'ON' if sfx_on else 'OFF'}",
        lambda: app.update_setting("sound_effects", not sfx_on),
        selected=sfx_on,
    )
    b_sfx.draw(surface, fonts, mouse_pos)
    buttons.append(b_sfx)

    note = (
        "CS-272 AI Models & Search: You can also switch AI Models (Bayesian+RL, Minimax α-β, Expectimax, Expectiminimax, Baseline) "
        "and Search Algorithms (A*, Greedy Best-First, UCS, BFS, DFS) live inside an active investigation from the AI Summary / AI Detective tab.\n\n"
        "Portability Note: All settings and saves are stored locally in relative ./saves/ JSON files."
    )
    draw_wrapped_text(surface, note, fonts.get(14), PALETTE["text_muted"], pygame.Rect(card.x + 28, card.y + 340, card.width - 56, 130))

    back = Button(pygame.Rect(48, WINDOW_HEIGHT - 74, 160, 44), "← Main Menu", lambda: app.navigate("main_menu"), accent=True)
    back.draw(surface, fonts, mouse_pos)
    buttons.append(back)
    return buttons


def render_instructions(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    surface.fill(PALETTE["bg_navy"])
    _draw_header(surface, fonts, "Instructions & Investigation Guide", "How to play Mind Heist – The Perfect Crime")

    card = pygame.Rect(48, 124, WINDOW_WIDTH - 96, 530)
    draw_card(surface, card, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["border"])

    guide = (
        "1. MODE 1 — THE DETECTIVE:\n"
        "   • Search locations to discover physical, digital, documentary, and forensic clues.\n"
        "   • Examine clues to unlock deeper details and reliability ratings (some clues are red herrings!).\n"
        "   • Interrogate suspects (Friendly, Press, Confront) and present discovered evidence to expose contradictions.\n"
        "   • Review the AI Reasoning Summary and Evidence Board, then make your Final Accusation.\n\n"
        "2. MODE 2 — THE SUSPECT:\n"
        "   • You are assigned one of the 5 suspects (guilty or innocent). An AI Detective investigates the crime.\n"
        "   • When questioned, choose to tell the truth, evade, conceal your secret, explain evidence, or challenge.\n"
        "   • Survive without being accused (if guilty) or help clear your name (if innocent)!\n\n"
        "3. MODE 3 — RIVAL INVESTIGATION:\n"
        "   • You and a competing AI Detective investigate the same case turn-by-turn.\n"
        "   • Neither side has access to hidden truth. Solve the case accurately before your rival does!\n\n"
        "4. AI STRATEGIES & DIFFICULTIES:\n"
        "   • Baseline AI uses simple additive scoring; Improved AI uses Bayesian belief updates & info gain."
    )
    draw_wrapped_text(
        surface,
        guide,
        fonts.get(15),
        PALETTE["text_primary"],
        pygame.Rect(card.x + 28, card.y + 22, card.width - 56, card.height - 44),
        line_spacing=5,
    )

    back = Button(pygame.Rect(48, WINDOW_HEIGHT - 74, 160, 44), "← Main Menu", lambda: app.navigate("main_menu"), accent=True)
    back.draw(surface, fonts, mouse_pos)
    return [back]


def render_training_center(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    surface.fill(PALETTE["bg_navy"])
    _draw_header(
        surface,
        fonts,
        "AI Training & Persistent Learning Center",
        "Tabular Q-Learning + Experience Replay via Fair Self-Play Simulation",
    )

    mem = app.trainer.memory
    prog = app.trainer.progress
    buttons: list[Button] = []

    # Left panel: Model Status & Statistics
    left = pygame.Rect(48, 122, 620, 540)
    draw_card(surface, left, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["border"])
    surface.blit(fonts.get(20, bold=True).render("Persistent Model Status", True, PALETTE["gold"]), (left.x + 22, left.y + 18))

    load_status = "Loaded from ./data/ai_memory.json" if mem.loaded_from_disk else ("Recovered from corrupted file" if mem.corrupted_recovered else "Initialized fresh model")
    acc = mem.overall_accuracy()
    stats_text = (
        f"Model Version: {mem.model_version}   |   Status: {load_status}\n"
        f"Self-Play Training Episodes: {mem.total_episodes}\n"
        f"Completed Player Games Recorded: {mem.total_player_games}\n"
        f"Overall Training Accuracy: {acc:.1%}\n"
        f"Learned Q-Table States: {len(mem.q_table)}\n"
        f"Last Training Session: {mem.last_trained_at}\n\n"
        "Difficulty Performance:"
    )
    draw_wrapped_text(surface, stats_text, fonts.get(15), PALETTE["text_primary"], pygame.Rect(left.x + 22, left.y + 56, left.width - 44, 210), line_spacing=5)

    dy = left.y + 260
    for d_key in ("easy", "medium", "hard"):
        ds = mem.difficulty_stats[d_key]
        ep = int(ds["episodes"])
        ok = int(ds["correct"])
        pct = (ok / ep) if ep > 0 else 0.0
        avg_a = (ds["total_actions"] / ep) if ep > 0 else 0.0
        line = f"• {d_key.title():<7}: {ep} ep | {pct:.1%} acc | {avg_a:.1f} avg actions | {int(ds['false_acc'])} false acc"
        surface.blit(fonts.get(14).render(line, True, PALETTE["blue_accent"]), (left.x + 22, dy))
        dy += 28

    surface.blit(fonts.get(16, bold=True).render("Top Learned Strategy Statistics:", True, PALETTE["gold"]), (left.x + 22, dy + 14))
    sy = dy + 44
    for act_key, st in list(mem.strategy_stats.items())[:5]:
        u, s, f = st["uses"], st["successes"], st["failures"]
        rate = f"{(s / u):.0%}" if u > 0 else "N/A"
        surface.blit(fonts.get(13).render(f"• {act_key:<22} uses={u:<4} win={rate:<5} fail={f}", True, PALETTE["text_muted"]), (left.x + 22, sy))
        sy += 24

    # Right panel: Training Controls
    right = pygame.Rect(692, 122, WINDOW_WIDTH - 740, 540)
    draw_card(surface, right, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["gold_dim"])
    surface.blit(fonts.get(20, bold=True).render("Self-Play Training Controls", True, PALETTE["gold"]), (right.x + 22, right.y + 18))

    status_color = PALETTE["green_muted"] if prog.active and not prog.paused else PALETTE["blue_accent"]
    draw_wrapped_text(surface, prog.last_message, fonts.get(16, bold=True), status_color, pygame.Rect(right.x + 22, right.y + 60, right.width - 44, 56))

    b_start = Button(
        pygame.Rect(right.x + 22, right.y + 130, right.width - 44, 46),
        "Start Training (30 Self-Play Episodes)",
        lambda: app.start_ai_training(30),
        accent=True,
        disabled=prog.active,
    )
    b_pause = Button(
        pygame.Rect(right.x + 22, right.y + 188, (right.width - 56) // 2, 44),
        "Resume Training" if prog.paused else "Pause Training",
        app.toggle_pause_training,
        disabled=not prog.active,
    )
    b_stop = Button(
        pygame.Rect(right.x + 34 + (right.width - 56) // 2, right.y + 188, (right.width - 56) // 2, 44),
        "Stop Safely",
        app.trainer.stop,
        disabled=not prog.active,
    )
    b_reset = Button(
        pygame.Rect(right.x + 22, right.bottom - 74, right.width - 44, 46),
        "Reset Learned AI Memory",
        app.request_reset_learning,
        danger=True,
        disabled=prog.active,
    )
    for b in (b_start, b_pause, b_stop, b_reset):
        b.draw(surface, fonts, mouse_pos)
        buttons.append(b)

    info_note = (
        "Fairness Guarantee: Self-play training uses separate procedural seeds (10000+) "
        "and never exposes hidden culprit fields during an episode. Rewards are computed only "
        "after an episode terminates."
    )
    draw_wrapped_text(surface, info_note, fonts.get(14), PALETTE["text_muted"], pygame.Rect(right.x + 22, right.y + 260, right.width - 44, 150), line_spacing=5)

    back = Button(pygame.Rect(48, WINDOW_HEIGHT - 74, 160, 44), "← Main Menu", lambda: app.navigate("main_menu"))
    back.draw(surface, fonts, mouse_pos)
    buttons.append(back)
    return buttons
