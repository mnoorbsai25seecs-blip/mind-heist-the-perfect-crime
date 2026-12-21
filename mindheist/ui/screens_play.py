"""Active investigation and results screens (Screens 7-15)."""

from __future__ import annotations

import pygame

from mindheist.config import (
    AIAgentType,
    AI_MODEL_LABELS,
    GameMode,
    PALETTE,
    QuestionStyle,
    SEARCH_STRATEGY_LABELS,
    SearchStrategy,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
)
from mindheist.ui.theme import (
    Button,
    FontCache,
    draw_badge,
    draw_card,
    draw_progress_bar,
    draw_wrapped_text,
)


def draw_play_nav(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    """Persistent top navigation bar showing Mode, Case, Difficulty, Turn, and screen tabs."""
    eng = app.engine
    bar = pygame.Rect(0, 0, WINDOW_WIDTH, 94)
    pygame.draw.rect(surface, PALETTE["bg_charcoal"], bar)
    pygame.draw.line(surface, PALETTE["border"], (0, 94), (WINDOW_WIDTH, 94), 1)

    turn_val = eng.rival_obs.turn if eng.mode == GameMode.SUSPECT else eng.player_obs.turn
    model_lbl = AI_MODEL_LABELS.get(eng.agent_type, eng.agent_type.value)
    search_lbl = eng.search_strategy.value.upper()
    status = (
        f"{eng.bundle.public.title}  |  {eng.mode.value.title()}  |  "
        f"{eng.difficulty.value.title()}  |  Turn {turn_val}/{eng.max_turns}  |  "
        f"AI: {model_lbl} ({search_lbl})"
    )
    surface.blit(fonts.get(14, bold=True).render(status, True, PALETTE["gold"]), (24, 11))

    buttons: list[Button] = []
    # Top-right utility buttons: Save & Exit
    b_save = Button(pygame.Rect(WINDOW_WIDTH - 246, 6, 104, 30), "Save Case", app.save_current_case, font_size=13)
    b_exit = Button(pygame.Rect(WINDOW_WIDTH - 132, 6, 108, 30), "Main Menu", app.request_abandon_to_menu, danger=True, font_size=13)
    b_save.draw(surface, fonts, mouse_pos)
    b_exit.draw(surface, fonts, mouse_pos)
    buttons.extend([b_save, b_exit])

    if eng.mode == GameMode.SUSPECT:
        tabs = [
            ("interrogation", "Interrogation"),
            ("suspect_overview", "Suspects"),
            ("evidence_board", "Case Board"),
            ("investigation_log", "Log"),
            ("ai_reasoning", "AI Detective"),
        ]
    elif eng.mode == GameMode.AI_VS_AI:
        tabs = [
            ("ai_vs_ai", "AI vs AI Arena"),
            ("evidence_board", "Case Board"),
            ("investigation_log", "Match Log"),
        ]
    else:
        tabs = [
            ("location_investigation", "Locations"),
            ("evidence_detail", "Evidence"),
            ("suspect_overview", "Suspects"),
            ("interrogation", "Interrogate"),
            ("evidence_board", "Board"),
            ("investigation_log", "Log"),
            ("ai_reasoning", "AI Summary"),
            ("final_accusation", "Accuse!"),
        ]

    tx = 24
    tw = min(142, (WINDOW_WIDTH - 48 - (len(tabs) - 1) * 8) // len(tabs))
    for scr, label in tabs:
        is_accuse = scr == "final_accusation"
        b = Button(
            pygame.Rect(tx, 46, tw, 36),
            label,
            lambda s=scr: app.navigate(s),
            selected=(app.screen == scr),
            accent=is_accuse and app.screen != scr,
            font_size=14,
        )
        b.draw(surface, fonts, mouse_pos)
        buttons.append(b)
        tx += tw + 8

    return buttons


def render_suspect_overview(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    surface.fill(PALETTE["bg_navy"])
    buttons = draw_play_nav(app, surface, fonts, mouse_pos)
    eng = app.engine
    beliefs = eng.get_rival_beliefs() if eng.mode == GameMode.SUSPECT else eng.get_player_beliefs()

    y = 112
    for s in eng.bundle.public.suspects:
        card = pygame.Rect(28, y, WINDOW_WIDTH - 56, 110)
        is_player = eng.mode == GameMode.SUSPECT and s.id == eng.player_suspect_id
        draw_card(
            surface,
            card,
            bg_color=PALETTE["bg_charcoal"],
            border_color=PALETTE["gold"] if is_player else PALETTE["border"],
            border_width=2 if is_player else 1,
        )
        title = f"{s.name} — {s.role}" + ("  [YOU]" if is_player else "")
        surface.blit(fonts.get(18, bold=True).render(title, True, PALETTE["gold"]), (card.x + 18, card.y + 12))
        surface.blit(fonts.get(14).render(f"Personality: {s.personality}   |   Motive: {s.motive}", True, PALETTE["text_primary"]), (card.x + 18, card.y + 40))
        surface.blit(fonts.get(13).render(f"Alibi: {s.public_alibi}", True, PALETTE["text_muted"]), (card.x + 18, card.y + 64))

        if eng.ai_analysis_revealed:
            susp = beliefs.suspicion.get(s.id, 0.2)
            surface.blit(fonts.get(13, bold=True).render(f"AI Suspicion: {susp:.0%}", True, PALETTE["blue_accent"]), (card.right - 310, card.y + 18))
            draw_progress_bar(surface, pygame.Rect(card.right - 310, card.y + 42, 160, 14), susp)
        else:
            surface.blit(fonts.get(13).render("AI Suspicion: [Hidden]", True, PALETTE["text_muted"]), (card.right - 310, card.y + 32))

        if eng.mode != GameMode.SUSPECT:
            b = Button(
                pygame.Rect(card.right - 134, card.y + 32, 114, 42),
                "Interrogate",
                lambda sid=s.id: app.open_interrogation(sid),
                font_size=14,
            )
            b.draw(surface, fonts, mouse_pos)
            buttons.append(b)
        y += 120
    return buttons


def render_location_investigation(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    surface.fill(PALETTE["bg_navy"])
    buttons = draw_play_nav(app, surface, fonts, mouse_pos)
    eng = app.engine
    obs = eng.player_obs

    surface.blit(fonts.get(22, bold=True).render("Crime Scene & Locations", True, PALETTE["gold"]), (28, 108))
    surface.blit(fonts.get(14).render("Search locations to discover evidence, then examine items for forensic details.", True, PALETTE["text_muted"]), (28, 138))

    y = 172
    for loc in eng.bundle.public.locations:
        searched = loc.id in obs.searched_locations
        card = pygame.Rect(28, y, 720, 124)
        draw_card(
            surface,
            card,
            bg_color=PALETTE["bg_charcoal"],
            border_color=PALETTE["green_muted"] if searched else PALETTE["border"],
        )
        surface.blit(fonts.get(19, bold=True).render(loc.name, True, PALETTE["gold"]), (card.x + 18, card.y + 14))
        draw_badge(
            surface,
            fonts.get(12, bold=True),
            "SEARCHED" if searched else "UNSEARCHED",
            (card.x + 360, card.y + 14),
            PALETTE["green_muted"] if searched else PALETTE["panel_alt"],
        )
        draw_wrapped_text(surface, loc.description, fonts.get(14), PALETTE["text_primary"], pygame.Rect(card.x + 18, card.y + 46, 520, 44))
        surface.blit(fonts.get(13).render(f"Note: {loc.ambient_note}", True, PALETTE["text_muted"]), (card.x + 18, card.y + 92))

        b = Button(
            pygame.Rect(card.right - 148, card.y + 40, 128, 42),
            "Search Again" if searched else "Search Area",
            lambda lid=loc.id: app.do_search_location(lid),
            accent=not searched,
            font_size=14,
        )
        b.draw(surface, fonts, mouse_pos)
        buttons.append(b)
        y += 136

    # Right panel: Recently discovered evidence quick-jump
    right = pygame.Rect(772, 172, WINDOW_WIDTH - 800, 530)
    draw_card(surface, right, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["border"])
    surface.blit(fonts.get(18, bold=True).render(f"Discovered Clues ({len(obs.discovered_evidence)}/{len(eng.bundle.public.evidence_catalog)})", True, PALETTE["gold"]), (right.x + 18, right.y + 16))
    ey = right.y + 56
    for eid in sorted(obs.discovered_evidence):
        ev = eng.bundle.public.evidence_catalog[eid]
        ex_tag = " [Examined]" if eid in obs.examined_evidence else " [New]"
        b = Button(
            pygame.Rect(right.x + 18, ey, right.width - 36, 42),
            f"{ev.name}{ex_tag}",
            lambda e=eid: app.open_evidence_detail(e),
            selected=(eid in obs.examined_evidence),
            font_size=13,
        )
        b.draw(surface, fonts, mouse_pos)
        buttons.append(b)
        ey += 50
        if ey > right.bottom - 54:
            break
    return buttons


def render_evidence_detail(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    surface.fill(PALETTE["bg_navy"])
    buttons = draw_play_nav(app, surface, fonts, mouse_pos)
    eng = app.engine
    obs = eng.player_obs

    # Left list of discovered evidence
    left = pygame.Rect(28, 112, 380, WINDOW_HEIGHT - 140)
    draw_card(surface, left, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["border"])
    surface.blit(fonts.get(18, bold=True).render("Discovered Evidence", True, PALETTE["gold"]), (left.x + 18, left.y + 16))

    if not obs.discovered_evidence:
        draw_wrapped_text(
            surface,
            "No evidence discovered yet. Visit Locations and search an area first.",
            fonts.get(15),
            PALETTE["text_muted"],
            pygame.Rect(left.x + 18, left.y + 60, left.width - 36, 80),
        )
        b_loc = Button(pygame.Rect(left.x + 18, left.y + 140, 220, 42), "Go to Locations →", lambda: app.navigate("location_investigation"), accent=True)
        b_loc.draw(surface, fonts, mouse_pos)
        buttons.append(b_loc)
        return buttons

    ey = left.y + 56
    sorted_eids = sorted(obs.discovered_evidence)
    if app.selected_evidence_id not in obs.discovered_evidence:
        app.selected_evidence_id = sorted_eids[0]

    for eid in sorted_eids:
        ev = eng.bundle.public.evidence_catalog[eid]
        tag = "✓ " if eid in obs.examined_evidence else "• "
        b = Button(
            pygame.Rect(left.x + 16, ey, left.width - 32, 44),
            f"{tag}{ev.name}",
            lambda e=eid: app.select_evidence(e),
            selected=(app.selected_evidence_id == eid),
            font_size=14,
        )
        b.draw(surface, fonts, mouse_pos)
        buttons.append(b)
        ey += 52

    # Right detail pane
    right = pygame.Rect(428, 112, WINDOW_WIDTH - 456, WINDOW_HEIGHT - 140)
    draw_card(surface, right, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["gold_dim"])
    ev = eng.bundle.public.evidence_catalog[app.selected_evidence_id]
    examined = ev.id in obs.examined_evidence

    surface.blit(fonts.get(24, bold=True).render(ev.name, True, PALETTE["gold"]), (right.x + 26, right.y + 22))
    draw_badge(surface, fonts.get(13, bold=True), ev.category.upper(), (right.x + 26, right.y + 60), PALETTE["panel_alt"], PALETTE["blue_accent"])
    draw_badge(
        surface,
        fonts.get(13, bold=True),
        "EXAMINED" if examined else "UNEXAMINED",
        (right.x + 150, right.y + 60),
        PALETTE["green_muted"] if examined else PALETTE["red_muted"],
    )

    surface.blit(fonts.get(16, bold=True).render("Initial Observation:", True, PALETTE["text_primary"]), (right.x + 26, right.y + 108))
    draw_wrapped_text(surface, ev.summary, fonts.get(15), PALETTE["text_muted"], pygame.Rect(right.x + 26, right.y + 136, right.width - 52, 70))

    if examined:
        surface.blit(fonts.get(16, bold=True).render("Forensic / Deep Examination:", True, PALETTE["gold"]), (right.x + 26, right.y + 216))
        draw_wrapped_text(surface, ev.examination_detail, fonts.get(16), PALETTE["text_primary"], pygame.Rect(right.x + 26, right.y + 244, right.width - 52, 96))

        surface.blit(fonts.get(14, bold=True).render(f"Reliability: {ev.reliability:.0%}   |   Case Relevance: {ev.relevance_weight:.0%}", True, PALETTE["blue_accent"]), (right.x + 26, right.y + 356))
        imp = ", ".join(eng.get_suspect_profile(s).name for s in ev.implicated_suspect_ids) or "None directly"
        exo = ", ".join(eng.get_suspect_profile(s).name for s in ev.exonerated_suspect_ids) or "None"
        surface.blit(fonts.get(14).render(f"Implicates: {imp}", True, PALETTE["red_muted"]), (right.x + 26, right.y + 390))
        surface.blit(fonts.get(14).render(f"Supports Alibi / Exonerates: {exo}", True, PALETTE["green_muted"]), (right.x + 26, right.y + 416))
    else:
        b_ex = Button(
            pygame.Rect(right.x + 26, right.y + 230, 260, 48),
            "Examine Clue (+1 Turn)",
            lambda e=ev.id: app.do_examine_evidence(e),
            accent=True,
            font_size=16,
        )
        b_ex.draw(surface, fonts, mouse_pos)
        buttons.append(b_ex)

    return buttons


def render_evidence_board(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    surface.fill(PALETTE["bg_navy"])
    buttons = draw_play_nav(app, surface, fonts, mouse_pos)
    eng = app.engine
    obs = eng.rival_obs if eng.mode == GameMode.SUSPECT else eng.player_obs

    surface.blit(fonts.get(22, bold=True).render("Evidence & Contradiction Board", True, PALETTE["gold"]), (28, 108))

    # Left: Contradictions detected
    left = pygame.Rect(28, 148, 580, 560)
    draw_card(surface, left, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["red_muted"] if obs.contradictions else PALETTE["border"])
    surface.blit(fonts.get(18, bold=True).render(f"Detected Contradictions ({len(obs.contradictions)})", True, PALETTE["red_muted"]), (left.x + 18, left.y + 16))
    cy = left.y + 54
    if not obs.contradictions:
        draw_wrapped_text(
            surface,
            "No contradictions exposed yet. Interrogate suspects to gather claims, then present contradicting evidence.",
            fonts.get(15),
            PALETTE["text_muted"],
            pygame.Rect(left.x + 18, cy, left.width - 36, 80),
        )
    else:
        for c in obs.contradictions[-8:]:
            s_name = eng.get_suspect_profile(c.suspect_id).name
            ev_name = eng.bundle.public.evidence_catalog[c.evidence_id].name
            draw_wrapped_text(
                surface,
                f"• {s_name} vs {ev_name}: {c.description}",
                fonts.get(14),
                PALETTE["text_primary"],
                pygame.Rect(left.x + 18, cy, left.width - 36, 54),
            )
            cy += 58

    # Right: Suspects & Linked Evidence
    right = pygame.Rect(628, 148, WINDOW_WIDTH - 656, 560)
    draw_card(surface, right, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["border"])
    surface.blit(fonts.get(18, bold=True).render("Suspect-Evidence Matrix", True, PALETTE["gold"]), (right.x + 18, right.y + 16))
    sy = right.y + 56
    for s in eng.bundle.public.suspects:
        linked = [
            eng.bundle.public.evidence_catalog[eid].name
            for eid in sorted(obs.discovered_evidence)
            if s.id in eng.bundle.public.evidence_catalog[eid].implicated_suspect_ids
        ]
        claims = obs.revealed_claims.get(s.id, [])
        surface.blit(fonts.get(16, bold=True).render(f"{s.name} ({len(claims)} claims)", True, PALETTE["blue_accent"]), (right.x + 18, sy))
        txt = "Linked clues: " + (", ".join(linked) if linked else "None yet")
        draw_wrapped_text(surface, txt, fonts.get(13), PALETTE["text_muted"], pygame.Rect(right.x + 18, sy + 24, right.width - 36, 44))
        sy += 92
    return buttons


def render_interrogation(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    surface.fill(PALETTE["bg_navy"])
    buttons = draw_play_nav(app, surface, fonts, mouse_pos)
    eng = app.engine

    # Mode 2 (Suspect Mode) interactive interrogation by AI Detective
    if eng.mode == GameMode.SUSPECT:
        return _render_suspect_mode_interrogation(app, surface, fonts, mouse_pos, buttons)

    obs = eng.player_obs
    # Left column: Suspect picker
    left = pygame.Rect(28, 112, 300, WINDOW_HEIGHT - 140)
    draw_card(surface, left, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["border"])
    surface.blit(fonts.get(18, bold=True).render("Select Suspect", True, PALETTE["gold"]), (left.x + 18, left.y + 16))

    sy = left.y + 56
    for s in eng.bundle.public.suspects:
        b = Button(
            pygame.Rect(left.x + 16, sy, left.width - 32, 48),
            s.name,
            lambda sid=s.id: app.select_suspect(sid),
            selected=(app.selected_suspect_id == s.id),
            font_size=15,
        )
        b.draw(surface, fonts, mouse_pos)
        buttons.append(b)
        sy += 58

    # Center/Right: Suspect profile, dialogue, questioning tactics, and present evidence
    main_r = pygame.Rect(348, 112, WINDOW_WIDTH - 376, WINDOW_HEIGHT - 140)
    draw_card(surface, main_r, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["gold_dim"])

    suspect = eng.get_suspect_profile(app.selected_suspect_id)
    surface.blit(fonts.get(22, bold=True).render(f"{suspect.name} — {suspect.role}", True, PALETTE["gold"]), (main_r.x + 24, main_r.y + 18))
    surface.blit(fonts.get(14).render(f"Personality: {suspect.personality}   |   Alibi: {suspect.public_alibi}", True, PALETTE["text_muted"]), (main_r.x + 24, main_r.y + 50))

    # Dialogue box
    dlg_rect = pygame.Rect(main_r.x + 24, main_r.y + 84, main_r.width - 48, 130)
    draw_card(surface, dlg_rect, bg_color=PALETTE["bg_navy"], border_color=PALETTE["border"])
    draw_wrapped_text(surface, eng.last_dialogue, fonts.get(16), PALETTE["text_primary"], pygame.Rect(dlg_rect.x + 16, dlg_rect.y + 14, dlg_rect.width - 32, dlg_rect.height - 28))

    # Questioning buttons
    surface.blit(fonts.get(16, bold=True).render("Questioning Strategy (+1 Turn):", True, PALETTE["blue_accent"]), (main_r.x + 24, main_r.y + 230))
    styles = [
        (QuestionStyle.FRIENDLY, "Friendly Inquiry"),
        (QuestionStyle.PRESS, "Press Alibi"),
        (QuestionStyle.CONFRONT, "Confront Firmly"),
    ]
    qx = main_r.x + 24
    for st, lbl in styles:
        b = Button(
            pygame.Rect(qx, main_r.y + 262, 180, 42),
            lbl,
            lambda s_id=suspect.id, style=st: app.do_interrogate(s_id, style),
            accent=(st == QuestionStyle.PRESS),
            font_size=14,
        )
        b.draw(surface, fonts, mouse_pos)
        buttons.append(b)
        qx += 196

    # Present discovered evidence
    surface.blit(fonts.get(16, bold=True).render("Present Discovered Evidence (+1 Turn):", True, PALETTE["gold"]), (main_r.x + 24, main_r.y + 324))
    if not obs.discovered_evidence:
        surface.blit(fonts.get(14).render("Search locations first to discover evidence you can present.", True, PALETTE["text_muted"]), (main_r.x + 24, main_r.y + 356))
    else:
        ex, ey = main_r.x + 24, main_r.y + 356
        for eid in sorted(obs.discovered_evidence):
            ev = eng.bundle.public.evidence_catalog[eid]
            already = (suspect.id, eid) in obs.presented_pairs
            b = Button(
                pygame.Rect(ex, ey, 268, 38),
                f"{ev.name}" + (" ✓" if already else ""),
                lambda s_id=suspect.id, e_id=eid: app.do_present_evidence(s_id, e_id),
                selected=already,
                font_size=13,
            )
            b.draw(surface, fonts, mouse_pos)
            buttons.append(b)
            ex += 282
            if ex + 268 > main_r.right - 20:
                ex = main_r.x + 24
                ey += 48
                if ey > main_r.bottom - 50:
                    break
    return buttons


def _render_suspect_mode_interrogation(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int], buttons: list[Button]) -> list[Button]:
    eng = app.engine
    s_prof = eng.get_suspect_profile(eng.player_suspect_id)
    s_priv = eng.bundle.truth.suspect_privates[eng.player_suspect_id]

    card = pygame.Rect(28, 112, WINDOW_WIDTH - 56, WINDOW_HEIGHT - 140)
    draw_card(surface, card, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["gold_dim"])

    role_tag = "CULPRIT" if s_priv.is_culprit else "INNOCENT"
    draw_badge(
        surface,
        fonts.get(13, bold=True),
        f"IDENTITY: {s_prof.name} ({role_tag})",
        (card.x + 24, card.y + 20),
        PALETTE["red_muted"] if s_priv.is_culprit else PALETTE["green_muted"],
    )
    surface.blit(fonts.get(14).render(f"Your Secret: {s_priv.secret}", True, PALETTE["gold"]), (card.x + 24, card.y + 62))

    # Last outcome / dialogue
    dlg = pygame.Rect(card.x + 24, card.y + 96, card.width - 48, 120)
    draw_card(surface, dlg, bg_color=PALETTE["bg_navy"], border_color=PALETTE["border"])
    prompt_txt = eng.pending_suspect_prompt.prompt_text if eng.pending_suspect_prompt else eng.last_dialogue
    draw_wrapped_text(surface, prompt_txt, fonts.get(17), PALETTE["text_primary"], pygame.Rect(dlg.x + 18, dlg.y + 18, dlg.width - 36, dlg.height - 36))

    if eng.pending_suspect_prompt:
        surface.blit(fonts.get(17, bold=True).render("Choose Your Response Strategy:", True, PALETTE["blue_accent"]), (card.x + 24, card.y + 236))
        ry = card.y + 274
        for r_type, label in eng.pending_suspect_prompt.available_responses:
            b = Button(
                pygame.Rect(card.x + 24, ry, 580, 44),
                label,
                lambda rt=r_type: app.do_suspect_response(rt),
                accent=(r_type.value == "truth"),
                font_size=15,
            )
            b.draw(surface, fonts, mouse_pos)
            buttons.append(b)
            ry += 54
    elif eng.finished:
        b = Button(pygame.Rect(card.x + 24, card.y + 260, 260, 48), "View Final Verdict →", lambda: app.navigate("results"), accent=True)
        b.draw(surface, fonts, mouse_pos)
        buttons.append(b)
    return buttons


def render_investigation_log(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    surface.fill(PALETTE["bg_navy"])
    buttons = draw_play_nav(app, surface, fonts, mouse_pos)
    eng = app.engine

    card = pygame.Rect(28, 112, WINDOW_WIDTH - 56, WINDOW_HEIGHT - 140)
    draw_card(surface, card, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["border"])
    surface.blit(fonts.get(20, bold=True).render("Chronological Investigation Log", True, PALETTE["gold"]), (card.x + 24, card.y + 18))

    y = card.y + 60
    for entry in reversed(eng.log[-11:]):
        color = PALETTE["gold"] if entry.actor == "player" else (PALETTE["blue_accent"] if "ai" in entry.actor else PALETTE["text_muted"])
        line = f"[Turn {entry.turn} | {entry.actor.upper()}] {entry.summary}"
        surface.blit(fonts.get(14, bold=True).render(line[:115], True, color), (card.x + 24, y))
        if entry.details:
            surface.blit(fonts.get(13).render(entry.details[:125], True, PALETTE["text_muted"]), (card.x + 40, y + 20))
            y += 46
        else:
            y += 30
    return buttons


def _draw_ai_config_bar(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    """In-game live switcher for AI Decision Model & Search Algorithm."""
    eng = app.engine
    bar = pygame.Rect(28, 106, WINDOW_WIDTH - 56, 98)
    draw_card(surface, bar, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["gold_dim"])
    btns: list[Button] = []

    surface.blit(fonts.get(13, bold=True).render("AI Model:", True, PALETTE["gold"]), (bar.x + 14, bar.y + 16))
    mw = (bar.width - 130 - 4 * 8) // 5
    mx = bar.x + 110
    for m in (AIAgentType.IMPROVED, AIAgentType.MINIMAX, AIAgentType.EXPECTIMAX, AIAgentType.EXPECTIMINIMAX, AIAgentType.BASELINE):
        bm = Button(
            pygame.Rect(mx, bar.y + 10, mw, 34),
            AI_MODEL_LABELS[m],
            lambda mt=m: app.select_ai_model(mt),
            selected=(eng.agent_type == m),
            font_size=12,
        )
        bm.draw(surface, fonts, mouse_pos)
        btns.append(bm)
        mx += mw + 8

    surface.blit(fonts.get(13, bold=True).render("Search Type:", True, PALETTE["blue_accent"]), (bar.x + 14, bar.y + 58))
    sx = bar.x + 110
    for s_alg in (SearchStrategy.ASTAR, SearchStrategy.GREEDY, SearchStrategy.UCS, SearchStrategy.BFS, SearchStrategy.DFS):
        bs = Button(
            pygame.Rect(sx, bar.y + 52, mw, 34),
            SEARCH_STRATEGY_LABELS[s_alg],
            lambda sa=s_alg: app.select_search_strategy(sa),
            selected=(eng.search_strategy == s_alg),
            font_size=12,
        )
        bs.draw(surface, fonts, mouse_pos)
        btns.append(bs)
        sx += mw + 8

    return btns


def render_ai_reasoning(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    surface.fill(PALETTE["bg_navy"])
    buttons = draw_play_nav(app, surface, fonts, mouse_pos)
    buttons.extend(_draw_ai_config_bar(app, surface, fonts, mouse_pos))
    eng = app.engine

    # Privacy Gate: AI suspicion, rankings, and reasoning are HIDDEN by default
    if not eng.ai_analysis_revealed:
        gate = pygame.Rect(160, 230, WINDOW_WIDTH - 320, 330)
        draw_card(surface, gate, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["gold_dim"], border_width=2)
        surface.blit(fonts.get(24, bold=True).render("AI Analysis Hidden", True, PALETTE["gold"]), (gate.x + 36, gate.y + 30))
        warning = (
            "Revealing AI analysis may expose investigation information.\n\n"
            "By default, AI suspicion percentages, suspect rankings, and internal reasoning are hidden "
            "to preserve fair, immersive detective gameplay. You can still switch AI Models and Search "
            "Algorithms above at any time, or click below to inspect the AI's current estimates."
        )
        draw_wrapped_text(
            surface,
            warning,
            fonts.get(15),
            PALETTE["text_primary"],
            pygame.Rect(gate.x + 36, gate.y + 78, gate.width - 72, 160),
            line_spacing=6,
        )
        b_reveal = Button(
            pygame.Rect(gate.centerx - 150, gate.bottom - 72, 300, 46),
            "REVEAL AI ANALYSIS",
            app.toggle_ai_analysis,
            danger=True,
            font_size=16,
        )
        b_reveal.draw(surface, fonts, mouse_pos)
        buttons.append(b_reveal)
        return buttons

    obs = eng.rival_obs if eng.mode in (GameMode.SUSPECT, GameMode.RIVAL) else eng.player_obs
    ai_agent = eng.rival_ai if eng.mode in (GameMode.SUSPECT, GameMode.RIVAL) else eng.assistant_ai
    next_act = ai_agent.choose_action(obs)
    beliefs = eng.get_rival_beliefs() if eng.mode in (GameMode.SUSPECT, GameMode.RIVAL) else eng.get_player_beliefs()
    title = "Rival AI Detective Beliefs" if eng.mode == GameMode.RIVAL else ("AI Detective Reasoning" if eng.mode == GameMode.SUSPECT else f"AI Analysis ({ai_agent.name})")

    left = pygame.Rect(28, 216, 600, WINDOW_HEIGHT - 236)
    draw_card(surface, left, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["border"])
    surface.blit(fonts.get(19, bold=True).render(title, True, PALETTE["gold"]), (left.x + 20, left.y + 14))
    draw_wrapped_text(surface, beliefs.last_decision_summary, fonts.get(13), PALETTE["blue_accent"], pygame.Rect(left.x + 20, left.y + 44, left.width - 40, 38))

    sy = left.y + 92
    for s in eng.bundle.public.suspects:
        p = beliefs.suspicion.get(s.id, 0.2)
        surface.blit(fonts.get(14, bold=True).render(f"{s.name}: {p:.1%}", True, PALETTE["text_primary"]), (left.x + 20, sy))
        draw_progress_bar(surface, pygame.Rect(left.x + 20, sy + 20, left.width - 40, 14), p)
        sy += 54

    b_hide = Button(
        pygame.Rect(left.x + 20, left.bottom - 50, 200, 36),
        "Hide AI Analysis",
        app.toggle_ai_analysis,
        accent=True,
        font_size=14,
    )
    b_hide.draw(surface, fonts, mouse_pos)
    buttons.append(b_hide)

    right = pygame.Rect(648, 216, WINDOW_WIDTH - 676, WINDOW_HEIGHT - 236)
    draw_card(surface, right, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["border"])
    surface.blit(fonts.get(18, bold=True).render("Search & Decision-Tree Diagnostics", True, PALETTE["gold"]), (right.x + 20, right.y + 14))

    diag = getattr(ai_agent, "last_diagnostics", {}) or beliefs.diagnostics
    diag_lines = []
    if diag:
        path_txt = " -> ".join(diag.get("path_preview", [])[:3]) or "Direct"
        diag_lines.append(
            f"Search: {diag.get('search', eng.search_strategy.value)} | Expanded: {diag.get('nodes_expanded', 0)} | Frontier: {diag.get('frontier_size', 0)}"
        )
        diag_lines.append(f"Planned Path: {path_txt}")
        if "pruned_branches" in diag:
            diag_lines.append(f"Minimax α-β: {diag.get('tree_nodes', 0)} tree nodes | Pruned: {diag.get('pruned_branches', 0)} | U={diag.get('tree_value', 0)}")
        elif "chance_branches" in diag:
            diag_lines.append(f"Tree Nodes: {diag.get('tree_nodes', 0)} | Chance Branches: {diag.get('chance_branches', 0)} | Value={diag.get('tree_value', 0)}")
        elif "total_f" in diag:
            diag_lines.append(f"Heuristic: f={diag.get('total_f', 0):.2f} (g={diag.get('cost_g', 0):.2f}, h={diag.get('heuristic_h', 0):.2f})")

    draw_wrapped_text(
        surface,
        "\n".join(diag_lines) if diag_lines else "Run an action to populate search diagnostics.",
        fonts.get(13),
        PALETTE["green_muted"],
        pygame.Rect(right.x + 20, right.y + 44, right.width - 40, 68),
        line_spacing=4,
    )

    draw_wrapped_text(
        surface,
        f"Next Priority: {next_act.rationale}",
        fonts.get(13, bold=True),
        PALETTE["gold"],
        pygame.Rect(right.x + 20, right.y + 116, right.width - 40, 56),
    )

    ry = right.y + 180
    for step in beliefs.reasoning_steps[:5]:
        draw_wrapped_text(surface, f"• {step}", fonts.get(13), PALETTE["text_primary"], pygame.Rect(right.x + 20, ry, right.width - 40, 44))
        ry += 46
    return buttons


def render_final_accusation(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    surface.fill(PALETTE["bg_navy"])
    buttons = draw_play_nav(app, surface, fonts, mouse_pos)
    eng = app.engine

    card = pygame.Rect(28, 112, WINDOW_WIDTH - 56, WINDOW_HEIGHT - 140)
    draw_card(surface, card, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["red_muted"], border_width=2)
    surface.blit(fonts.get(24, bold=True).render("Final Accusation", True, PALETTE["gold"]), (card.x + 26, card.y + 22))
    surface.blit(fonts.get(15).render("Select the culprit to close the case, or declare the investigation inconclusive if proof is insufficient.", True, PALETTE["text_muted"]), (card.x + 26, card.y + 56))

    sy = card.y + 104
    for s in eng.bundle.public.suspects:
        b = Button(
            pygame.Rect(card.x + 26, sy, 460, 52),
            f"Accuse {s.name} ({s.role})",
            lambda sid=s.id: app.do_accuse(sid),
            danger=True,
            font_size=15,
        )
        b.draw(surface, fonts, mouse_pos)
        buttons.append(b)
        sy += 66

    b_inc = Button(
        pygame.Rect(card.x + 26, sy + 12, 460, 48),
        "Declare Investigation Inconclusive",
        lambda: app.do_accuse(None),
        font_size=15,
    )
    b_inc.draw(surface, fonts, mouse_pos)
    buttons.append(b_inc)

    # Right summary of player's gathered proof
    beliefs = eng.get_player_beliefs()
    ai_line = (
        f"AI Analysis Top Lead: {beliefs.top_suspect_id} ({beliefs.confidence:.0%})"
        if eng.ai_analysis_revealed
        else "AI Analysis: [Hidden by Default — reveal in AI Summary if desired]"
    )
    summary = (
        f"Discovered Evidence: {len(eng.player_obs.discovered_evidence)}/{len(eng.bundle.public.evidence_catalog)}\n"
        f"Examined Evidence: {len(eng.player_obs.examined_evidence)}\n"
        f"Contradictions Exposed: {len(eng.player_obs.contradictions)}\n\n"
        f"{ai_line}"
    )
    draw_wrapped_text(surface, summary, fonts.get(16), PALETTE["text_primary"], pygame.Rect(card.x + 540, card.y + 110, card.width - 580, 260), line_spacing=8)
    return buttons


def _draw_arena_agent_panel(
    app,
    surface: pygame.Surface,
    fonts: FontCache,
    mouse_pos: tuple[int, int],
    rect: pygame.Rect,
    title: str,
    ai_agent,
    obs,
    cur_model: AIAgentType,
    cur_search: SearchStrategy,
    on_model,
    on_search,
    accent_color: tuple[int, int, int],
    result,
) -> list[Button]:
    draw_card(surface, rect, bg_color=PALETTE["bg_charcoal"], border_color=accent_color, border_width=2)
    btns: list[Button] = []

    surface.blit(fonts.get(18, bold=True).render(f"{title}: {ai_agent.name}", True, accent_color), (rect.x + 16, rect.y + 12))
    status_str = f"Turn {obs.turn}/{obs.max_turns}  |  Clues: {len(obs.examined_evidence)}/{len(obs.discovered_evidence)}  |  Contradictions: {len(obs.contradictions)}"
    surface.blit(fonts.get(13).render(status_str, True, PALETTE["text_muted"]), (rect.x + 16, rect.y + 38))

    # Model switcher row
    mw = (rect.width - 32 - 4 * 6) // 5
    mx = rect.x + 16
    for m in (AIAgentType.IMPROVED, AIAgentType.MINIMAX, AIAgentType.EXPECTIMAX, AIAgentType.EXPECTIMINIMAX, AIAgentType.BASELINE):
        bm = Button(
            pygame.Rect(mx, rect.y + 62, mw, 30),
            AI_MODEL_LABELS[m].split(" ")[0],
            lambda mt=m: on_model(mt),
            selected=(cur_model == m),
            font_size=11,
        )
        bm.draw(surface, fonts, mouse_pos)
        btns.append(bm)
        mx += mw + 6

    # Search switcher row
    sx = rect.x + 16
    for s_alg in (SearchStrategy.ASTAR, SearchStrategy.GREEDY, SearchStrategy.UCS, SearchStrategy.BFS, SearchStrategy.DFS):
        bs = Button(
            pygame.Rect(sx, rect.y + 98, mw, 28),
            s_alg.value.upper(),
            lambda sa=s_alg: on_search(sa),
            selected=(cur_search == s_alg),
            font_size=11,
        )
        bs.draw(surface, fonts, mouse_pos)
        btns.append(bs)
        sx += mw + 6

    beliefs = ai_agent.evaluate_beliefs(obs)
    sy = rect.y + 140
    for s in obs.case.suspects:
        p = beliefs.suspicion.get(s.id, 0.2)
        surface.blit(fonts.get(13, bold=True).render(f"{s.name}: {p:.1%}", True, PALETTE["text_primary"]), (rect.x + 16, sy))
        draw_progress_bar(surface, pygame.Rect(rect.x + 16, sy + 18, rect.width - 32, 12), p, fill_color=accent_color)
        sy += 42

    diag = getattr(ai_agent, "last_diagnostics", {}) or beliefs.diagnostics
    if diag:
        path_txt = " -> ".join(diag.get("path_preview", [])[:2]) or "Direct"
        d_txt = f"Search: {diag.get('search', cur_search.value)} | Expanded: {diag.get('nodes_expanded', 0)} | {path_txt}"
    else:
        d_txt = beliefs.last_decision_summary
    draw_wrapped_text(surface, d_txt, fonts.get(13), PALETTE["green_muted"], pygame.Rect(rect.x + 16, sy + 8, rect.width - 32, 46))

    if result is not None:
        res_color = PALETTE["green_muted"] if result.outcome == "correct" else PALETTE["red_muted"]
        draw_wrapped_text(surface, f"FINAL: {result.reason}", fonts.get(13, bold=True), res_color, pygame.Rect(rect.x + 16, rect.bottom - 52, rect.width - 32, 44))
    return btns


def render_ai_vs_ai_arena(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    surface.fill(PALETTE["bg_navy"])
    buttons = draw_play_nav(app, surface, fonts, mouse_pos)
    eng = app.engine

    # Controls bar
    ctrl = pygame.Rect(28, 106, WINDOW_WIDTH - 56, 56)
    draw_card(surface, ctrl, bg_color=PALETTE["bg_charcoal"], border_color=PALETTE["border"])
    b_step = Button(
        pygame.Rect(ctrl.x + 16, ctrl.y + 10, 170, 36),
        "Step Next Turn",
        app.step_ai_vs_ai,
        accent=True,
        disabled=eng.finished,
        font_size=14,
    )
    b_auto = Button(
        pygame.Rect(ctrl.x + 200, ctrl.y + 10, 180, 36),
        "Pause Auto-Play" if app.ai_vs_ai_autoplay else "Auto-Play Match",
        app.toggle_ai_vs_ai_autoplay,
        selected=app.ai_vs_ai_autoplay,
        disabled=eng.finished,
        font_size=14,
    )
    b_step.draw(surface, fonts, mouse_pos)
    b_auto.draw(surface, fonts, mouse_pos)
    buttons.extend([b_step, b_auto])

    if eng.finished:
        b_res = Button(
            pygame.Rect(ctrl.right - 220, ctrl.y + 10, 204, 36),
            "View Final Verdict →",
            lambda: app.navigate("results"),
            accent=True,
            font_size=14,
        )
        b_res.draw(surface, fonts, mouse_pos)
        buttons.append(b_res)
    else:
        surface.blit(fonts.get(14).render(eng.last_dialogue[:78], True, PALETTE["text_primary"]), (ctrl.x + 400, ctrl.y + 18))

    panel_w = (WINDOW_WIDTH - 76) // 2
    left_rect = pygame.Rect(28, 174, panel_w, WINDOW_HEIGHT - 194)
    right_rect = pygame.Rect(48 + panel_w, 174, panel_w, WINDOW_HEIGHT - 194)

    buttons.extend(
        _draw_arena_agent_panel(
            app, surface, fonts, mouse_pos, left_rect,
            "AI 1", eng.assistant_ai, eng.player_obs,
            eng.agent_type, eng.search_strategy,
            app.select_ai_model, app.select_search_strategy,
            PALETTE["blue_accent"], eng.player_result,
        )
    )
    buttons.extend(
        _draw_arena_agent_panel(
            app, surface, fonts, mouse_pos, right_rect,
            "AI 2", eng.rival_ai, eng.rival_obs,
            eng.ai2_agent_type, eng.ai2_search_strategy,
            app.select_ai2_model, app.select_ai2_search_strategy,
            PALETTE["gold"], eng.rival_result,
        )
    )
    return buttons


def render_results(app, surface: pygame.Surface, fonts: FontCache, mouse_pos: tuple[int, int]) -> list[Button]:
    surface.fill(PALETTE["bg_navy"])
    eng = app.engine
    culprit = eng.get_suspect_profile(eng.bundle.truth.culprit_id)

    card = pygame.Rect(48, 36, WINDOW_WIDTH - 96, WINDOW_HEIGHT - 130)
    won = eng.winner == "player"
    draw_card(
        surface,
        card,
        bg_color=PALETTE["bg_charcoal"],
        border_color=PALETTE["green_muted"] if (won or eng.mode == GameMode.AI_VS_AI) else PALETTE["red_muted"],
        border_width=2,
    )

    if eng.mode == GameMode.AI_VS_AI:
        if eng.winner == "player":
            banner = f"AI 1 WINS — {eng.assistant_ai.name}!"
        elif eng.winner == "ai":
            banner = f"AI 2 WINS — {eng.rival_ai.name}!"
        else:
            banner = "AI vs AI — DRAW / INCONCLUSIVE"
        banner_col = PALETTE["gold"]
    else:
        banner = "CASE SOLVED — VICTORY!" if won else ("DRAW / INCONCLUSIVE" if eng.winner == "draw" else "INVESTIGATION FAILED")
        banner_col = PALETTE["green_muted"] if won else PALETTE["red_muted"]
    surface.blit(fonts.get(30, bold=True).render(banner, True, banner_col), (card.x + 32, card.y + 26))
    surface.blit(fonts.get(18, bold=True).render(f"True Culprit: {culprit.name} ({culprit.role})", True, PALETTE["gold"]), (card.x + 32, card.y + 72))

    body_lines: list[str] = []
    if eng.mode == GameMode.AI_VS_AI:
        if eng.player_result:
            body_lines.append(f"AI 1 ({eng.assistant_ai.name} / {eng.search_strategy.value.upper()}): {eng.player_result.reason} (Turns: {eng.player_result.actions_taken})")
        if eng.rival_result:
            body_lines.append(f"AI 2 ({eng.rival_ai.name} / {eng.ai2_search_strategy.value.upper()}): {eng.rival_result.reason} (Turns: {eng.rival_result.actions_taken})")
    else:
        if eng.player_result:
            body_lines.append(f"Outcome: {eng.player_result.reason} (Actions: {eng.player_result.actions_taken})")
        if eng.mode == GameMode.RIVAL and eng.rival_result:
            body_lines.append(f"Rival AI Result: {eng.rival_result.reason} (Actions: {eng.rival_result.actions_taken})")
    body_lines.append("")
    body_lines.append(f"Solution Summary: {eng.bundle.truth.solution_summary}")
    body_lines.append("")
    body_lines.append("True Timeline:")
    body_lines.extend(f"  • {t}" for t in eng.bundle.truth.true_timeline)

    draw_wrapped_text(
        surface,
        "\n".join(body_lines),
        fonts.get(15),
        PALETTE["text_primary"],
        pygame.Rect(card.x + 32, card.y + 114, card.width - 64, card.height - 134),
        line_spacing=5,
    )

    b_again = Button(pygame.Rect(48, WINDOW_HEIGHT - 74, 220, 44), "New Case Setup", lambda: app.navigate("mode_select"), accent=True)
    b_menu = Button(pygame.Rect(288, WINDOW_HEIGHT - 74, 180, 44), "Main Menu", lambda: app.navigate("main_menu"))
    b_again.draw(surface, fonts, mouse_pos)
    b_menu.draw(surface, fonts, mouse_pos)
    return [b_again, b_menu]
