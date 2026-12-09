"""Main Pygame application controller and screen router."""

from __future__ import annotations

import pygame

from mindheist.ai.learning import load_learning_memory, reset_learning_memory
from mindheist.ai.trainer import SelfPlayTrainer
from mindheist.case_generator import generate_case
from mindheist.case_loader import load_all_cases
from mindheist.config import (
    AIAgentType,
    APP_TITLE,
    Difficulty,
    FPS,
    GameMode,
    QuestionStyle,
    SuspectResponseType,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
)
from mindheist.engine import (
    InvestigationEngine,
    load_session_snapshot,
    load_settings,
    save_session_snapshot,
    save_settings,
)
from mindheist.ui.screens_menu import (
    render_case_briefing,
    render_case_select,
    render_difficulty_select,
    render_instructions,
    render_main_menu,
    render_mode_select,
    render_settings,
    render_splash,
    render_training_center,
)
from mindheist.ui.screens_play import (
    render_ai_reasoning,
    render_evidence_board,
    render_evidence_detail,
    render_final_accusation,
    render_interrogation,
    render_investigation_log,
    render_location_investigation,
    render_results,
    render_suspect_overview,
)
from mindheist.ui.theme import Button, ConfirmModal, FontCache, Toast


SCREEN_RENDERERS = {
    "splash": render_splash,
    "main_menu": render_main_menu,
    "mode_select": render_mode_select,
    "difficulty_select": render_difficulty_select,
    "case_select": render_case_select,
    "case_briefing": render_case_briefing,
    "suspect_overview": render_suspect_overview,
    "location_investigation": render_location_investigation,
    "evidence_detail": render_evidence_detail,
    "evidence_board": render_evidence_board,
    "interrogation": render_interrogation,
    "investigation_log": render_investigation_log,
    "ai_reasoning": render_ai_reasoning,
    "final_accusation": render_final_accusation,
    "results": render_results,
    "settings": render_settings,
    "instructions": render_instructions,
    "training_center": render_training_center,
}


class MindHeistApp:
    """Top-level Pygame application managing screens, state, and user feedback."""

    def __init__(self, headless: bool = False) -> None:
        pygame.init()
        flags = 0 if headless else pygame.DOUBLEBUF
        self.surface = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT), flags)
        pygame.display.set_caption(APP_TITLE)
        self.clock = pygame.time.Clock()
        self.fonts = FontCache()
        self.toast = Toast()
        self.modal: ConfirmModal | None = None
        self.running = True

        self.cases = load_all_cases()
        self.settings = load_settings()
        self.memory = load_learning_memory()
        self.trainer = SelfPlayTrainer(memory=self.memory)
        self._proc_seed_counter = 2001

        self.screen = "splash"
        self.selected_mode = GameMode.DETECTIVE
        self.selected_difficulty = Difficulty.MEDIUM
        self.selected_case_index = 0
        self.selected_player_suspect_id = self.cases[0].public.suspects[0].id

        self.engine: InvestigationEngine | None = None
        self.selected_suspect_id = self.cases[0].public.suspects[0].id
        self.selected_evidence_id: str | None = None
        self.active_buttons: list[Button] = []

    def navigate(self, screen_name: str) -> None:
        if screen_name in SCREEN_RENDERERS:
            self.screen = screen_name

    def quit_game(self) -> None:
        self.running = False

    def select_mode(self, mode: GameMode) -> None:
        self.selected_mode = mode
        self.toast.show(f"Mode set to {mode.value.title()}")

    def select_difficulty(self, diff: Difficulty) -> None:
        self.selected_difficulty = diff
        self.toast.show(f"Difficulty set to {diff.value.title()}")

    def select_case(self, idx: int) -> None:
        self.selected_case_index = idx
        self.selected_player_suspect_id = self.cases[idx].public.suspects[0].id
        self.toast.show(f"Selected Case: {self.cases[idx].public.title}")

    def select_player_suspect(self, suspect_id: str) -> None:
        self.selected_player_suspect_id = suspect_id

    def generate_procedural_case(self) -> None:
        bundle, used_seed = generate_case(seed=self._proc_seed_counter, avoid_repetition=True)
        self._proc_seed_counter = used_seed + 1
        if len(self.cases) > 5:
            self.cases[-1] = bundle
        else:
            self.cases.append(bundle)
        self.selected_case_index = len(self.cases) - 1
        self.selected_player_suspect_id = bundle.public.suspects[0].id
        self.toast.show(f"Generated Case: {bundle.public.title} (seed {used_seed})")

    def toggle_ai_analysis(self) -> None:
        if self.engine is None:
            return
        self.engine.ai_analysis_revealed = not self.engine.ai_analysis_revealed
        state = "revealed" if self.engine.ai_analysis_revealed else "hidden"
        self.toast.show(f"AI Analysis {state}.", is_warning=self.engine.ai_analysis_revealed)

    def start_ai_training(self, episodes: int = 30) -> None:
        self.trainer.start(episodes=episodes, difficulty=self.selected_difficulty)
        self.toast.show(f"Self-play training started ({episodes} episodes)...")

    def toggle_pause_training(self) -> None:
        if self.trainer.progress.paused:
            self.trainer.resume()
        else:
            self.trainer.pause()

    def request_reset_learning(self) -> None:
        self.modal = ConfirmModal(
            "Reset Learned AI Memory?",
            "This will erase all Q-table values and training statistics stored in ./data/ai_memory.json.",
            on_confirm=self._confirm_reset_learning,
            on_cancel=self._cancel_modal,
            confirm_label="Reset Memory",
            cancel_label="Cancel",
        )

    def _confirm_reset_learning(self) -> None:
        self.modal = None
        self.memory = reset_learning_memory()
        self.trainer.memory = self.memory
        self.toast.show("Learned AI memory reset.", is_warning=True)

    def update_setting(self, key: str, value) -> None:
        self.settings[key] = value
        save_settings(self.settings)
        self.toast.show("Settings saved.")

    def start_new_investigation(self) -> None:
        bundle = self.cases[self.selected_case_index]
        agent_type = AIAgentType(self.settings.get("ai_agent", AIAgentType.IMPROVED.value))
        self.engine = InvestigationEngine(
            bundle=bundle,
            mode=self.selected_mode,
            difficulty=self.selected_difficulty,
            agent_type=agent_type,
            player_suspect_id=self.selected_player_suspect_id,
            seed=42 + self.selected_case_index,
            memory=self.memory,
        )
        self.selected_suspect_id = bundle.public.suspects[0].id
        self.selected_evidence_id = None
        if self.selected_mode == GameMode.SUSPECT:
            self.navigate("interrogation")
        else:
            self.navigate("location_investigation")
        self.toast.show(f"Investigation started: {bundle.public.title}")

    def has_saved_case(self) -> bool:
        return load_session_snapshot() is not None

    def save_current_case(self) -> None:
        if self.engine is None:
            return
        save_session_snapshot(self.engine.to_snapshot())
        self.toast.show("Case progress saved to ./saves/autosave.json")

    def resume_saved_case(self) -> None:
        snap = load_session_snapshot()
        if not snap:
            self.toast.show("No saved case found.", is_warning=True)
            return
        case_idx = next((i for i, c in enumerate(self.cases) if c.public.case_id == snap["case_id"]), 0)
        self.selected_case_index = case_idx
        self.selected_mode = GameMode(snap["mode"])
        self.selected_difficulty = Difficulty(snap["difficulty"])
        self.selected_player_suspect_id = snap.get("player_suspect_id", self.cases[case_idx].public.suspects[0].id)
        self.start_new_investigation()
        assert self.engine is not None
        # Restore discovered & examined sets
        p_obs = snap.get("player_obs", {})
        self.engine.player_obs.searched_locations = set(p_obs.get("searched_locations", []))
        self.engine.player_obs.discovered_evidence = set(p_obs.get("discovered_evidence", []))
        self.engine.player_obs.examined_evidence = set(p_obs.get("examined_evidence", []))
        self.engine.player_obs.turn = int(p_obs.get("turn", 0))
        self.toast.show("Resumed saved case.")

    def request_abandon_to_menu(self) -> None:
        if self.engine and not self.engine.finished:
            self.modal = ConfirmModal(
                "Abandon Active Investigation?",
                "Unsaved progress in the current case will be lost unless you save first.",
                on_confirm=self._confirm_abandon,
                on_cancel=self._cancel_modal,
            )
        else:
            self.navigate("main_menu")

    def _confirm_abandon(self) -> None:
        self.modal = None
        self.engine = None
        self.navigate("main_menu")

    def _cancel_modal(self) -> None:
        self.modal = None

    # ------------------------------------------------------------------
    # Gameplay action callbacks
    # ------------------------------------------------------------------
    def select_suspect(self, suspect_id: str) -> None:
        self.selected_suspect_id = suspect_id

    def open_interrogation(self, suspect_id: str) -> None:
        self.selected_suspect_id = suspect_id
        self.navigate("interrogation")

    def select_evidence(self, evidence_id: str) -> None:
        self.selected_evidence_id = evidence_id

    def open_evidence_detail(self, evidence_id: str) -> None:
        self.selected_evidence_id = evidence_id
        self.navigate("evidence_detail")

    def do_search_location(self, location_id: str) -> None:
        if not self.engine:
            return
        msg = self.engine.player_search_location(location_id)
        self.toast.show(msg)
        if self.engine.finished:
            self.navigate("results")

    def do_examine_evidence(self, evidence_id: str) -> None:
        if not self.engine:
            return
        msg = self.engine.player_examine_evidence(evidence_id)
        self.toast.show(msg)
        if self.engine.finished:
            self.navigate("results")

    def do_interrogate(self, suspect_id: str, style: QuestionStyle) -> None:
        if not self.engine:
            return
        self.engine.player_interrogate(suspect_id, style)
        self.toast.show(f"Questioned {self.engine.get_suspect_profile(suspect_id).name} ({style.value}).")
        if self.engine.finished:
            self.navigate("results")

    def do_present_evidence(self, suspect_id: str, evidence_id: str) -> None:
        if not self.engine:
            return
        self.engine.player_present_evidence(suspect_id, evidence_id)
        ev_name = self.engine.bundle.public.evidence_catalog[evidence_id].name
        self.toast.show(f"Presented {ev_name}.")
        if self.engine.finished:
            self.navigate("results")

    def do_suspect_response(self, response_type: SuspectResponseType) -> None:
        if not self.engine:
            return
        msg = self.engine.submit_suspect_response(response_type)
        self.toast.show(msg)
        if self.engine.finished:
            self.navigate("results")

    def do_accuse(self, suspect_id: str | None) -> None:
        if not self.engine:
            return
        self.engine.player_accuse(suspect_id)
        self.navigate("results")

    # ------------------------------------------------------------------
    # Main Loop & Rendering
    # ------------------------------------------------------------------
    def render_frame(self, mouse_pos: tuple[int, int] = (0, 0)) -> None:
        renderer = SCREEN_RENDERERS[self.screen]
        self.active_buttons = renderer(self, self.surface, self.fonts, mouse_pos)
        self.toast.draw(self.surface, self.fonts)
        if self.modal:
            self.modal.draw(self.surface, self.fonts, mouse_pos)
        pygame.display.flip()

    def run(self) -> None:
        while self.running:
            dt_ms = self.clock.tick(FPS)
            self.toast.update(dt_ms)
            if self.trainer.progress.active and not self.trainer.progress.paused:
                self.trainer.run_batch(batch_size=3)
            mouse_pos = pygame.mouse.get_pos()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif self.modal:
                    self.modal.handle_event(event)
                else:
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_RETURN and self.screen == "splash":
                        self.navigate("main_menu")
                    for btn in self.active_buttons:
                        if btn.handle_event(event):
                            break

            self.render_frame(mouse_pos)
        pygame.quit()
