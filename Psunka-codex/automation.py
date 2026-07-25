"""Optional, explicit keyboard/site automation helpers."""
from __future__ import annotations

import time
import re
import uuid
import logging
from dataclasses import dataclass

import config

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class AutomationResult:
    ok: bool
    message: str


def _import_pyautogui():
    try:
        import pyautogui
        return pyautogui, None
    except Exception as exc:
        return None, exc


def try_activate_window_by_title(title_substr: str | None) -> bool:
    if not title_substr:
        return False
    try:
        import pygetwindow as gw
    except Exception:
        return False
    try:
        wins = gw.getWindowsWithTitle(title_substr)
        if not wins:
            wins = [w for w in gw.getAllWindows() if title_substr.lower() in (w.title or "").lower()]
        if not wins:
            return False
        win = wins[0]
        try:
            win.activate()
        except Exception:
            win.minimize(); time.sleep(0.05); win.maximize()
        return True
    except Exception:
        return False


def category_key(category) -> str | None:
    """Return configured keyboard key for a predicted category label/id."""
    if category in config.CATEGORY_KEYS:
        return config.CATEGORY_KEYS[category]
    if isinstance(category, str):
        lowered = category.strip().lower()
        return config.CATEGORY_KEYS.get(lowered)
    return None


def press_category(category, *, press_enter: bool = True, focus_title: str | None = None) -> AutomationResult:
    """Compatibility wrapper: choose a category by mouse, not keyboard."""
    if config.AUTOMATION_SUSPENDED:
        LOG.info("Автоматизация приостановлена WAIT_USER_CONFIRMATION")
        return AutomationResult(False, "automation suspended")
    try:
        return click_category_by_mouse(int(category), submit=press_enter, focus_title=focus_title)
    except Exception as exc:
        LOG.error("Mouse category selection failed: %r", exc)
        return AutomationResult(False, f"mouse category selection failed: {exc!r}")


def send_text_to_site(text: str, *, category: int = 1, focus_title: str | None = None) -> AutomationResult:
    """Press category, Enter, paste text, and optionally submit. Used only when user enables it."""
    pyautogui, error = _import_pyautogui()
    if pyautogui is None:
        return AutomationResult(False, f"pyautogui unavailable: {error!r}")
    clean_text = sanitize_transcript_text(text)
    if not clean_text:
        return AutomationResult(False, "empty text")
    try:
        try_activate_window_by_title(focus_title)
        key = category_key(category)
        if not key:
            LOG.warning("Unknown category: %s", category)
            return AutomationResult(False, f"unknown category: {category}")
        LOG.info("Category: %s", category)
        LOG.info("Category selected by mouse: %s", category)
        mouse_result = click_category_by_mouse(int(category), submit=False, focus_title=focus_title)
        if not mouse_result.ok:
            return mouse_result
        time.sleep(config.AUTOMATION_KEY_DELAY_SECONDS)
        pyautogui.press("enter")
        if not wait_for_text_field(pyautogui):
            return AutomationResult(False, "text field did not appear")
        if config.USE_CLIPBOARD_PASTE:
            import pyperclip
            pyperclip.copy(clean_text)
            pyautogui.hotkey("ctrl", "v")
        else:
            pyautogui.typewrite(clean_text, interval=0.01)
        if config.SITE_SUBMIT_AFTER_PASTE:
            time.sleep(config.SITE_AFTER_TYPE_DELAY_SECONDS)
            pyautogui.press("enter")
        return AutomationResult(True, "sent text to site")
    except Exception as exc:
        return AutomationResult(False, f"send failed: {exc!r}")


def sanitize_transcript_text(text: str) -> str:
    """Remove GUI/category prefixes and accidental category digits before site paste."""
    value = (text or "").strip()
    value = re.sub(r"^\[[^\]]+\]\s*", "", value)
    value = re.sub(r"^\[Category:\s*\d+\]\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"^[1-4]\s*(?=[^\d\s])", "", value)
    return value.strip()


def wait_for_text_field(pyautogui) -> bool:
    """Wait until the site transcript input is focused without repeated Enter presses."""
    deadline = time.time() + config.TEXT_FIELD_READY_TIMEOUT_SECONDS
    while time.time() <= deadline:
        if _probe_text_field(pyautogui):
            return True
        time.sleep(config.TEXT_FIELD_READY_CHECK_INTERVAL_SECONDS)
    return False


def _probe_text_field(pyautogui) -> bool:
    if not config.USE_CLIPBOARD_PASTE:
        time.sleep(config.SITE_PRE_OPEN_DELAY_SECONDS)
        return True
    try:
        import pyperclip
        marker = f"__psunka_probe_{uuid.uuid4().hex}__"
        previous = pyperclip.paste()
        pyperclip.copy(marker)
        pyautogui.hotkey("ctrl", "a")
        pyautogui.press("backspace")
        pyautogui.hotkey("ctrl", "v")
        time.sleep(config.AUTOMATION_KEY_DELAY_SECONDS)
        pyautogui.hotkey("ctrl", "a")
        pyautogui.hotkey("ctrl", "c")
        focused_text = pyperclip.paste()
        pyautogui.press("backspace")
        pyperclip.copy(previous)
        return focused_text == marker
    except Exception:
        return False

@dataclass(frozen=True)
class TemplateMatch:
    x: int
    y: int
    width: int
    height: int
    score: float

    @property
    def center(self) -> tuple[int, int]:
        return self.x + self.width // 2, self.y + self.height // 2


def find_template_on_screen(template_name: str, threshold: float | None = None) -> TemplateMatch | None:
    """Find a UI template inside the single configured Toloka search region."""
    import cv2
    import mss
    import numpy as np
    from pathlib import Path
    threshold = config.TOLOKA_TEMPLATE_THRESHOLD if threshold is None else threshold
    path = Path(__file__).resolve().parent / "templates" / template_name
    template = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if template is None:
        LOG.warning("Шаблон не найден: %s", path)
        return None
    from toloka_watcher import load_region
    region = load_region()
    if region is None:
        LOG.warning("Общая область Toloka не выбрана; поиск по всему экрану запрещён")
        return None
    with mss.mss() as sct:
        shot = sct.grab(region.as_mss())
    frame = cv2.cvtColor(np.array(shot), cv2.COLOR_BGRA2GRAY)
    result = cv2.matchTemplate(frame, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(result)
    if float(score) < threshold:
        LOG.warning("Шаблон %s не найден, score=%.3f", template_name, score)
        return None
    LOG.info("Шаблон %s найден: %s score=%.3f", template_name, loc, score)
    return TemplateMatch(region.left + int(loc[0]), region.top + int(loc[1]), int(template.shape[1]), int(template.shape[0]), float(score))


def click_category_by_mouse(category: int, *, submit: bool = True, focus_title: str | None = None) -> AutomationResult:
    """Select category by mouse through category_panel.png and send_button.png inside Toloka region."""
    pyautogui, error = _import_pyautogui()
    if pyautogui is None:
        return AutomationResult(False, f"pyautogui unavailable: {error!r}")
    if category not in (1, 2, 3, 4):
        return AutomationResult(False, f"unknown category: {category}")
    try:
        try_activate_window_by_title(focus_title)
        panel = find_template_on_screen("category_panel.png")
        if panel is None:
            return AutomationResult(False, "category panel not found")
        dx, dy = config.CATEGORY_PANEL_OFFSETS[category]
        x, y = panel.x + dx, panel.y + dy
        LOG.info("Клик категории %s по координатам (%s, %s)", category, x, y)
        pyautogui.moveTo(x, y)
        pyautogui.click()
        if submit:
            time.sleep(config.AUTOMATION_KEY_DELAY_SECONDS)
            button = find_template_on_screen("send_button.png")
            if button is None:
                return AutomationResult(False, "send button not found")
            pyautogui.moveTo(*button.center)
            pyautogui.click()
        return AutomationResult(True, f"clicked category {category}")
    except Exception as exc:
        LOG.error("Ошибка автоматизации Toloka: %r", exc)
        return AutomationResult(False, f"mouse automation failed: {exc!r}")
