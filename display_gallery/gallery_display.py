"""
Audience-facing fullscreen Pygame display for "Quantifying Kindness".

Two visual modes:
  - IDLE   — no visitor detected: title, ambient breathing glow, today's hearts.
  - ACTIVE — visitor session live: animated heart counter, kindness index with
             fill meter, ambient colour glow, celebration hearts when score ≥ 7.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pygame

from .state import GalleryState, SharedState

# ---------------------------------------------------------------------------
# Colour palette  (RGB)
# ---------------------------------------------------------------------------
BG          = (6,   6,   8)
GOLD        = (220, 170, 50)
AMBER       = (200, 130, 40)
TEAL        = (60,  180, 180)
WHITE       = (240, 240, 240)
CREAM       = (230, 220, 200)
DIM         = (75,  78,  88)
DIM_BRIGHT  = (120, 122, 132)

# Score→glow colour stops  [(score, RGB), ...]
_GLOW_STOPS: List[Tuple[float, Tuple[int, int, int]]] = [
    (1.0,  (20,  50,  130)),   # cool deep blue
    (4.0,  (25,  120, 145)),   # teal
    (7.0,  (165, 105, 28)),    # warm amber
    (10.0, (210, 160, 48)),    # bright gold
]

# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * max(0.0, min(1.0, t))


def _lerp_color(c1: Tuple, c2: Tuple, t: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))  # type: ignore[return-value]


def _score_to_glow_color(score: float) -> Tuple[int, int, int]:
    for i in range(len(_GLOW_STOPS) - 1):
        s1, c1 = _GLOW_STOPS[i]
        s2, c2 = _GLOW_STOPS[i + 1]
        if s1 <= score <= s2:
            t = (score - s1) / (s2 - s1)
            return _lerp_color(c1, c2, t)
    return _GLOW_STOPS[-1][1]


def _heart_polygon(cx: float, cy: float, size: float,
                   n: int = 48) -> List[Tuple[int, int]]:
    """
    Points of a smooth heart using the classic parametric curve:
      x = 16 sin³(t),  y = 13 cos(t) − 5 cos(2t) − 2 cos(3t) − cos(4t)
    Scaled so the full height ≈ 2*size pixels.
    """
    scale = size / 13.0
    pts: List[Tuple[int, int]] = []
    for i in range(n):
        t = math.tau * i / n
        x =  16 * math.sin(t) ** 3
        y = -(13 * math.cos(t) - 5 * math.cos(2 * t)
              - 2 * math.cos(3 * t) - math.cos(4 * t))
        pts.append((int(cx + x * scale), int(cy + y * scale)))
    return pts


def _draw_heart(surf: pygame.Surface, cx: float, cy: float,
                size: float, color: Tuple, alpha: int = 255) -> None:
    """Draw a filled heart.  On SRCALPHA surfaces supply alpha 0-255."""
    if size < 3:
        return
    pts = _heart_polygon(cx, cy, size)
    flags = surf.get_flags()
    if (flags & pygame.SRCALPHA) and alpha < 255:
        pygame.draw.polygon(surf, (*color, alpha), pts)
    else:
        pygame.draw.polygon(surf, color, pts)


def _make_glow_surface(color: Tuple[int, int, int],
                        radius: int) -> pygame.Surface:
    """
    Fast soft radial glow via small→large scale-up trick.
    Returns a plain (non-SRCALPHA) surface for use with BLEND_ADD.
    The circles are concentric with exponentially decreasing brightness.
    """
    BASE = 60
    half = BASE // 2
    small = pygame.Surface((BASE, BASE))
    small.fill((0, 0, 0))
    for r, factor in [(28, 1.00), (22, 0.65), (16, 0.35),
                      (10, 0.15), (5,  0.07)]:
        c = tuple(min(255, int(v * factor)) for v in color)
        pygame.draw.circle(small, c, (half, half), r)
    target = radius * 2
    return pygame.transform.smoothscale(small, (target, target))


# ---------------------------------------------------------------------------
# Particle types
# ---------------------------------------------------------------------------

@dataclass
class HeartParticle:
    x: float
    y: float
    vx: float
    vy: float
    size: float
    alpha: float
    color: Tuple[int, int, int]
    wobble_phase: float = field(
        default_factory=lambda: random.uniform(0, math.tau))
    wobble_speed: float = field(
        default_factory=lambda: random.uniform(1.0, 2.5))


@dataclass
class DriftDot:
    x: float
    y: float
    vy: float
    radius: float
    alpha: float
    phase: float = field(default_factory=lambda: random.uniform(0, math.tau))


# ---------------------------------------------------------------------------
# Main display class
# ---------------------------------------------------------------------------

class GalleryDisplay:
    """
    Runs a Pygame event loop in the calling thread (must be main thread).
    Reads from SharedState each frame; never writes to it.
    """

    TARGET_FPS  = 60
    GLOW_RADIUS = 460
    MAX_CELEB   = 110   # max celebration heart particles
    DRIFT_COUNT = 65    # idle drift dot count

    def __init__(self, shared: SharedState, fullscreen: bool = True) -> None:
        self._shared    = shared
        self._fullscreen = fullscreen

        # Smooth animated display values
        self._t            = 0.0
        self._display_score = 5.0
        self._fill_ratio    = (5.0 - 1.0) / 9.0

        # Heart counter animation
        self._last_heart_count = 0
        self._heart_bounce_t   = 0.0   # 1.0 → 0.0, drives bounce scale

        # Transition tracking
        self._prev_active = False

        # Particle lists
        self._celebration: List[HeartParticle] = []
        self._drift:        List[DriftDot]      = []

        # Glow surface cache
        self._glow_base:         Optional[pygame.Surface] = None
        self._glow_color_cached: Optional[Tuple]           = None

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Blocking main loop.  Returns when user quits or shared.shutdown set."""
        pygame.init()
        pygame.display.set_caption("Quantifying Kindness")

        if self._fullscreen:
            screen = pygame.display.set_mode(
                (0, 0), pygame.FULLSCREEN | pygame.HWSURFACE | pygame.DOUBLEBUF)
        else:
            screen = pygame.display.set_mode((1280, 720))

        pygame.mouse.set_visible(False)
        W, H = screen.get_size()
        clock = pygame.time.Clock()

        fonts = self._load_fonts(H)

        # Persistent SRCALPHA composite surface for alpha-blended elements
        composite = pygame.Surface((W, H), pygame.SRCALPHA)

        self._drift = [
            DriftDot(
                x=random.uniform(0, W),
                y=random.uniform(0, H),
                vy=random.uniform(-18, -6),
                radius=random.uniform(1.5, 3.2),
                alpha=random.uniform(12, 50),
            )
            for _ in range(self.DRIFT_COUNT)
        ]

        try:
            while not self._shared.shutdown:
                raw_dt = clock.tick(self.TARGET_FPS)
                dt = min(raw_dt / 1000.0, 0.05)
                self._t += dt

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self._shared.shutdown = True
                    elif event.type == pygame.KEYDOWN:
                        if event.key in (pygame.K_ESCAPE, pygame.K_q):
                            self._shared.shutdown = True

                state = self._shared.snapshot()
                self._advance(state, dt, W, H)

                screen.fill(BG)
                composite.fill((0, 0, 0, 0))

                if state.is_active:
                    self._render_active(screen, composite, state, W, H, fonts)
                else:
                    self._render_idle(screen, composite, state, W, H, fonts)

                screen.blit(composite, (0, 0))
                pygame.display.flip()

        finally:
            pygame.quit()

    # ------------------------------------------------------------------
    # Font loading
    # ------------------------------------------------------------------

    def _load_fonts(self, H: int) -> Dict[str, pygame.font.Font]:
        """
        Try a prioritised list of system fonts; fall back to Pygame default.
        Returns a dict of role→Font objects scaled to screen height.
        """
        candidates = [
            "dejavusans", "noto", "ubuntu",
            "liberationsans", "freesans", "arial", None,
        ]

        def try_font(name: Optional[str], size: int) -> Optional[pygame.font.Font]:
            try:
                if name is None:
                    return pygame.font.Font(None, size)
                f = pygame.font.SysFont(name, size)
                # Confirm ♥ is renderable (width > 3 means it wasn't a fallback box)
                if f.render("♥", True, (255, 255, 255)).get_width() > 3:
                    return f
            except Exception:
                pass
            return None

        best: Optional[str] = None
        for name in candidates:
            if try_font(name, 40) is not None:
                best = name
                break

        scale = H / 1080.0

        def F(size: int) -> pygame.font.Font:
            f = try_font(best, int(size * scale))
            if f is None:
                f = pygame.font.Font(None, int(size * scale))
            return f

        return {
            "counter":   F(190),   # large heart count
            "score_big": F(115),   # kindness index value
            "title":     F(74),    # idle title
            "subtitle":  F(36),    # idle subtitle / today's hearts
            "label_sm":  F(24),    # small spaced labels
        }

    # ------------------------------------------------------------------
    # Animation advance (called every frame before render)
    # ------------------------------------------------------------------

    def _advance(self, state: GalleryState, dt: float, W: int, H: int) -> None:
        # Smooth score tracking
        target_score = state.current_score if state.is_active else 5.0
        self._display_score = _lerp(
            self._display_score, target_score, min(1.0, dt * 2.5))
        target_fill = (self._display_score - 1.0) / 9.0
        self._fill_ratio = _lerp(self._fill_ratio, target_fill, min(1.0, dt * 2.0))

        # Heart bounce trigger
        if state.heart_count > self._last_heart_count:
            self._heart_bounce_t = 1.0
            self._last_heart_count = state.heart_count
        self._heart_bounce_t = max(0.0, self._heart_bounce_t - dt * 3.5)

        # Spawn celebration hearts when score >= 7
        if state.celebrating:
            # ~7 per second with Poisson-ish approach
            rate = dt * 7.0
            while rate > 0:
                if random.random() < min(rate, 1.0):
                    color = random.choice(
                        [GOLD, AMBER, (228, 150, 58), (212, 182, 72)])
                    self._celebration.append(HeartParticle(
                        x=random.uniform(0.08, 0.92) * W,
                        y=H + 45,
                        vx=random.uniform(-28, 28),
                        vy=random.uniform(-95, -55),
                        size=random.uniform(16, 50),
                        alpha=random.uniform(165, 235),
                        color=color,
                    ))
                rate -= 1.0

        # Update celebration hearts
        surviving = []
        for p in self._celebration:
            wobble = math.sin(self._t * p.wobble_speed + p.wobble_phase) * 20
            p.x += (p.vx + wobble) * dt
            p.y += p.vy * dt
            p.alpha -= 52 * dt
            if p.alpha > 0 and p.y > -90:
                surviving.append(p)
        self._celebration = surviving[-self.MAX_CELEB:]

        # Update idle drift dots (wrap vertically)
        for d in self._drift:
            d.y += d.vy * dt
            if d.y < -10:
                d.y = H + 10
                d.x = random.uniform(0, W)

        # Reset on session end
        if not state.is_active and self._prev_active:
            self._celebration.clear()
            self._display_score = 5.0
            self._fill_ratio = (5.0 - 1.0) / 9.0
            self._last_heart_count = 0
        self._prev_active = state.is_active

    # ------------------------------------------------------------------
    # Glow helpers
    # ------------------------------------------------------------------

    def _get_glow_base(self, color: Tuple) -> pygame.Surface:
        if self._glow_color_cached != color:
            self._glow_base = _make_glow_surface(color, self.GLOW_RADIUS)
            self._glow_color_cached = color
        return self._glow_base  # type: ignore[return-value]

    def _blit_glow(self, screen: pygame.Surface,
                   cx: int, cy: int, color: Tuple, intensity: float) -> None:
        """Blit a glow centred at (cx, cy) with the given color & intensity 0-1."""
        base = self._get_glow_base(color)
        glow = base.copy()
        f = min(255, int(intensity * 255))
        glow.fill((f, f, f), special_flags=pygame.BLEND_RGB_MULT)
        screen.blit(
            glow,
            (cx - self.GLOW_RADIUS, cy - self.GLOW_RADIUS),
            special_flags=pygame.BLEND_ADD,
        )

    # ------------------------------------------------------------------
    # IDLE renderer
    # ------------------------------------------------------------------

    def _render_idle(self, screen: pygame.Surface, comp: pygame.Surface,
                     state: GalleryState, W: int, H: int,
                     fonts: Dict) -> None:
        cx = W // 2
        cy = H // 2

        # Breathing glow — slow 8-second cycle
        breath = (math.sin(self._t * 0.42) + 1) / 2   # 0 → 1
        intensity = 0.28 + breath * 0.22
        self._blit_glow(screen, cx, cy - 40, (22, 68, 100), intensity)

        # Drift dots on composite surface
        for d in self._drift:
            r = max(1, int(d.radius))
            a = int(d.alpha * (0.55 + 0.45 * math.sin(self._t * 0.28 + d.phase)))
            pygame.draw.circle(comp, (48, 155, 165, a), (int(d.x), int(d.y)), r)

        # Title
        title = fonts["title"].render("Quantifying Kindness", True, CREAM)
        screen.blit(title, (cx - title.get_width() // 2, cy - 55))

        # Thin dividing rule
        rule_w = max(220, title.get_width() // 2)
        rule_y = cy + 22
        pygame.draw.line(screen, (55, 60, 68),
                         (cx - rule_w, rule_y), (cx + rule_w, rule_y), 1)

        # Hearts today
        if state.today_hearts > 0:
            heart_word = "heart" if state.today_hearts == 1 else "hearts"
            txt = f"♥  {state.today_hearts}  {heart_word} earned today"
            sub = fonts["subtitle"].render(txt, True, AMBER)
        else:
            sub = fonts["subtitle"].render(
                "be the first to earn a heart", True, DIM_BRIGHT)
        screen.blit(sub, (cx - sub.get_width() // 2, cy + 46))

    # ------------------------------------------------------------------
    # ACTIVE renderer
    # ------------------------------------------------------------------

    def _render_active(self, screen: pygame.Surface, comp: pygame.Surface,
                       state: GalleryState, W: int, H: int,
                       fonts: Dict) -> None:
        cx = W // 2

        # --- Ambient glow (colour shifts with score) ---
        glow_col = _score_to_glow_color(self._display_score)
        pulse = (math.sin(self._t * 1.35) + 1) / 2
        intensity = 0.52 + pulse * 0.28
        self._blit_glow(screen, cx, H // 2 - 60, glow_col, intensity)

        # --- Floating celebration hearts (behind UI text) ---
        for p in self._celebration:
            a = max(0, min(255, int(p.alpha)))
            _draw_heart(comp, p.x, p.y, p.size, p.color, a)

        # ----------------------------------------------------------------
        # Upper section — large heart + counter
        # ----------------------------------------------------------------
        heart_cy = int(H * 0.265)

        # Bounce scale: smooth sine pop over 0.3 s
        bounce_extra = 0.28 * math.sin(self._heart_bounce_t * math.pi) * max(0.0, self._heart_bounce_t)
        heart_size = int(H * 0.135 * (1.0 + bounce_extra))

        h_color = GOLD if state.celebrating else AMBER
        _draw_heart(screen, cx, heart_cy, heart_size, h_color)

        # Soft inner glow on the heart
        inner_glow_col = _lerp_color((160, 100, 20), GOLD, (self._display_score - 5) / 5)
        self._blit_glow(screen, cx, heart_cy, inner_glow_col, 0.35)

        # Counter number
        count_surf = fonts["counter"].render(str(state.heart_count), True, WHITE)
        count_y = heart_cy + heart_size + int(H * 0.025)
        screen.blit(count_surf, (cx - count_surf.get_width() // 2, count_y))

        # "H E A R T S" label
        lbl = fonts["label_sm"].render("H E A R T S", True, DIM_BRIGHT)
        screen.blit(lbl,
                    (cx - lbl.get_width() // 2,
                     count_y + count_surf.get_height() + int(H * 0.006)))

        # ----------------------------------------------------------------
        # Lower section — kindness index + fill meter
        # ----------------------------------------------------------------
        idx_y = int(H * 0.636)

        # "K I N D N E S S   I N D E X" label
        idx_lbl = fonts["label_sm"].render(
            "K I N D N E S S   I N D E X", True, DIM_BRIGHT)
        screen.blit(idx_lbl, (cx - idx_lbl.get_width() // 2, idx_y - 38))

        # Score value — colour interpolated teal→gold
        score_col: Tuple = _lerp_color(TEAL, GOLD, (self._display_score - 1.0) / 9.0)
        score_surf = fonts["score_big"].render(
            f"{self._display_score:.1f}", True, score_col)
        screen.blit(score_surf, (cx - score_surf.get_width() // 2, idx_y))

        # ---- Fill meter ----
        meter_y = int(H * 0.834)
        meter_w = int(W * 0.38)
        meter_h = max(10, int(H * 0.016))
        meter_x = cx - meter_w // 2

        # Background bar
        pygame.draw.rect(screen, (20, 24, 34),
                         (meter_x, meter_y, meter_w, meter_h))

        # Animated gradient fill
        fill_px = int(meter_w * max(0.0, min(1.0, self._fill_ratio)))
        if fill_px > 1:
            for i in range(fill_px):
                t = i / max(1, meter_w)
                c: Tuple = _lerp_color((28, 135, 148), GOLD, t)
                pygame.draw.line(screen, c,
                                 (meter_x + i, meter_y + 1),
                                 (meter_x + i, meter_y + meter_h - 2))

            # Soft glow at the fill leading edge
            edge_x = meter_x + fill_px
            for di in range(8):
                a = int(90 * (1 - di / 8))
                ec: Tuple = (*glow_col, a)
                pygame.draw.line(comp, ec,
                                 (edge_x + di, meter_y - 2),
                                 (edge_x + di, meter_y + meter_h + 2))
                if di > 0:
                    pygame.draw.line(comp, ec,
                                     (edge_x - di, meter_y - 2),
                                     (edge_x - di, meter_y + meter_h + 2))

        # Outline
        pygame.draw.rect(screen, (40, 46, 58),
                         (meter_x, meter_y, meter_w, meter_h), 1)

        # Side labels
        lo = fonts["label_sm"].render("1", True, (45, 78, 92))
        hi = fonts["label_sm"].render("10", True, GOLD)
        half_h = (meter_h - lo.get_height()) // 2
        screen.blit(lo, (meter_x - lo.get_width() - 9, meter_y + half_h))
        screen.blit(hi, (meter_x + meter_w + 9, meter_y + half_h))

        # ---- Celebration warmth pulse overlay ----
        if state.celebrating:
            p_alpha = int(10 + 8 * math.sin(self._t * 5.5))
            if p_alpha > 0:
                pulse_s = pygame.Surface((W, H), pygame.SRCALPHA)
                pulse_s.fill((*GOLD, p_alpha))
                screen.blit(pulse_s, (0, 0))
