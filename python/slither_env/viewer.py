"""Minimal debug viewer (needs pygame: ``uv pip install -e '.[viewer]'``).

    python -m slither_env.viewer            # agent 0 wanders randomly
    python -m slither_env.viewer --human    # steer agent 0 with the mouse, boost with click/space

The right-hand panel shows what agent 0 observes (forward = up).
    SDL_VIDEODRIVER=dummy python -m slither_env.viewer --save shot.png --frames 300

Keys: Q/Esc quit, R reset, O toggle observation panel, +/- zoom.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from .env import SlitherVecEnv

WORLD_W, PANEL_W, H = 900, 300, 800
OBS_COLORS = {  # channel -> RGB used in the observation composite
    0: (255, 200, 40),  # food
    1: (60, 220, 90),  # own body
    2: (230, 60, 60),  # enemy body
    3: (255, 255, 255),  # enemy head
    6: (70, 70, 110),  # outside arena
}


def bot_color(i: int) -> tuple[int, int, int]:
    # Golden-ratio hues, squeezed to skip the green band reserved for agents.
    h = (i * 0.618034) % 1.0
    h = 0.45 + h * 0.75 if h > 0.2 else h
    h %= 1.0
    r, g, b = (abs(h * 6 - 3) - 1, 2 - abs(h * 6 - 2), 2 - abs(h * 6 - 4))
    return tuple(int(80 + 150 * min(max(c, 0.0), 1.0)) for c in (r, g, b))


def obs_image(grid: np.ndarray) -> np.ndarray:
    c, g, _ = grid.shape
    img = np.zeros((g, g, 3), dtype=np.float32)
    for ch in (6, 0, 2, 1, 3):  # draw order: background first
        mask = np.clip(grid[ch], 0.0, 1.0)[..., None]
        img = img * (1 - mask) + mask * np.array(OBS_COLORS[ch], dtype=np.float32)
    return img.astype(np.uint8)


def draw(screen, font, state: dict, grid, scalars, zoom: float, hud: list[str], follow: int = 0) -> None:
    """Draw the world centred on snake `follow`'s head, plus (if `grid` is given) the obs panel."""
    import pygame

    from .env import SCALAR_NAMES

    cx, cy = WORLD_W / 2, H / 2
    hx, hy = state["snakes"][follow]["points"][0].tolist()

    def to_screen(x, y):
        return (float(cx + (x - hx) * zoom), float(cy - (y - hy) * zoom))

    screen.fill((18, 18, 28))
    ax, ay = to_screen(0.0, 0.0)
    pygame.draw.circle(screen, (90, 40, 40), (ax, ay), float(state["arena_radius"]) * zoom, max(2, int(4 * zoom)))
    for x, y, v in state["food"].tolist():
        sx, sy = to_screen(x, y)
        if 0 <= sx < WORLD_W and 0 <= sy < H:
            pygame.draw.circle(screen, (255, 200, 40), (sx, sy), max(1.5, (1.5 + v) * zoom * 1.5))
    for i, s in enumerate(state["snakes"]):
        if not s["alive"]:
            continue
        col = (60, 220, 90) if s["is_agent"] else bot_color(i)
        if s["boosting"]:
            col = tuple(min(255, c + 60) for c in col)
        r = max(1.0, s["radius"] * zoom)
        pts = s["points"].tolist()
        for x, y in pts[::-1]:
            pygame.draw.circle(screen, col, to_screen(x, y), r)
        pygame.draw.circle(screen, (255, 255, 255), to_screen(*pts[0]), r, max(1, int(r / 4)))

    for k, line in enumerate(hud):
        screen.blit(font.render(line, True, (220, 220, 220)), (10, 10 + 18 * k))

    pygame.draw.rect(screen, (30, 30, 40), (WORLD_W, 0, PANEL_W, H))
    if grid is not None:
        img = obs_image(grid)
        surf = pygame.surfarray.make_surface(img.transpose(1, 0, 2))
        size = PANEL_W - 20
        screen.blit(pygame.transform.scale(surf, (size, size)), (WORLD_W + 10, 10))
        screen.blit(font.render("observation (forward = up)", True, (200, 200, 200)), (WORLD_W + 10, size + 15))
        for k, (name, val) in enumerate(zip(SCALAR_NAMES, scalars)):
            screen.blit(font.render(f"{name:>15} {val:+.2f}", True, (200, 200, 200)), (WORLD_W + 10, size + 40 + 18 * k))


def main() -> None:
    import pygame

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--human", action="store_true", help="control agent 0 with the mouse")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bots", type=int, default=None, help="override num_bots")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--zoom", type=float, default=0.6, help="pixels per world unit")
    p.add_argument("--save", metavar="PNG", help="run --frames frames headless-capable, save a screenshot, exit")
    p.add_argument("--frames", type=int, default=300)
    args = p.parse_args()

    config = {} if args.bots is None else {"num_bots": args.bots}
    env = SlitherVecEnv(1, seed=args.seed, **config)
    grid, scalars = env.reset()
    rng = np.random.default_rng(args.seed)

    pygame.init()
    screen = pygame.display.set_mode((WORLD_W + PANEL_W, H))
    pygame.display.set_caption("slither_env debug viewer")
    font = pygame.font.SysFont("monospace", 15)
    clock = pygame.time.Clock()
    zoom, show_obs = args.zoom, True
    steer, ep_return, last_ep = 0.0, 0.0, ""

    running, frame = True, 0
    while running:
        boost = False
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif ev.key == pygame.K_r:
                    grid, scalars = env.reset()
                    ep_return = 0.0
                elif ev.key == pygame.K_o:
                    show_obs = not show_obs
                elif ev.key in (pygame.K_PLUS, pygame.K_EQUALS):
                    zoom *= 1.25
                elif ev.key == pygame.K_MINUS:
                    zoom /= 1.25

        state = env.render_state(0)
        me = state["snakes"][0]
        cx, cy = WORLD_W / 2, H / 2
        if args.human:
            mx, my = pygame.mouse.get_pos()
            target = math.atan2(-(my - cy), mx - cx)
            diff = (target - me["angle"] + math.pi) % (2 * math.pi) - math.pi
            steer = diff / math.pi
            boost = pygame.mouse.get_pressed()[0] or pygame.key.get_pressed()[pygame.K_SPACE]
        else:
            steer = float(np.clip(steer + rng.normal(0, 0.08), -0.4, 0.4))

        grid, scalars, rew, term, trunc = env.step(np.array([[steer, float(boost)]], dtype=np.float32))
        ep_return += float(rew[0])
        if term[0] or trunc[0]:
            last_ep = f"last episode: return {ep_return:.1f} ({'died' if term[0] else 'truncated'})"
            ep_return = 0.0

        state = env.render_state(0)
        hud = [
            f"mass {state['snakes'][0]['mass']:.1f}  return {ep_return:.1f}",
            f"tick {state['tick']}  fps {clock.get_fps():.0f}  zoom {zoom:.2f}",
            last_ep,
        ]
        draw(screen, font, state, grid[0] if show_obs else None, scalars[0], zoom, hud)

        pygame.display.flip()
        frame += 1
        if args.save and frame >= args.frames:
            pygame.image.save(screen, args.save)
            running = False
        elif not args.save:
            clock.tick(args.fps)

    pygame.quit()


if __name__ == "__main__":
    main()
