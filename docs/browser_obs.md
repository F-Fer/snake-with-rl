# Can the observation be built from the browser client? (item 6)

Checked 2026-12-20 against public bot code that reads the slither.io client's globals:
the [Slither.io-bot game-variable docs](https://slitherio-bot.readthedocs.io/en/latest/game-variables.html)
and that bot's [userscript source](https://github.com/ErmiyaEskandary/Slither.io-bot) (v1.2.9, old;
the live client may have changed). Fields marked *(unverified)* are from memory of the
deobfuscated client and did not appear in those sources. Nothing here involves playing on the live site.

## Client variables used

| variable | meaning | source |
|---|---|---|
| `snake` | own snake object (`xx`, `yy`, `ang` in radians, `sc` scale, `sp` speed, `id`) | docs + bot |
| `snakes[]` | nearby snakes incl. own; may contain null; own one has `id === snake.id`; alive if `alive_amt === 1` | bot |
| `snakes[k].pts[]` | body points with `xx`, `yy`, `dying` flag | bot |
| width | `Math.round(sc * 29)` world units, so radius = `sc * 14.5` | bot (`getSnakeWidth`) |
| `foods[]` | `xx`, `yy`, `sz` (size), `eaten` flag; may contain null | docs + bot |
| `preys[]` | moving food (`xx`, `yy`) | docs |
| `grd` | arena centre is (`grd`, `grd`); the bot treats the wall as radius `0.98 * grd` | bot |
| `gsc` | zoom (default 0.9) | docs + bot |
| `xm`, `ym` | mouse position relative to the screen centre: steering target direction | docs + bot |
| `setAcceleration(0/1)` | boost on/off | bot |
| `sct`, `fam`, `fpsls`, `fmlts` | segment count, fullness, length tables (score = f(sct, fam)) | *(unverified)* |

## Feature by feature

| obs feature | computable? | how / gap |
|---|---|---|
| ch `food` | yes | `foods[i]` position; value from `sz`. **Calibrate** `sz` → mass gain. |
| ch `own_body` | yes | own entry of `snakes[]`, `pts` + radius `sc*14.5` |
| ch `enemy_body` | yes | other `snakes[k].pts`, skipping `dying` points; radius from their `sc` |
| ch `enemy_head` | yes | `snakes[k].xx/yy` |
| ch `enemy_dir_cos/sin` | yes | `snakes[k].ang - snake.ang` (same object type as own snake) |
| ch `outside_arena` | yes | distance of each cell to (`grd`,`grd`) vs wall radius. **Calibrate** the wall radius (bot uses `0.98*grd`). |
| `log_mass` | yes, approx. | score from `sct`/`fam` *(unverified)*; needs a mapping from slither length to sim mass |
| `radius` | yes | `sc * 14.5`, rescaled to sim units |
| `boosting` | yes | own: we set it; others: `sp` above a threshold (the bot uses `sp > 10`) |
| `can_boost` | yes, approx. | length above the game's minimum boost length (**calibrate** the constant) |
| `wall_dist`, `centre_dir_cos/sin` | yes | from `xx`, `yy`, `grd` |
| `turn_rate` | **not exposed** | must come from a fitted formula of `sc`/length (measure heading change per frame offline in recordings) |
| `wall_dist_abs`, `arena_radius` | yes, unit change | real `grd` is about 21600 vs the sim's 3000; the whole sim needs one length scale factor |

Actions: the sim's "target heading = heading + steer·π" maps directly onto the mouse
direction (`xm`, `ym` relative to the screen centre), and boost onto `setAcceleration`. The
turn-fraction action mode needs the same turn-rate formula as the `turn_rate` scalar.

## Conclusion

Every grid channel and every scalar except `turn_rate` can be computed from the client's
state, after converting units. `turn_rate` is a deterministic function of snake size in the
sim, so it can be replaced by a formula fitted to the real game. Open items for phase 3
(calibration):

1. One length scale (sim units ↔ game units) for positions, radii, view size and arena.
2. Food `sz` → mass, slither length → sim mass, minimum boost length.
3. Turn rate and speed vs size, and how client frames map to sim ticks (`frame_skip`).
4. **View extent:** the client only knows snakes and food in the sectors the server sends
   around the player. Check that the sim's view (500 units, up to 1000 with zoom) fits in
   that region after scaling, or the far cells would be empty in the real game.
5. Not modelled in the sim: prey (moving food), `dying` bodies, hundreds of players.
