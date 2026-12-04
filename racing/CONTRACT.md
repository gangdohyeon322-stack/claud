# TURBO HORIZON — Module Contract

Dependency-free browser racing game. Top-down 2D canvas with a rotating chase camera.
Must run by double-clicking `index.html` (file://), so **no ES modules, no fetch, no CDN**.
Every file is a classic script that attaches to the global namespace:

```js
(function (RG) { 'use strict'; /* ... */ })(globalThis.RG = globalThis.RG || {});
```

Script load order (index.html): `core.js, track.js, physics.js, race.js, ai.js, input.js, audio.js, render.js, ui.js, main.js`.

**DOM-free modules**: `core.js, track.js, physics.js, race.js, ai.js` must not touch `window`,
`document`, `localStorage` or `performance` at load time or in their logic, so they can be
loaded in Node with `vm` for headless simulation tests (`racing/tests/`).

## Units & conventions
- World units ≈ 1 px at zoom 1. Car is 46 long × 24 wide. Track width default 220.
- Coordinates: x right, y down. Angles in radians, `0` = +x, increasing clockwise on screen (because y is down). Heading vector = `(cos a, sin a)`.
- Speeds in units/s. Display km/h = `speed * RG.KMH` (`RG.KMH = 0.36`). Top speeds ≈ 600–760 units/s (≈215–275 km/h).
- `dt` is seconds, main loop uses fixed step `1/120` s for physics.
- "Left normal" of tangent `(tx,ty)` is `(ty, -tx)`; `lateral` > 0 means left of the centerline in the direction of travel.

## core.js (already written — read it)
`RG.clamp, RG.lerp, RG.wrapAngle, RG.angleDiff, RG.dist, RG.dist2, RG.rand (seeded), RG.seed(n), RG.smoothstep, RG.KMH, RG.formatTime(sec) -> "1:23.456"`, `RG.CONST` (physics/global constants).

## track.js — owner: TRACK agent
```
RG.TRACKS : TrackDef[]           // 5 tracks, see below
RG.buildTrack(def) -> Track
```
TrackDef:
```
{ id, name, subtitle, laps (default lap count, 3), weather: 'clear'|'dusk'|'night'|'rain',
  width, runoff ('grass'|'sand'|'gravel'), runoffWidth,
  theme: { bg, grass, runoff, asphalt, asphaltLine, kerbA, kerbB, wall, wallTop, decor },
  points: [[x,y], ...]   // closed loop of control points, clockwise or not, NO self-intersection
                          // (and the track ribbon incl. runoff must not overlap itself)
  features: [ { type, at (0..1 fraction of lap), offset (lateral, units), length, width, ... } ],
  decor: [ { type:'tree'|'building'|'rock'|'cactus'|'light'|'grandstand'|'cone', x, y, r } ] // optional, may be generated
}
```
Track (built, Catmull-Rom smoothed centerline sampled every ~8 units):
```
{ def, id, name, laps, weather, width, halfWidth, kerbWidth (14), runoffWidth, wallDist (= halfWidth+kerbWidth+runoffWidth),
  samples: [{ x, y, tx, ty, nx, ny, s, curvature }],   // n=(ty,-tx) left normal; curvature signed (1/radius)
  length, bounds: {minX,minY,maxX,maxY},
  gridSlots: [{x,y,angle}] × 12,   // staggered 2-wide grid behind the start line (s=0), slot 0 = pole
  checkpoints: [s values]          // ≥ 8 evenly spaced, checkpoints[0] = 0 is the finish line
  features: [Feature],             // resolved: { type, s, offset, length, width, x, y, angle, active:true, cooldown:0, id }
  pit: { sStart, sEnd, side: 1|-1, offset } | null   // pit box zone on runoff side of a straight
  decor: [ ... ]
  project(x, y, hintIndex?) -> { index, s, lateral, x, y, tx, ty }   // closest centerline point; use hint for O(window) search, full search if hint missing / far
  pointAt(s) -> { x, y, tx, ty, nx, ny, curvature }                  // s wraps modulo length
  surfaceAt(x, y, hintIndex?) -> { type: 'asphalt'|'kerb'|'grass'|'sand'|'gravel'|'wall', grip, drag, index, s, lateral, feature: Feature|null }
  featuresNear(s, range) -> Feature[]
  update(dt)   // ticks feature cooldowns (pickups respawn)
}
```
Surface grip/drag (multiply into physics): asphalt 1.0/0, kerb 0.95/0.2, grass 0.6/1.6, sand 0.5/2.6, gravel 0.55/2.2. `wall` = beyond wallDist.

Feature types (`feature.type`):
- `boost` — boost pad (chevrons). Car on it → `car.padBoost = RG.CONST.PAD_TIME`, event `pad`.
- `nitro` — nitro canister pickup (circle r≈18). Collect → `car.nitro += 0.35`, set `active=false, cooldown=8`, event `pickup`.
- `oil` — oil slick (ellipse). Car on it → `car.spinTimer = 0.9` (if not already), event `oil`.
- `ramp` — jump ramp across the road. Car on it at speed > 200 → `car.air = clamp(speed/700,0.35,0.8)` seconds airborne, event `jump`.
- `puddle` — water: grip ×0.55 while on it, spray particles.
- `pit` — pit box (also exposed as `track.pit`). Car inside with speed < 80 → repair damage & tires over ~2.5s, event `pit` when done.
A feature contains a point if its local coordinates (along tangent / normal from feature center) are within `length/2` and `width/2` (circle radius for `nitro`).

Track list (all distinct, laps take ~35–60 s at race pace):
1. `sunset` "Sunset Coast GP" — dusk, sand runoff, sweeping bends, boost pads, nitro pickups, pit.
2. `neon` "Neon City Night" — night, tight 90° city corners, gravel runoff (narrow), oil slicks, one ramp, boost pads.
3. `alpine` "Alpine Rain Ring" — rain, grass, elevation-ish hairpins, puddles, nitro, pit.
4. `canyon` "Desert Canyon Rally" — clear, sand, wide, two big ramps, oil, boost.
5. `forest` "Forest Speedway" — clear, fast flowing oval-ish with chicane, slipstream heavy, boost pads, pit.

## physics.js — owner: PHYSICS agent
```
RG.CAR_MODELS : [{ id, name, desc, color, accent, stats: { topSpeed, accel, grip, handling, weight, nitro } }]  // 5 models, stats also given 1..10 for UI bars as statBars:{speed,accel,handling,grip,weight}
RG.createCar({ id, name, model (CAR_MODELS entry), color, isPlayer }) -> Car
RG.Physics.step(car, controls, track, dt, world)   // integrates one car, handles surface, features, walls
RG.Physics.collideCars(cars, dt)                    // car-car circle/OBB-ish collision, pushes 'collide' events
RG.Physics.resetToTrack(car, track)                 // respawn on centerline at car.trackIndex facing forward, speed 0
RG.Physics.slipstream(cars, dt)                     // sets car.draft 0..1 for cars behind others
```
Controls: `{ throttle 0..1, brake 0..1, steer -1..1 (positive = turn right/clockwise), nitro bool, handbrake bool }`.

Car:
```
{ id, name, color, accent, model, isPlayer,
  x, y, angle, vx, vy, angVel, speed (signed forward speed), z (height, jumps), air (s remaining airborne),
  steer (smoothed), throttle, braking (bool, for brake lights), reversing,
  nitro (0..1 tank), nitroActive (bool), padBoost (s remaining),
  drifting (bool), driftTime, driftCharge (0..1 mini-turbo charge; level 1 ≥0.4 blue, level 2 ≥0.85 orange),
  miniTurbo (s remaining), slip (rad, slip angle), draft (0..1 slipstream),
  damage (0..1), tires (0..1 wear, 0 = fresh), spinTimer,
  surface (type string), onFeature (type|null), trackIndex, s, lateral,
  // race fields (set by race.js)
  lap, nextCheckpoint, progress, lapStart, lastLap, bestLap, lapTimes:[], finished, finishTime, position, wrongWay, lastProgressTime,
  events: []  // per-frame: { type, x, y, intensity }  types: collide, wall, pad, pickup, oil, jump, land, nitro, miniturbo, drift, skid, pit, lap, bestlap, finallap, finish
}
```
Physics model requirements (be a *real* racing feel, not a toy): bicycle-ish model with separate front/rear lateral grip, weight transfer approximation, understeer at high speed, power-oversteer, handbrake drift with countersteer, slip-angle-based skid events, aerodynamic drag ∝ v², rolling resistance, engine force curve with gears (`car.gear`, `car.rpm` 0..1 for audio/HUD, 6 gears, auto shift), braking, reverse, surface grip/drag, rain grip `world.gripMul`, tire wear lowering grip, damage lowering top speed, nitro (+force, +top speed, drains tank), pad boost, mini-turbo on drift release, slipstream drag reduction + nitro refill, wall collision (push back inside wallDist, reflect & lose speed, damage, `wall` event with intensity), airborne (no grip/steer, keep velocity, z arc, `land` event), oil spin.

## race.js — owner: TRACK agent
```
RG.Race.create({ track, cars, laps, mode: 'race'|'timetrial'|'gp' }) -> race
race: { track, cars, laps, mode, state: 'countdown'|'racing'|'finished', countdownTime (starts 3.5),
        time (race clock, 0 at GO), finishOrder: [car],
        update(dt),          // countdown, checkpoints (in order, must pass all for a lap), lap timing, events lap/bestlap/finallap/finish, positions, wrongWay detection (heading vs tangent for >1s), progress = lap*length + s
        standings() -> cars sorted by position,
        results() -> [{ car, position, time, bestLap, finished, gap }],
        isOver() -> true when player finished (and give AI 0..N seconds then estimate remaining positions by progress) }
RG.Ghost  { record(car, t), finish() -> data, sample(data, t) -> {x,y,angle}|null }  // record every 0.05s; serialization-friendly arrays
```
Cars cannot move before GO (`race.state === 'countdown'` → main passes zero controls except throttle for revving; holding throttle at GO with good timing gives a launch boost: if throttle pressed in last 0.3s before GO → `padBoost=0.6`, too early (> 1s, held) → small stall).

## ai.js — owner: AI agent
```
RG.AI.create(car, track, { difficulty: 'easy'|'normal'|'hard', skill 0..1, aggression 0..1, name }) -> driver
driver.update(dt, world) -> controls     // world = { cars, race, track, player }
RG.AI.racingLine(track) -> Float32Array lateral offset per sample (cached on track._racingLine)
```
AI must: follow an optimized racing line (late apex, use full width), brake for corners using curvature lookahead and speed targets based on grip, avoid & overtake other cars (pick side), use nitro on straights, drift on hairpins sometimes, avoid oil, aim for boost pads / nitro pickups when near line, recover when off track / stuck / wrong way (reverse + turn), mild rubber-banding by difficulty, personality variation so they don't drive in a train, never get permanently stuck.

## input.js — owner: AUDIO+INPUT agent
```
RG.Input.init(rootEl)
RG.Input.getControls() -> controls   // merged keyboard + gamepad + touch
RG.Input.pressed(action) -> bool      // edge-triggered since last RG.Input.endFrame(); actions: up, down, left, right, confirm, back, pause, camera, reset, mute
RG.Input.endFrame()
RG.Input.isTouch -> bool; RG.Input.showTouch(bool)
```
Keys: Arrows/WASD drive, Space = handbrake/drift, Shift or N = nitro, Esc/P = pause, C = camera, R = reset car, M = mute, Enter = confirm, Backspace = back. Gamepad standard mapping (RT throttle, LT brake, stick steer, A handbrake, B/X nitro, Start pause). Touch: on-screen pedals, steer buttons, nitro & drift buttons.

## audio.js — owner: AUDIO+INPUT agent
```
RG.Audio.init()                    // lazily create AudioContext on first user gesture; safe if called repeatedly
RG.Audio.update(player, cars, dt)  // engine synth pitch from player.rpm/gear/throttle, turbo whistle during nitro, tire screech by slip/drift, wind by speed, opponent engines faint by distance
RG.Audio.play(name, opts)          // countdown, go, pad, pickup, nitro, miniturbo, collide, wall, jump, land, oil, lap, bestlap, finallap, finish, menuMove, menuSelect, pause
RG.Audio.handleEvents(cars, player) // map car.events -> sounds (player full volume, others by distance)
RG.Audio.setVolume(v 0..1), RG.Audio.setMuted(bool), RG.Audio.muted
RG.Audio.music(on)                 // simple procedural synthwave loop, optional
RG.Audio.stopAll()                 // silence engine loops (menus/pause)
```
All synthesized with WebAudio (no files). Must never throw if AudioContext unavailable.

## render.js — owner: RENDER agent
```
RG.Renderer.create(canvas) -> renderer
renderer.resize()
renderer.setTrack(track)                       // pre-render static layers (ground, runoff, kerbs, asphalt, lines, decor) to offscreen tiles/canvases
renderer.render(scene, dt)                      // scene: { track, cars, player, race, ghost:{x,y,angle}|null, camera:'chase'|'top'|'far', time, weather }
renderer.drawPreview(ctx2d, track, w, h)        // small track outline for menus (also used by minimap)
renderer.shake(amount)
```
Draw: ground, track with kerbs (red/white stripes), start/finish checker line, grid boxes, racing line hints none, pit box, features (animated chevron boost pads, glowing nitro canisters (hide when inactive), oil slicks, ramps, puddles), skid marks (persistent, capped buffer), cars (shadow, body, windows, spoiler, livery accent, brake lights, headlights cones at night, nitro flame, mini-turbo spark color, z scale for jumps), particles (tire smoke when drifting, dust/sand off-track, sparks on collide/wall, boost flames, water spray), ghost car translucent, decor (trees/buildings with fake height parallax via offset), weather (rain streaks + darker tint, night = darkness overlay with light cut-outs, dusk = warm gradient tint), speed lines at high speed, camera: smooth follow + look-ahead + speed-based zoom-out, rotation in chase mode, screen shake. Name tags above opponents (small). Wrong-way none (UI does it). Must keep 60fps with 8 cars: viewport culling.

## ui.js + css/style.css — owner: UI agent
DOM overlay inside `#ui-root` (built dynamically). Fancy, polished, responsive, keyboard/gamepad navigable (uses `RG.Input.pressed`) and mouse/touch clickable.
```
RG.UI.init(handlers)   // handlers: { onStart(config), onPause(), onResume(), onRestart(), onQuit(), onSettings(settings), onNextRace() }
RG.UI.show(screen, data)  // 'title' | 'mode' | 'track' | 'car' | 'settings' | 'controls' | 'pause' | 'results' | 'standings' | 'loading' | 'none'
RG.UI.update(dt)          // menu input navigation each frame when a menu is open
RG.UI.hud(state)          // state: { player, standings, race, track, ghostDelta, camera, fps }
RG.UI.showHUD(bool)
RG.UI.notify(text, kind)  // kind: 'info'|'good'|'warn'|'big'
RG.UI.settings            // { difficulty, laps, opponents (0..7), volume, music, camera, showFps, units 'kmh'|'mph', touch:'auto'|'on'|'off' }, persisted in localStorage 'th_settings'
RG.UI.records             // { [trackId]: { bestLap, bestRace, ghost } } persisted in 'th_records' (ghost may be large; wrap in try/catch)
RG.UI.saveRecords()
```
config passed to onStart: `{ mode: 'race'|'timetrial'|'gp', trackId, carModelId, color, difficulty, laps, opponents }`.
HUD: position (big "2nd /8"), lap x/y, race time, current lap, last & best lap, delta vs best (green/red), speedometer (canvas arc gauge with needle, km/h, gear, rpm redline), nitro tank bar (glow when active), mini-turbo charge indicator, damage & tire wear bars, minimap (canvas, track outline + car dots + player arrow, uses `RG.Renderer` preview helper or own drawing), live leaderboard (top 8 with gaps), countdown (3-2-1-GO! large animated), notifications (FINAL LAP, BEST LAP, WRONG WAY!, NITRO +, PIT: repaired, slipstream "DRAFT" indicator), finish banner. Screens: title (animated logo "TURBO HORIZON"), mode select (Quick Race / Grand Prix (all 5 tracks, points 10-8-6-5-4-3-2-1) / Time Trial with ghost), track select (preview, name, weather icon, length, record), car select (stat bars, color swatches), settings, controls help, pause menu (resume/restart/settings/quit), results table (pos, name, time/gap, best lap, points), GP standings.

## main.js — owner: INTEGRATOR
Boot, fixed-step loop (`requestAnimationFrame`, accumulate, 1/120 physics), state machine (menu → loading → race → results), creating cars (player + AI from settings, random distinct models/colors), grid placement (player starts mid-pack in race, pole in timetrial), world assembly, clear `car.events` at start of frame, call order per step: `track.update → controls (input/AI) → Physics.step each → Physics.slipstream → Physics.collideCars → race.update`; per frame: `Audio.handleEvents/update → renderer.render → UI.hud → Input.endFrame`. Pause, restart, camera toggle, reset car, GP flow & points, records/ghost saving, notifications from events, debug hook `window.__TH` exposing `{ state, race, world, startRace(config) }` for automated tests.

## MOBILE CONTROLS & HANDLING ASSISTS (applies to input.js, physics.js, ui.js, main.js)
Reference design: a proven mobile kart racer. Goal: playable one-handed-ish on a phone in landscape, never frustrating.
- Mobile detection: `RG.MOBILE = matchMedia('(pointer: coarse)').matches || /Android|iPhone|iPad/.test(navigator.userAgent)` (set in input.js at load, guarded for Node), add class `mobile` to `<html>`. Touch controls shown whenever RG.MOBILE or a touch event happens.
- Settings (owned by UI, persisted, read by input/main): `controlScheme: 'buttons'|'tilt'|'swipe'` (default buttons), `autoAccel: true` on mobile (default false on desktop), `steerAssist: 'off'|'low'|'high'` (default 'low' mobile, 'off' desktop), `touchSize: 0.8..1.3` (default 1), `haptics: true`.
- Touch layout (input.js builds `#touch-controls`, all sizes use `env(safe-area-inset-*)`):
  - Bottom-left: two big round steer buttons ◀ ▶ (≈84px, gap 14px). **Slide between them without lifting** (release pointer capture on pointerdown, set on pointerenter while `e.buttons`), release on pointerup/cancel/leave.
  - Bottom-right: BIG `DRIFT` button (≈100px, gold), `NITRO` (≈80px, cyan, shows tank fill as a ring via CSS conic-gradient `--fill`, set from main/UI each frame via `RG.Input.setNitroFill(v)`), small `BRAKE` (≈66px). With autoAccel, throttle = 1 unless BRAKE held (brake held at low speed = reverse).
  - Top tools row (44px square): pause Ⅱ, reset ↺, mute ♪ (+ camera ◎).
  - `tilt` scheme: steer from DeviceOrientation (gamma/beta depending on landscape orientation), calibrate on race start (store neutral), ±25° = full lock, deadzone 2°, smoothing; iOS `DeviceOrientationEvent.requestPermission()` requested from a user tap (the settings toggle / start button). Steer buttons hidden in tilt mode.
  - `swipe` scheme: drag anywhere in left 45% of screen = analog steering slider (horizontal offset from touch-down point, ±70px full lock), shows a faint knob where the thumb is.
  - Analog steer values from tilt/swipe/gamepad are passed as-is; buttons give -1/0/1.
  - `contextmenu` prevented, `touch-action:none`, no text selection/callout, `blur`/`visibilitychange` release all inputs (main auto-pauses on hidden).
  - `navigator.vibrate` (if haptics): wall hit 30ms, collide 20ms, mini-turbo 15ms, lap 40ms — exposed as `RG.Input.haptic(ms)`.
- Portrait on mobile → full-screen "가로로 돌려 주세요 / Rotate your phone" overlay (tap to dismiss). START button on mobile requests fullscreen + `screen.orientation.lock('landscape')` (catch errors).
- Mobile HUD (ui.js, `.mobile` rules): compact — position top-right, lap/time top-center small, minimap smaller (~110px) under position, speed shown as compact digital number (no big gauge), leaderboard hidden (or top 3), nitro/drift indicators near the right thumb buttons, nothing under the thumb zones (bottom-left 220×140, bottom-right 300×160). Menus: big tap targets (≥44px), fit 844×390 without scrolling.
- Handling assists (physics.js, applied when `car.assist` is set by main from settings; AI never uses them):
  - Steering input smoothing: `steerIn = lerp(steerIn, input, 1-exp(-rate*dt))` with rate ≈ 13 (digital) and speed-sensitive max steer.
  - Forgiving drift (also default for keyboard): drift starts when handbrake + |steer|>0.35 + speed>200; the drift **direction locks** to the initial steer sign; while drifting, steer only tightens/widens the arc (rate = dir*(base + k*steer*dir)), never flips the car; releasing the button exits the drift smoothly and fires mini-turbo by charge level. Drift cancels on wall hit / big slowdown.
  - `steerAssist` low/high: blend a small (low 15%, high 35%) steer correction toward the AI racing line target (RG.AI.racingLine) and reduce counter-slip (auto countersteer); 'high' also auto-brakes (eases throttle) when entering a corner far too fast. Never fully takes control.
  - Wall-scrape assist: on glancing wall hits (< 25°) align the car with the wall instead of bouncing it back into the track.
