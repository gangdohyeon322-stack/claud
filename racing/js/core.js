/* TURBO HORIZON — core helpers (DOM-free). See CONTRACT.md */
(function (RG) {
  'use strict';
  RG.VERSION = '1.0.0';
  RG.KMH = 0.36;
  RG.clamp = function (v, a, b) { return v < a ? a : v > b ? b : v; };
  RG.lerp = function (a, b, t) { return a + (b - a) * t; };
  RG.smoothstep = function (a, b, x) { var t = RG.clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
  RG.wrapAngle = function (a) { a = (a + Math.PI) % (Math.PI * 2); if (a < 0) a += Math.PI * 2; return a - Math.PI; };
  RG.angleDiff = function (a, b) { return RG.wrapAngle(b - a); };
  RG.dist2 = function (ax, ay, bx, by) { var dx = bx - ax, dy = by - ay; return dx * dx + dy * dy; };
  RG.dist = function (ax, ay, bx, by) { return Math.sqrt(RG.dist2(ax, ay, bx, by)); };
  var _seed = 1234567;
  RG.seed = function (n) { _seed = (n >>> 0) || 1; };
  /* mulberry32 seeded PRNG in [0,1) */
  RG.rand = function () {
    _seed = (_seed + 0x6D2B79F5) >>> 0; var t = _seed;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  RG.randRange = function (a, b) { return a + (b - a) * RG.rand(); };
  RG.formatTime = function (sec) {
    if (sec == null || !isFinite(sec)) return '--:--.---';
    var neg = sec < 0; sec = Math.abs(sec);
    var m = Math.floor(sec / 60), s = sec - m * 60;
    var str = m + ':' + (s < 10 ? '0' : '') + s.toFixed(3);
    return (neg ? '-' : '') + str;
  };
  RG.ordinal = function (n) { var s = ['th', 'st', 'nd', 'rd'], v = n % 100; return n + (s[(v - 20) % 10] || s[v] || s[0]); };
  RG.CONST = {
    DT: 1 / 120,
    CAR_LENGTH: 46, CAR_WIDTH: 24, CAR_RADIUS: 15,
    PAD_TIME: 1.1, PAD_FORCE: 1.0,
    NITRO_DRAIN: 0.32, NITRO_FORCE: 0.85, NITRO_TOPSPEED: 1.18,
    MINITURBO_1: 0.5, MINITURBO_2: 1.0,
    DRAFT_RANGE: 260, DRAFT_CONE: 0.35,
    GRAVITY_Z: 900,
    POINTS: [10, 8, 6, 5, 4, 3, 2, 1],
    MAX_CARS: 8
  };
})(globalThis.RG = globalThis.RG || {});
