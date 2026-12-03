"""
Birthday AI backend - webcam "blow out the candles" gesture detector.

Gesture = pursed / rounded "blowing" lips (open mouth "oooo"), held briefly.
(Set REQUIRE_FINGER = True below to also demand an index finger at the lips.)

Flow per browser connection:
  1. CALIBRATING : learns the person's neutral mouth width (needs a relaxed face,
                   frontal, finger away from the mouth).
  2. WATCHING    : every frame, checks finger-near-mouth AND lips-pursed.
                   A time-based "hold" meter fills while both are true and
                   drains (faster) when they are not.
  3. TRIGGERED   : emits "candle_blown" exactly once, then ignores further frames.

CAKE CUTTING (separate mode, connect with ?mode=cut):
  Gesture = ONE quick downward move of the index finger / hand (like pressing down a knife).
  Only the hand model runs in this mode. Emits "cake_cut" once.

Socket.IO events
  browser -> server : "video_frame"  {image: "data:image/jpeg;base64,..."}
                      (the server ACKs every frame with a small status dict, so
                       the browser can send the next frame only when ready)
  server -> browser : "candle_blown"   (blow mode)
                      "cake_cut"       (cut mode)
"""

import base64
import logging
import os
import threading
import time
from collections import deque

import cv2
import numpy as np
from flask import Flask, jsonify, request
from flask_socketio import SocketIO

# --------------------------------------------------------------------------
# Configuration (environment variables override defaults - handy for hosting)
# --------------------------------------------------------------------------
PORT = int(os.environ.get("PORT", 5000))
# Comma separated list, e.g. "https://my-site.netlify.app". "*" allows anything.
ALLOWED_ORIGINS = os.environ.get("ALLOWED_ORIGINS", "*")
if ALLOWED_ORIGINS != "*":
    ALLOWED_ORIGINS = [o.strip() for o in ALLOWED_ORIGINS.split(",") if o.strip()]

# ---- Gesture tuning (all ratios are relative to face width, so they are
# ---- independent of how far the person is from the camera) -----------------
CALIB_SAMPLES = 12            # good neutral frames needed (about 1.5 s)
CALIB_MAX_OPEN = 0.10         # neutral mouth must not be wide open (relaxed/slightly open is fine)
CALIB_MAX_WIDTH_CV = 0.08     # neutral width must be stable (std / median)
CALIB_FRONTAL = (0.38, 0.62)  # nose position between cheeks while calibrating
CALIB_FINGER_FREE = 0.70      # finger must be farther than this from mouth

WIDTH_PLAUSIBLE = (0.20, 0.65)  # sanity range for mouth_width / face_width

FRONTAL_WATCH = (0.22, 0.78)  # ignore frames where the head is turned away
REQUIRE_FINGER = False        # False = just blow (mouth shape only). True = also need index finger at lips
FINGER_NEAR = 0.45            # index tip to mouth centre, in face widths
PUCKER_WIDTH_DROP = 0.07      # mouth must be >= 7 % narrower than neutral (rounded 'oooo' lips)
PUCKER_MAX_OPEN_INCREASE = 0.12  # ...and not hugely open (a wide smile/yawn is NOT a blow)

HOLD_SECONDS = 0.5            # gesture must be held about this long
DRAIN_FACTOR = 2.0            # hold meter drains 2x faster than it fills (filters out talking)

# ---- Cake cutting: finger / hand moving DOWN --------------------------------
CUT_WINDOW_SECONDS = 1.0      # the downward move must happen within this time
CUT_DOWN_FRACTION = 0.30      # finger must go DOWN by >= 30 % of the hand size
CUT_VERTICAL_DOMINANCE = 1.2  # downward travel must beat sideways travel by this factor
CUT_MIN_HAND_PX = 20          # ignore a hand that is tiny / far away
CUT_GAP_RESET = 0.6           # hand missing this long -> forget the motion so far

STATUS_LOG_EVERY = 5          # log a measurement line every N processed frames
HEARTBEAT_SECONDS = 5         # frames-per-second summary interval

# MediaPipe FaceMesh landmark indices
LM_CHEEK_L, LM_CHEEK_R = 234, 454
LM_MOUTH_L, LM_MOUTH_R = 61, 291
LM_LIP_UP, LM_LIP_LOW = 13, 14       # inner lips
LM_NOSE = 1
HAND_INDEX_TIP = 8
HAND_WRIST, HAND_MIDDLE_MCP = 0, 9

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("birthday-ai")


def dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


# ==========================================================================
# Pure gesture logic (no MediaPipe / Socket.IO) - unit-testable
# ==========================================================================
class GestureEvaluator:
    """Takes per-frame measurements, returns a status dict."""

    def __init__(self, name="client"):
        self.name = name
        self.stage = "calibrating"      # calibrating -> watching -> triggered
        self.samples = deque(maxlen=CALIB_SAMPLES)
        self.normal_width = None
        self.normal_open = None
        self.hold = 0.0
        self.last_t = None
        self.triggered = False
        self.frames = 0

    # -- helpers -----------------------------------------------------------
    def _dt(self, now):
        dt = 0.0 if self.last_t is None else min(max(now - self.last_t, 0.0), 0.5)
        self.last_t = now
        return dt

    def _drain(self, dt):
        self.hold = max(0.0, self.hold - dt * DRAIN_FACTOR)

    def _status(self, **kw):
        base = {"stage": self.stage, "hold": round(self.hold, 2)}
        base.update(kw)
        return base

    # -- called when MediaPipe found no face --------------------------------
    def no_face(self, now):
        self._drain(self._dt(now))
        return self._status(reason="no_face")

    # -- called with measurements when a face exists -------------------------
    def update(self, now, width_ratio, open_ratio, yaw, finger_dist):
        """
        width_ratio : mouth corner distance / face width
        open_ratio  : inner-lip distance   / face width
        yaw         : nose x position between the cheeks (0.5 = frontal)
        finger_dist : index-tip to mouth centre / face width, or None if no hand
        """
        self.frames += 1
        dt = self._dt(now)

        if self.triggered:
            return self._status(reason="already_triggered")

        finger_near = finger_dist is not None and finger_dist < FINGER_NEAR

        # ---------------- calibration ----------------
        if self.stage == "calibrating":
            reason = None
            if not (CALIB_FRONTAL[0] <= yaw <= CALIB_FRONTAL[1]):
                reason = "face_not_frontal"
            elif finger_dist is not None and finger_dist < CALIB_FINGER_FREE:
                reason = "finger_near_mouth"
            elif open_ratio > CALIB_MAX_OPEN:
                reason = "mouth_open"
            elif not (WIDTH_PLAUSIBLE[0] <= width_ratio <= WIDTH_PLAUSIBLE[1]):
                reason = "width_implausible"

            if reason:
                # a bad frame breaks the "stable neutral" run
                self.samples.clear()
                return self._status(reason="calib_wait_" + reason, progress=0,
                                    width=round(width_ratio, 3), open=round(open_ratio, 3),
                                    finger_dist=None if finger_dist is None else round(finger_dist, 2))

            self.samples.append((width_ratio, open_ratio))
            progress = len(self.samples)
            if progress < CALIB_SAMPLES:
                return self._status(reason="calibrating", progress=progress)

            widths = np.array([s[0] for s in self.samples])
            median_w = float(np.median(widths))
            cv = float(np.std(widths) / median_w)
            if cv > CALIB_MAX_WIDTH_CV:
                # mouth was moving (talking / smiling) - drop oldest, keep going
                for _ in range(CALIB_SAMPLES // 2):
                    self.samples.popleft()
                return self._status(reason="calib_unstable", cv=round(cv, 3))

            self.normal_width = median_w
            self.normal_open = float(np.median([s[1] for s in self.samples]))
            self.stage = "watching"
            log.info(
                "[%s] CALIBRATION COMPLETE  neutral width=%.3f  opening=%.3f  "
                "(pucker triggers below width %.3f)",
                self.name, self.normal_width, self.normal_open,
                self.normal_width * (1 - PUCKER_WIDTH_DROP),
            )
            log.info("[%s] Now: finger near lips + pursed 'blowing' lips.", self.name)
            return self._status(reason="calibrated")

        # ---------------- watching ----------------
        if not (FRONTAL_WATCH[0] <= yaw <= FRONTAL_WATCH[1]):
            self._drain(dt)
            return self._status(reason="face_turned", yaw=round(yaw, 2))

        width_drop = 1.0 - width_ratio / self.normal_width
        open_increase = open_ratio - self.normal_open
        pursed = (width_drop >= PUCKER_WIDTH_DROP
                  and open_increase <= PUCKER_MAX_OPEN_INCREASE)

        # Slowly follow drift of the neutral mouth, but only when there is no
        # finger at the mouth and the lips are clearly not pursed, so the
        # baseline can never absorb the gesture itself.
        if (finger_dist is None or finger_dist > CALIB_FINGER_FREE) \
                and -0.03 < width_drop < 0.03:
            self.normal_width += 0.02 * (width_ratio - self.normal_width)
            self.normal_open += 0.02 * (open_ratio - self.normal_open)

        if pursed and (finger_near or not REQUIRE_FINGER):
            self.hold += dt
        else:
            self._drain(dt)

        info = dict(
            finger=finger_near,
            finger_dist=None if finger_dist is None else round(finger_dist, 2),
            pursed=pursed,
            width=round(width_ratio, 3),
            normal_width=round(self.normal_width, 3),
            width_drop=round(width_drop, 3),
            open=round(open_ratio, 3),
            open_increase=round(open_increase, 3),
        )

        if self.hold >= HOLD_SECONDS:
            self.triggered = True
            self.stage = "triggered"
            return self._status(reason="TRIGGER", **info)

        return self._status(reason="watching", **info)


class CutEvaluator:
    """Detects ONE downward move of the index fingertip (a 'cut')."""

    def __init__(self, name="client"):
        self.name = name
        self.stage = "watching"
        self.triggered = False
        self.samples = deque()      # (t, x, y, hand_size) in pixels
        self.frames = 0

    def _prune(self, now):
        while self.samples and now - self.samples[0][0] > CUT_WINDOW_SECONDS:
            self.samples.popleft()

    def no_hand(self, now):
        self._prune(now)
        if self.samples and now - self.samples[-1][0] > CUT_GAP_RESET:
            self.samples.clear()
        return {"stage": self.stage, "reason": "no_hand", "down": 0, "need": 0}

    def update(self, now, x, y, hand_size):
        self.frames += 1
        if self.triggered:
            return {"stage": self.stage, "reason": "already_triggered", "down": 0, "need": 0}
        if hand_size < CUT_MIN_HAND_PX:
            return self.no_hand(now)

        if self.samples and now - self.samples[-1][0] > CUT_GAP_RESET:
            self.samples.clear()
        self.samples.append((now, x, y, hand_size))
        self._prune(now)

        pts = list(self.samples)
        need = CUT_DOWN_FRACTION * float(np.median([p[3] for p in pts]))
        if len(pts) < 2:
            return {"stage": self.stage, "reason": "collecting", "down": 0, "need": round(need, 1)}

        # largest downward move (y grows downwards) measured from the highest earlier point
        best_down, best_side = 0.0, 0.0
        top_x, top_y = pts[0][1], pts[0][2]
        for (_, px, py, _) in pts[1:]:
            if py < top_y:
                top_x, top_y = px, py          # new highest point so far
            down = py - top_y
            if down > best_down:
                best_down, best_side = down, abs(px - top_x)

        vertical = best_down >= CUT_VERTICAL_DOMINANCE * best_side
        info = {"stage": self.stage, "down": round(best_down, 1), "need": round(need, 1),
                "side": round(best_side, 1), "vertical": vertical}
        if best_down >= need and vertical:
            self.triggered = True
            self.stage = "triggered"
            info.update(stage=self.stage, reason="TRIGGER")
            return info
        info["reason"] = "watching"
        return info


# ==========================================================================
# MediaPipe wrapper (one pair of models per browser connection)
# ==========================================================================
class ClientSession:
    def __init__(self, sid, mode="blow"):
        try:
            import mediapipe as mp
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("mediapipe is not installed") from e
        if not hasattr(mp, "solutions"):  # pragma: no cover
            raise RuntimeError(
                "This mediapipe version has no 'mp.solutions'. "
                "Install: pip install mediapipe==0.10.21"
            )
        self.sid = sid
        self.mode = mode
        self.lock = threading.Lock()
        self.closed = False
        if mode == "cut":
            self.evaluator = CutEvaluator(name=sid[:6])
            self.face_mesh = None       # cutting only needs the hand
        else:
            self.evaluator = GestureEvaluator(name=sid[:6])
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.received = 0
        self.dropped_busy = 0
        self.bad_frames = 0
        self.hb_time = time.time()
        self.hb_received = 0
        self.frames_logged = 0

    def close(self):
        self.closed = True
        for model in (self.face_mesh, self.hands):
            if model is None:
                continue
            try:
                model.close()
            except Exception:
                pass


def decode_frame(data):
    """Return a BGR image or None."""
    if not isinstance(data, dict):
        return None
    image = data.get("image")
    if not isinstance(image, str) or len(image) < 100:
        return None
    try:
        raw = base64.b64decode(image.split(",", 1)[-1], validate=False)
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None
    if frame is None or frame.ndim != 3 or frame.shape[0] < 64 or frame.shape[1] < 64:
        return None
    return frame


def analyse_cut(session, frame):
    """Cake-cutting mode: track the index fingertip, look for a downward move."""
    now = time.time()
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    res = session.hands.process(rgb)
    if not res.multi_hand_landmarks:
        return session.evaluator.no_hand(now)
    lm = res.multi_hand_landmarks[0].landmark
    tip = (lm[HAND_INDEX_TIP].x * w, lm[HAND_INDEX_TIP].y * h)
    size = dist((lm[HAND_WRIST].x * w, lm[HAND_WRIST].y * h),
                (lm[HAND_MIDDLE_MCP].x * w, lm[HAND_MIDDLE_MCP].y * h))
    return session.evaluator.update(now, tip[0], tip[1], size)


def analyse(session, frame):
    """Run MediaPipe, feed measurements to the evaluator, return status."""
    if session.mode == "cut":
        return analyse_cut(session, frame), False, False

    now = time.time()
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False

    face_res = session.face_mesh.process(rgb)
    hand_res = session.hands.process(rgb)

    if not face_res.multi_face_landmarks:
        return session.evaluator.no_face(now), False, False

    lm = face_res.multi_face_landmarks[0].landmark

    def pt(i):
        return (lm[i].x * w, lm[i].y * h)

    cheek_l, cheek_r = pt(LM_CHEEK_L), pt(LM_CHEEK_R)
    face_w = dist(cheek_l, cheek_r)
    if face_w < 20:  # face is tiny / degenerate
        return session.evaluator.no_face(now), False, False

    m_l, m_r = pt(LM_MOUTH_L), pt(LM_MOUTH_R)
    up, low = pt(LM_LIP_UP), pt(LM_LIP_LOW)
    mouth_center = ((m_l[0] + m_r[0] + up[0] + low[0]) / 4,
                    (m_l[1] + m_r[1] + up[1] + low[1]) / 4)

    width_ratio = dist(m_l, m_r) / face_w
    open_ratio = dist(up, low) / face_w
    span = max(cheek_r[0] - cheek_l[0], 1e-6)
    yaw = (pt(LM_NOSE)[0] - cheek_l[0]) / span

    finger_dist = None
    has_hand = bool(hand_res.multi_hand_landmarks)
    if has_hand:
        tip = hand_res.multi_hand_landmarks[0].landmark[HAND_INDEX_TIP]
        finger_dist = dist((tip.x * w, tip.y * h), mouth_center) / face_w

    status = session.evaluator.update(now, width_ratio, open_ratio, yaw, finger_dist)
    return status, True, has_hand


# ==========================================================================
# Flask + Socket.IO
# ==========================================================================
app = Flask(__name__)

socketio = SocketIO(
    app,
    cors_allowed_origins=ALLOWED_ORIGINS,
    async_mode="threading",
    max_http_buffer_size=2_000_000,
    ping_timeout=30,
    ping_interval=10,
)

sessions = {}


@app.route("/")
def home():
    return jsonify({"status": "Birthday AI backend running"})


@app.route("/health")
def health():
    return jsonify({"ok": True, "clients": len(sessions)})


@socketio.on("connect")
def on_connect():
    sid = request.sid
    mode = request.args.get("mode", "blow")
    if mode not in ("blow", "cut"):
        mode = "blow"
    try:
        sessions[sid] = ClientSession(sid, mode)
    except Exception as e:
        log.error("Could not start MediaPipe for %s: %s", sid[:6], e)
        return False  # refuse the connection; browser sees connect_error
    log.info("Browser connected: %s  mode=%s  (clients: %d)", sid[:6], mode, len(sessions))
    if mode == "cut":
        log.info("[%s] CAKE CUTTING: show your hand, then move your index finger "
                 "DOWN once.", sid[:6])
    else:
        log.info("[%s] Calibrating: face the camera, relaxed neutral face, "
                 "hand down, mouth closed.", sid[:6])


@socketio.on("disconnect")
def on_disconnect():
    session = sessions.pop(request.sid, None)
    if session:
        # wait briefly for any in-flight frame, then free the models
        if session.lock.acquire(timeout=2):
            try:
                session.close()
            finally:
                session.lock.release()
        else:
            session.close()
    log.info("Browser disconnected: %s  (clients: %d)", request.sid[:6], len(sessions))


@socketio.on("video_frame")
def on_video_frame(data):
    sid = request.sid
    session = sessions.get(sid)
    if session is None or session.closed:
        return {"status": "no_session"}

    if session.evaluator.triggered:
        return {"status": "triggered"}

    session.received += 1
    session.hb_received += 1

    # Heartbeat: proves frames are really arriving, even when nothing else logs.
    now = time.time()
    if now - session.hb_time >= HEARTBEAT_SECONDS:
        fps = session.hb_received / (now - session.hb_time)
        log.info("[%s] heartbeat: %.1f frames/s received  (total %d, "
                 "skipped-busy %d, invalid %d)  stage=%s",
                 sid[:6], fps, session.received, session.dropped_busy,
                 session.bad_frames, session.evaluator.stage)
        session.hb_time, session.hb_received = now, 0

    # Never process two frames of one client at once (models are not thread-safe).
    if not session.lock.acquire(blocking=False):
        session.dropped_busy += 1
        return {"status": "busy"}

    try:
        if session.closed:
            return {"status": "no_session"}

        frame = decode_frame(data)
        if frame is None:
            session.bad_frames += 1
            if session.bad_frames <= 3 or session.bad_frames % 50 == 0:
                log.warning("[%s] invalid frame #%d ignored", sid[:6], session.bad_frames)
            return {"status": "invalid_frame"}

        if session.received == 1:
            log.info("[%s] first frame OK: %dx%d", sid[:6], frame.shape[1], frame.shape[0])

        status, face_found, hand_found = analyse(session, frame)
        session.frames_logged += 1
        reason = status.get("reason", "")

        if session.mode == "cut":
            if session.frames_logged % STATUS_LOG_EVERY == 0 or reason == "TRIGGER":
                if reason == "no_hand":
                    log.info("[%s] cut: NO HAND in view", sid[:6])
                else:
                    log.info("[%s] cut: finger moved DOWN %s px (need >= %s px)  "
                             "sideways=%s px  straight-down=%s", sid[:6], status.get("down"),
                             status.get("need"), status.get("side"), status.get("vertical"))
            if reason == "TRIGGER":
                log.info("[%s] CAKE_CUT_EVENT -> emitting cake_cut", sid[:6])
                socketio.emit("cake_cut", {"ok": True}, to=sid)
            return {"status": status["stage"], "reason": reason}

        if status["stage"] == "calibrating":
            if session.frames_logged % STATUS_LOG_EVERY == 0:
                log.info("[%s] calibrating: face=%s hand=%s  %s  progress=%s/%d  "
                         "[width=%s open=%s finger_dist=%s]  (need open<=%.2f, finger_dist>%.2f)",
                         sid[:6], "yes" if face_found else "NO",
                         "yes" if hand_found else "no", reason,
                         status.get("progress", 0), CALIB_SAMPLES,
                         status.get("width"), status.get("open"), status.get("finger_dist"),
                         CALIB_MAX_OPEN, CALIB_FINGER_FREE)
        elif session.frames_logged % STATUS_LOG_EVERY == 0 or reason == "TRIGGER":
            if not face_found:
                log.info("[%s] watching: NO FACE  hold=%.2f", sid[:6], status["hold"])
            elif "width" in status:
                log.info(
                    "[%s] watching: finger=%s(d=%s<%.2f)  pursed=%s"
                    "(width %.3f vs %.3f, drop %+.0f%% need %.0f%%; open+%.3f max %.2f)"
                    "  hold=%.2f/%.1fs",
                    sid[:6], "YES" if status["finger"] else "no",
                    status["finger_dist"], FINGER_NEAR,
                    "YES" if status["pursed"] else "no",
                    status["width"], status["normal_width"],
                    status["width_drop"] * 100, PUCKER_WIDTH_DROP * 100,
                    status["open_increase"], PUCKER_MAX_OPEN_INCREASE,
                    status["hold"], HOLD_SECONDS)
            else:
                log.info("[%s] watching: %s", sid[:6], reason)

        if reason == "TRIGGER":
            log.info("[%s] CANDLE_BLOW_EVENT -> emitting candle_blown", sid[:6])
            socketio.emit("candle_blown", {"ok": True}, to=sid)

        return {"status": status["stage"], "reason": reason}

    except Exception:
        log.exception("[%s] frame processing error", sid[:6])
        return {"status": "error"}
    finally:
        session.lock.release()


if __name__ == "__main__":
    log.info("Starting Birthday AI backend on 0.0.0.0:%d  (CORS origins: %s)",
             PORT, ALLOWED_ORIGINS)
    socketio.run(
        app,
        host="0.0.0.0",
        port=PORT,
        debug=False,
        use_reloader=False,
        allow_unsafe_werkzeug=True,
    )
