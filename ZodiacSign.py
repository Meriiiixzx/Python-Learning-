"""
ZodiacSign — Interactive Cosmos

Camera 1 / Python 3.10 / MediaPipe 0.10.21

HAND CONTROLS
    Closed fist      Next zodiac; release before changing again
    Open palm        Show and move the zodiac
    Pinch + move     Grab and drag
    Two hands        Zoom by changing the distance between palms
    Peace sign       Particle explosion
    Index only       Rotate
    Pinky only       Hide

KEYBOARD / MOUSE
    A / D            Previous / next zodiac
    Mouse drag       Move
    Mouse wheel      Zoom
    + / -            Zoom
    Space            Show / hide
    F                Fullscreen / windowed
    M                Minimize
    R                Reset
    C                Camera preview
    H                Help
    Q / Esc          Exit

Gesture shortcuts use landmark rules, not an ASL alphabet classifier.
"""

import ctypes
import math
import os
import time

import cv2
import mediapipe as mp
import numpy as np


# ==================== SETTINGS ====================

CAMERA_INDEX = 1
WIDTH, HEIGHT = 960, 540
PARTICLE_COUNT = 2200
DUST_COUNT = 75
WINDOW = "ZodiacSign - Interactive Cosmos"

NAMES = [
    "ARIES", "TAURUS", "GEMINI", "CANCER",
    "LEO", "VIRGO", "LIBRA", "SCORPIO",
    "SAGITTARIUS", "CAPRICORN", "AQUARIUS", "PISCES",
]

# OpenCV colors use BGR.
COLORS = np.array([
    [65, 115, 255], [130, 235, 100], [255, 170, 220],
    [255, 220, 145], [55, 195, 255], [160, 235, 190],
    [225, 165, 255], [100, 65, 255], [245, 110, 180],
    [190, 200, 235], [255, 205, 65], [235, 135, 240],
], dtype=np.float32)

rng = np.random.default_rng(42)


# ==================== ZODIAC SHAPES ====================

def path(*points):
    return np.array(points, dtype=np.float32)


def arc(cx, cy, rx, ry, start=0, end=360):
    angles = np.linspace(
        math.radians(start), math.radians(end), 110
    )
    return np.column_stack((
        cx + rx * np.cos(angles),
        cy + ry * np.sin(angles),
    ))


def make_paths():
    """Stylized zodiac emblems built from curves."""
    return [
        # Aries
        [
            arc(-.4, -.35, .4, .4, 0, 270),
            arc(.4, -.35, .4, .4, -90, 180),
            path((0, -.35), (0, .85)),
        ],
        # Taurus
        [
            arc(0, .25, .5, .5),
            arc(0, -.8, .7, .6, 0, 180),
        ],
        # Gemini
        [
            path((-.45, -.7), (-.45, .7)),
            path((.45, -.7), (.45, .7)),
            path((-.7, -.7), (.7, -.7)),
            path((-.7, .7), (.7, .7)),
        ],
        # Cancer
        [
            arc(-.35, -.25, .3, .3),
            arc(.35, .25, .3, .3),
            arc(0, -.25, .75, .4, 180, 330),
            arc(0, .25, .75, .4, 0, 150),
        ],
        # Leo
        [
            arc(-.48, .35, .27, .27),
            arc(0, -.25, .43, .5, 140, 420),
            path((.22, .2), (.1, .65), (.45, .85), (.8, .55)),
        ],
        # Virgo
        [
            path(
                (-.85, .65), (-.85, -.6), (-.4, -.15),
                (-.4, .65), (-.4, -.6), (.05, -.15),
                (.05, .65), (.05, -.6), (.5, -.1), (.5, .75),
            ),
            arc(.45, .25, .35, .4, -90, 240),
        ],
        # Libra
        [
            arc(0, -.1, .45, .45, 180, 360),
            path((-.85, -.1), (-.45, -.1)),
            path((.45, -.1), (.85, -.1)),
            path((-.85, .5), (.85, .5)),
        ],
        # Scorpio
        [
            path(
                (-.85, .6), (-.85, -.6), (-.4, -.15),
                (-.4, .6), (-.4, -.6), (.05, -.15),
                (.05, .5), (.4, .65), (.85, .2),
            ),
            path((.5, .2), (.85, .2), (.85, .55)),
        ],
        # Sagittarius
        [
            path((-.7, .7), (.7, -.7)),
            path((.1, -.7), (.7, -.7), (.7, -.1)),
            path((-.55, -.05), (.05, .55)),
        ],
        # Capricorn
        [
            path((-.9, -.55), (-.5, .45), (-.15, -.6), (.25, .5)),
            arc(.45, .25, .4, .4, -140, 220),
        ],
        # Aquarius
        [
            path(
                (-.9, -.15), (-.55, -.5), (-.2, -.15),
                (.15, -.5), (.5, -.15), (.85, -.5),
            ),
            path(
                (-.9, .5), (-.55, .15), (-.2, .5),
                (.15, .15), (.5, .5), (.85, .15),
            ),
        ],
        # Pisces
        [
            arc(-.75, 0, .5, .8, -80, 80),
            arc(.75, 0, .5, .8, 100, 260),
            path((-.8, 0), (.8, 0)),
        ],
    ]


def sample_shape(curves):
    starts = np.concatenate([curve[:-1] for curve in curves])
    ends = np.concatenate([curve[1:] for curve in curves])
    lengths = np.linalg.norm(ends - starts, axis=1)

    chosen = rng.choice(
        len(starts),
        PARTICLE_COUNT,
        p=lengths / lengths.sum(),
    )

    fraction = rng.random((PARTICLE_COUNT, 1))
    xy = starts[chosen] + fraction * (ends[chosen] - starts[chosen])

    # Scatter particles around each curve to form rounded 3D tubes.
    direction = ends[chosen] - starts[chosen]
    direction /= np.maximum(
        np.linalg.norm(direction, axis=1, keepdims=True), 1e-6
    )
    normal = np.column_stack((-direction[:, 1], direction[:, 0]))

    angle = rng.uniform(0, math.tau, PARTICLE_COUNT)
    radius = rng.uniform(.012, .045, PARTICLE_COUNT)
    xy += normal * (np.cos(angle) * radius)[:, None]
    z = np.sin(angle) * radius

    return np.column_stack((xy, z)).astype(np.float32)


# ==================== GESTURES ====================

def describe_hand(landmarks):
    points = np.array(
        [[p.x, p.y, p.z] for p in landmarks],
        dtype=np.float32,
    )
    points[:, 0] *= WIDTH / HEIGHT
    points[:, 2] *= WIDTH / HEIGHT

    def extended(mcp, pip, tip):
        a = points[mcp] - points[pip]
        b = points[tip] - points[pip]

        cosine = np.dot(a, b) / (
            np.linalg.norm(a) * np.linalg.norm(b) + 1e-6
        )

        return (
            cosine < -.65
            and np.linalg.norm(points[tip] - points[0])
            > np.linalg.norm(points[pip] - points[0]) * 1.10
        )

    fingers = tuple(extended(*ids) for ids in [
        (5, 6, 8), (9, 10, 12),
        (13, 14, 16), (17, 18, 20),
    ])

    palm_width = max(
        np.linalg.norm(points[5] - points[17]), .02
    )
    pinch_ratio = (
        np.linalg.norm(points[4] - points[8]) / palm_width
    )

    if not any(fingers):
        pose = "FIST"
    elif pinch_ratio < .34:
        pose = "GRAB"
    elif all(fingers):
        pose = "PALM"
    elif fingers == (True, True, False, False):
        pose = "BURST"
    elif fingers == (True, False, False, False):
        pose = "ROTATE"
    elif fingers == (False, False, False, True):
        pose = "HIDE"
    else:
        pose = "MOVE"

    palm = np.mean(
        [[landmarks[i].x, landmarks[i].y]
         for i in (0, 5, 9, 13, 17)],
        axis=0,
    ) * [WIDTH, HEIGHT]

    pinch_position = np.array([
        (landmarks[4].x + landmarks[8].x) * WIDTH / 2,
        (landmarks[4].y + landmarks[8].y) * HEIGHT / 2,
    ])

    return pose, palm, pinch_position


# ==================== RENDERING ====================

def draw_text(image, words, position, size=.45, color=(205, 215, 230)):
    cv2.putText(
        image, words, position,
        cv2.FONT_HERSHEY_SIMPLEX,
        size, color, 1, cv2.LINE_AA,
    )


def project(points, center, scale, yaw, pitch):
    """Rotate 3D coordinates and apply perspective projection."""
    ca, sa = math.cos(yaw), math.sin(yaw)
    ct, st = math.cos(pitch), math.sin(pitch)

    x = points[:, 0] * ca + points[:, 2] * sa
    z = -points[:, 0] * sa + points[:, 2] * ca
    y = points[:, 1] * ct - z * st
    z = points[:, 1] * st + z * ct

    perspective = 3.6 / np.maximum(3.6 + z, .6)

    px = (center[0] + x * scale * perspective).astype(np.int32)
    py = (center[1] + y * scale * perspective).astype(np.int32)

    return px, py, perspective


def add_particles(layer, x, y, colors):
    valid = (
        (x >= 0) & (x < WIDTH)
        & (y >= 0) & (y < HEIGHT)
    )
    np.add.at(layer, (y[valid], x[valid]), colors[valid])


def bloom_image(image, sigma=2.0):
    small = cv2.resize(image, (WIDTH // 3, HEIGHT // 3))
    small = cv2.GaussianBlur(small, (0, 0), sigma)
    return cv2.resize(small, (WIDTH, HEIGHT))


def minimize_window():
    if os.name != "nt":
        return

    user32 = ctypes.windll.user32
    user32.FindWindowW.restype = ctypes.c_void_p
    user32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]

    handle = user32.FindWindowW(None, WINDOW)
    if handle:
        user32.ShowWindow(handle, 6)


# ==================== APPLICATION ====================

def main():
    cv2.setUseOptimized(True)

    if not hasattr(mp, "solutions"):
        raise SystemExit(
            "Use Python 3.10 with MediaPipe 0.10.21 for this script."
        )

    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        raise SystemExit(
            "Camera 1 unavailable. Reconnect it and close other camera apps."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
    camera.set(cv2.CAP_PROP_FPS, 30)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    shapes = [sample_shape(curves) for curves in make_paths()]
    current_shape = shapes[0].copy()
    phase = rng.uniform(0, math.tau, PARTICLE_COUNT)

    scatter = rng.normal(0, 1, (PARTICLE_COUNT, 3)).astype(np.float32)
    scatter /= np.maximum(
        np.linalg.norm(scatter, axis=1, keepdims=True), .001
    )

    orbit_angles = np.linspace(0, math.tau, 360, endpoint=False)
    orbit_radius = rng.uniform(1.25, 1.48, len(orbit_angles))

    yy, xx = np.mgrid[:HEIGHT, :WIDTH]
    nebula = np.exp(-(
        ((xx - WIDTH * .55) / 410) ** 2
        + ((yy - HEIGHT * .5) / 270) ** 2
    ))

    background = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    for channel, value in enumerate((22, 11, 17)):
        background[:, :, channel] = 2 + nebula * value

    star_x = rng.integers(0, WIDTH, 220)
    star_y = rng.integers(0, HEIGHT, 220)
    background[star_y, star_x] = rng.integers(25, 95, (220, 1))

    light = np.zeros((HEIGHT, WIDTH, 3), np.float32)
    kernel = np.ones((2, 2), np.uint8)

    trail_layer = np.zeros((HEIGHT, WIDTH, 3), np.float32)
    shockwaves = []
    previous_effect_index = 0

    dust_x = rng.uniform(0, WIDTH, DUST_COUNT)
    dust_y = rng.uniform(0, HEIGHT, DUST_COUNT)
    dust_speed = rng.uniform(8, 28, DUST_COUNT)
    dust_phase = rng.uniform(0, math.tau, DUST_COUNT)

    state = {
        "zoom": 1.0,
        "mouse_down": False,
        "mouse": np.array([WIDTH / 2, HEIGHT / 2]),
        "drag_offset": None,
        "center": np.array([WIDTH * .56, HEIGHT * .52]),
    }

    def mouse_event(event, x, y, flags, parameter):
        position = np.array([x, y], dtype=np.float32)
        state["mouse"] = position

        if event == cv2.EVENT_LBUTTONDOWN:
            state["mouse_down"] = True
            state["drag_offset"] = state["center"] - position
        elif event == cv2.EVENT_LBUTTONUP:
            state["mouse_down"] = False
            state["drag_offset"] = None
        elif event == cv2.EVENT_MOUSEWHEEL:
            delta = (flags >> 16) & 0xFFFF
            if delta >= 32768:
                delta -= 65536
            if delta:
                factor = 1.12 if delta > 0 else 1 / 1.12
                state["zoom"] = float(np.clip(
                    state["zoom"] * factor, .45, 2.4
                ))

    index = 0
    color = COLORS[0].copy()
    center = np.array([WIDTH * .56, HEIGHT * .52], np.float32)
    target_center = center.copy()

    zoom = 1.0
    visibility = 1.0
    visible = True
    burst = 0.0
    yaw = 0.0
    pitch = .12

    candidate = stable_pose = "NO HAND"
    candidate_since = time.perf_counter()
    fist_latched = False
    grab_offset = None
    two_hand_base = None
    previous_palm = None

    fullscreen = True
    preview_enabled = True
    help_enabled = True
    fps = 30.0

    started = previous = time.perf_counter()

    try:
        cv2.namedWindow(
            WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO
        )
        cv2.resizeWindow(WINDOW, WIDTH, HEIGHT)
        cv2.setMouseCallback(WINDOW, mouse_event)
        cv2.setWindowProperty(
            WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
        )

        with mp.solutions.hands.Hands(
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=.65,
            min_tracking_confidence=.65,
        ) as tracker:

            while True:
                success, frame = camera.read()
                if not success:
                    print("Camera 1 stopped sending frames.")
                    break

                now = time.perf_counter()
                actual_dt = max(now - previous, .001)
                dt = min(actual_dt, .1)
                previous = now
                elapsed = now - started
                fps += (1 / actual_dt - fps) * .08
                smooth = 1 - math.exp(-10 * dt)

                frame = cv2.flip(frame, 1)
                small = cv2.resize(frame, (480, 270))
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                result = tracker.process(rgb)

                hands = result.multi_hand_landmarks or []
                descriptions = [describe_hand(h.landmark) for h in hands]

                raw_pose = "NO HAND"
                hand_position = None
                target_pitch = .12

                if len(descriptions) >= 2:
                    raw_pose = "TWO-HAND ZOOM"

                    palm_a = descriptions[0][1]
                    palm_b = descriptions[1][1]
                    distance = max(
                        float(np.linalg.norm(palm_a - palm_b)), 25
                    )

                    if two_hand_base is None:
                        two_hand_base = (distance, state["zoom"])

                    base_distance, base_zoom = two_hand_base
                    state["zoom"] = float(np.clip(
                        base_zoom * distance / base_distance, .45, 2.4
                    ))

                    target_center = (palm_a + palm_b) / 2
                    grab_offset = None
                    previous_palm = None

                elif descriptions:
                    two_hand_base = None

                    raw_pose, palm, pinch_position = descriptions[0]
                    hand_position = pinch_position

                    # If the tracked hand jumps, release the old grab.
                    if (
                        previous_palm is not None
                        and np.linalg.norm(palm - previous_palm) > 240
                    ):
                        grab_offset = None
                    previous_palm = palm.copy()

                    target_pitch = float(np.clip(
                        (palm[1] / HEIGHT - .5) * .9, -.5, .5
                    ))

                    if raw_pose == "GRAB":
                        if grab_offset is None:
                            grab_offset = target_center - pinch_position
                        target_center = pinch_position + grab_offset
                    else:
                        grab_offset = None
                        if raw_pose in ("PALM", "MOVE", "ROTATE"):
                            target_center = palm.copy()

                else:
                    two_hand_base = None
                    grab_offset = None
                    previous_palm = None

                if state["mouse_down"]:
                    target_center = (
                        state["mouse"] + state["drag_offset"]
                    )

                target_center = np.clip(
                    target_center, [75, 115], [WIDTH - 75, HEIGHT - 85]
                )

                # Stable poses prevent accidental rapid switching.
                if raw_pose != candidate:
                    candidate = raw_pose
                    candidate_since = now

                if now - candidate_since >= .18:
                    stable_pose = candidate

                if stable_pose == "FIST":
                    if not fist_latched:
                        index = (index + 1) % 12
                        burst = .7
                        visible = True
                        fist_latched = True
                elif stable_pose != "NO HAND":
                    fist_latched = False

                if stable_pose == "HIDE":
                    visible = False
                elif stable_pose == "PALM":
                    visible = True

                center += (target_center - center) * smooth
                state["center"] = center.copy()

                zoom += (state["zoom"] - zoom) * smooth
                pitch += (target_pitch - pitch) * smooth
                visibility += (float(visible) - visibility) * smooth
                current_shape += (shapes[index] - current_shape) * smooth
                color += (COLORS[index] - color) * smooth

                burst_target = .9 if stable_pose == "BURST" else 0.0
                burst += (
                    burst_target - burst
                ) * (1 - math.exp(-5 * dt))

                if stable_pose == "ROTATE":
                    yaw += dt * 1.65
                else:
                    desired_yaw = math.sin(elapsed * .35) * .35
                    difference = (
                        desired_yaw - yaw + math.pi
                    ) % math.tau - math.pi
                    yaw += difference * (1 - math.exp(-2 * dt))

                float_offset = np.array([
                    0, math.sin(elapsed * 1.2) * 4
                ])
                render_center = center + float_offset
                scale = 145 * zoom

                # 3D emblem particles.
                points = current_shape + scatter * burst
                px, py, perspective = project(
                    points, render_center, scale, yaw, pitch
                )

                shimmer = .7 + .3 * np.sin(elapsed * 2.2 + phase)
                intensity = np.clip(
                    perspective * shimmer * visibility, 0, 1
                )
                particle_colors = (
                    color[None, :] * .85 + 38
                ) * intensity[:, None]

                light.fill(0)
                add_particles(light, px, py, particle_colors)

                # Tilted 3D orbital dust ring.
                angle = orbit_angles + elapsed * .35
                orbit = np.column_stack((
                    np.cos(angle) * orbit_radius,
                    np.sin(angle) * orbit_radius * .2,
                    np.sin(angle) * orbit_radius * .75,
                ))

                ox, oy, orbit_depth = project(
                    orbit, render_center, scale, yaw * .25, pitch + .2
                )
                orbit_colors = (
                    np.clip(
                        orbit_depth * .45 * visibility, 0, 1
                    )[:, None] * color[None, :]
                )
                add_particles(light, ox, oy, orbit_colors)

                sharp = np.clip(light, 0, 255).astype(np.uint8)
                sharp = cv2.dilate(sharp, kernel)
                bloom = bloom_image(sharp, 2.2)

                # ---------------- COMET TRAILS ----------------

                trail_layer *= math.exp(-7 * dt)

                if visibility > .02:
                    comet_angle = (
                        elapsed * .85 + np.arange(3) * math.tau / 3
                    )
                    comet_points = np.column_stack((
                        np.cos(comet_angle) * 1.40,
                        np.sin(comet_angle) * .30,
                        np.sin(comet_angle) * .80,
                    ))

                    comet_x, comet_y, _ = project(
                        comet_points, render_center, scale,
                        yaw * .25, pitch + .2
                    )

                    for cx, cy in zip(comet_x, comet_y):
                        if 0 <= cx < WIDTH and 0 <= cy < HEIGHT:
                            glow_color = tuple(
                                float(value * visibility)
                                for value in color
                            )
                            cv2.circle(
                                trail_layer, (int(cx), int(cy)),
                                4, glow_color, -1
                            )
                            cv2.circle(
                                trail_layer, (int(cx), int(cy)),
                                1, (255 * visibility,) * 3, -1
                            )

                trail_image = np.clip(
                    trail_layer, 0, 255
                ).astype(np.uint8)
                trail_glow = bloom_image(trail_image, 1.8)

                output = cv2.add(background, sharp)
                output = cv2.addWeighted(output, 1, bloom, 2.1, 0)
                output = cv2.add(output, trail_image)
                output = cv2.addWeighted(
                    output, 1, trail_glow, 1.7, 0
                )

                # ---------------- FLOATING SPACE DUST ----------------

                dust_y[:] = (
                    dust_y - dust_speed * dt
                ) % HEIGHT

                dx = (
                    dust_x
                    + np.sin(elapsed * .3 + dust_phase) * 12
                ).astype(np.int32) % WIDTH
                dy = dust_y.astype(np.int32)

                dust_brightness = .35 + .65 * (
                    .5 + .5 * np.sin(elapsed * 1.5 + dust_phase)
                )
                dust_colors = (
                    dust_brightness[:, None] * color[None, :] * .48
                )

                dust_layer = np.zeros_like(output)
                dust_layer[dy, dx] = dust_colors.astype(np.uint8)
                output = cv2.add(output, dust_layer)

                # ---------------- ZODIAC SHOCKWAVE ----------------

                if index != previous_effect_index:
                    shockwaves.append({
                        "born": now,
                        "center": tuple(center.astype(int)),
                        "color": COLORS[index].copy(),
                    })
                    shockwaves = shockwaves[-4:]
                    previous_effect_index = index

                wave_layer = np.zeros_like(output)
                remaining_waves = []

                for wave in shockwaves:
                    age = now - wave["born"]
                    duration = 1.05

                    if age >= duration:
                        continue

                    remaining_waves.append(wave)
                    progress = age / duration
                    radius = int(
                        25 + 310 * (1 - (1 - progress) ** 2)
                    )
                    strength = (1 - progress) ** 2 * visibility
                    wave_color = tuple(
                        int(value * strength)
                        for value in wave["color"]
                    )

                    cv2.ellipse(
                        wave_layer, wave["center"],
                        (radius, max(1, int(radius * .58))),
                        -12, 0, 360, wave_color, 2, cv2.LINE_AA
                    )
                    cv2.ellipse(
                        wave_layer, wave["center"],
                        (
                            max(1, radius - 10),
                            max(1, int(radius * .58) - 6),
                        ),
                        -12, 0, 360,
                        tuple(int(v * .35) for v in wave_color),
                        1, cv2.LINE_AA
                    )

                shockwaves = remaining_waves
                output = cv2.add(output, wave_layer)

                # ---------------- SPARKLING HIGHLIGHTS ----------------

                if visibility > .05:
                    sparkle_layer = np.zeros_like(output)

                    for particle_id in range(0, PARTICLE_COUNT, 180):
                        sparkle = max(
                            0.0,
                            math.sin(
                                elapsed * 2.6 + phase[particle_id]
                            ),
                        ) ** 10

                        if sparkle < .2:
                            continue

                        sx, sy = int(px[particle_id]), int(py[particle_id])
                        if not (0 <= sx < WIDTH and 0 <= sy < HEIGHT):
                            continue

                        length = int(3 + sparkle * 7)
                        strength = sparkle * visibility
                        sparkle_color = (
                            int(220 * strength),
                            int(235 * strength),
                            int(255 * strength),
                        )

                        cv2.line(
                            sparkle_layer,
                            (sx - length, sy), (sx + length, sy),
                            sparkle_color, 1, cv2.LINE_AA
                        )
                        cv2.line(
                            sparkle_layer,
                            (sx, sy - length), (sx, sy + length),
                            sparkle_color, 1, cv2.LINE_AA
                        )

                    output = cv2.add(output, sparkle_layer)

                # ---------------- GRAB ENERGY RINGS ----------------

                if raw_pose == "GRAB" and hand_position is not None:
                    grab_layer = np.zeros_like(output)
                    grab_center = tuple(hand_position.astype(int))
                    rotation_degrees = elapsed * 100 % 360
                    grab_color = tuple(map(int, color))

                    for ring_number, radius in enumerate((24, 34)):
                        ring_angle = (
                            rotation_degrees
                            if ring_number == 0
                            else -rotation_degrees
                        )

                        for segment in range(3):
                            start_angle = ring_angle + segment * 120
                            cv2.ellipse(
                                grab_layer, grab_center,
                                (radius, radius), 0,
                                start_angle, start_angle + 72,
                                grab_color, 2, cv2.LINE_AA
                            )

                    cv2.circle(
                        grab_layer, grab_center, 3,
                        (245, 245, 255), -1
                    )
                    cv2.line(
                        grab_layer, grab_center,
                        tuple(center.astype(int)),
                        tuple(int(v * .35) for v in color),
                        1, cv2.LINE_AA
                    )
                    output = cv2.add(output, grab_layer)

                # ---------------- CAMERA PREVIEW ----------------

                if preview_enabled:
                    for hand in hands:
                        mp.solutions.drawing_utils.draw_landmarks(
                            small, hand,
                            mp.solutions.hands.HAND_CONNECTIONS,
                            mp.solutions.drawing_utils.DrawingSpec(
                                color=(210, 220, 150),
                                thickness=1, circle_radius=2,
                            ),
                            mp.solutions.drawing_utils.DrawingSpec(
                                color=(120, 150, 90), thickness=1,
                            ),
                        )

                    preview = cv2.resize(small, (208, 117))
                    output[HEIGHT - 174:HEIGHT - 57, 24:232] = preview
                    cv2.rectangle(
                        output,
                        (23, HEIGHT - 175), (233, HEIGHT - 56),
                        (70, 80, 100), 1
                    )
                    draw_text(
                        output, "CAMERA 1 / LIVE",
                        (24, HEIGHT - 184), .35
                    )

                # ---------------- INTERFACE ----------------

                accent = tuple(map(int, color))

                draw_text(
                    output,
                    "Z O D I A C   /   INTERACTIVE COSMOS",
                    (25, 32), .48
                )
                draw_text(output, NAMES[index], (24, 77), .95, accent)
                draw_text(
                    output,
                    f"{index + 1:02d}/12   {stable_pose}",
                    (26, 103), .42
                )

                draw_text(
                    output, f"{fps:.0f} FPS",
                    (WIDTH - 90, 31), .4
                )
                draw_text(
                    output, f"ZOOM {zoom:.2f}x",
                    (WIDTH - 128, 56), .4
                )
                draw_text(
                    output, "VISIBLE" if visible else "HIDDEN",
                    (WIDTH - 100, 81), .38, accent
                )

                if help_enabled:
                    draw_text(
                        output,
                        "FIST: NEXT   PALM: SHOW   PINCH: DRAG   "
                        "TWO HANDS: ZOOM   V: BURST   PINKY: HIDE",
                        (24, HEIGHT - 29), .35,
                    )
                    draw_text(
                        output,
                        "WHEEL / +/-: ZOOM   F: FULLSCREEN   M: MINIMIZE   "
                        "R: RESET   C: CAMERA   H: HELP   Q: EXIT",
                        (24, HEIGHT - 10), .33, (140, 150, 170),
                    )

                cv2.imshow(WINDOW, output)
                key = cv2.waitKey(1) & 0xFF

                if key in (27, ord("q")):
                    break

                if cv2.getWindowProperty(
                    WINDOW, cv2.WND_PROP_VISIBLE
                ) < 1:
                    break

                # ---------------- KEYBOARD CONTROLS ----------------

                if key in (ord("a"), ord("d")):
                    index = (
                        index + (1 if key == ord("d") else -1)
                    ) % 12
                    burst = .7

                elif key in (ord("+"), ord("=")):
                    state["zoom"] = min(2.4, state["zoom"] * 1.12)
                    two_hand_base = None

                elif key in (ord("-"), ord("_")):
                    state["zoom"] = max(.45, state["zoom"] / 1.12)
                    two_hand_base = None

                elif key == ord("f"):
                    fullscreen = not fullscreen
                    cv2.setWindowProperty(
                        WINDOW, cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN
                        if fullscreen else cv2.WINDOW_NORMAL,
                    )
                    if not fullscreen:
                        cv2.resizeWindow(WINDOW, WIDTH, HEIGHT)

                elif key == ord("m"):
                    fullscreen = False
                    cv2.setWindowProperty(
                        WINDOW,
                        cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_NORMAL,
                    )
                    minimize_window()

                elif key == ord("r"):
                    target_center = np.array(
                        [WIDTH * .56, HEIGHT * .52], np.float32
                    )
                    state["zoom"] = 1.0
                    state["mouse_down"] = False
                    state["drag_offset"] = None
                    two_hand_base = None
                    grab_offset = None
                    visible = True
                    burst = 0.0
                    trail_layer.fill(0)
                    shockwaves.clear()

                elif key == ord("c"):
                    preview_enabled = not preview_enabled

                elif key == ord("h"):
                    help_enabled = not help_enabled

                elif key == ord(" "):
                    visible = not visible

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()