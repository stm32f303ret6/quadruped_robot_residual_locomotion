"""MuJoCo window that reports held keys.

``mujoco.viewer`` cannot be used for driving: W/A/S/D/Q/E toggle its display options (wireframe, shadows, ...) and it
does not report key releases. This is a plain GLFW window with a camera that follows the robot from behind.
"""

from __future__ import annotations

from typing import Iterable, List, Set, Tuple

import glfw
import mujoco
import numpy as np

# Speed per key (m/s, m/s, rad/s); W and S walk at the speed set while driving (+/-)
FORWARD, SIDEWAYS, TURN = 0.15, 0.08, 0.5
# Walking forward or back and turning or stepping sideways at the same time: at most this fast
COMBINED_FORWARD = 0.12
SPEED_STEP = 0.01

KEYS = {
    "W": (glfw.KEY_W, glfw.KEY_UP),
    "S": (glfw.KEY_S, glfw.KEY_DOWN),
    "A": (glfw.KEY_A,),
    "D": (glfw.KEY_D,),
    "Q": (glfw.KEY_Q, glfw.KEY_LEFT),
    "E": (glfw.KEY_E, glfw.KEY_RIGHT),
}
# Keys that act once per press (see KeyboardWindow.pop_presses)
PRESS_KEYS = {glfw.KEY_1: "1", glfw.KEY_KP_1: "1", glfw.KEY_2: "2", glfw.KEY_KP_2: "2", glfw.KEY_3: "3",
              glfw.KEY_KP_3: "3", glfw.KEY_4: "4", glfw.KEY_KP_4: "4", glfw.KEY_F: "F"}
HELP = ("1/2/3/4  no stand / stand / walk / no RL\nW/S  forward / back\nA/D  step left / right\nQ/E  turn left / right\n"
        "+/-  walking speed\nF  flat / rough ground\nR  reset   Esc  quit\nmouse  rotate, zoom")


def command_from_keys(held: Iterable[str], speed: float = FORWARD) -> Tuple[float, float, float]:
    """(vx, vy, yaw rate) for the held keys, W and S walking at ``speed`` m/s; opposite keys cancel."""
    k = set(held)
    vy = SIDEWAYS * (("A" in k) - ("D" in k))
    wz = TURN * (("Q" in k) - ("E" in k))
    vx = 0.0
    if ("W" in k) != ("S" in k):
        vx = min(speed, COMBINED_FORWARD) if (vy or wz) else speed
        if "S" in k:
            vx = -vx
    return vx, vy, wz


class KeyboardWindow:
    def __init__(self, model: mujoco.MjModel, title: str = "quadruped", visible: bool = True,
                 speed: float = FORWARD, speed_range: Tuple[float, float] = (0.03, FORWARD)) -> None:
        if not glfw.init():
            raise RuntimeError("could not open a window (GLFW); is a display available?")
        glfw.window_hint(glfw.VISIBLE, glfw.TRUE if visible else glfw.FALSE)
        glfw.window_hint(glfw.SAMPLES, 4)
        self.window = glfw.create_window(1280, 800, title, None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("could not open a window (GLFW)")
        glfw.make_context_current(self.window)
        glfw.swap_interval(0)  # the caller paces the loop
        self.model = model
        self.scene = mujoco.MjvScene(model, maxgeom=2000)
        self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.option = mujoco.MjvOption()
        self.camera = mujoco.MjvCamera()
        self.camera.distance, self.camera.elevation = 0.8, -25.0
        self.orbit = 0.0       # mouse rotation relative to the robot's heading (deg)
        self.heading = None    # smoothed robot heading (deg)
        self.reset_requested = False
        self.presses: List[str] = []  # PRESS_KEYS values pressed since the last pop_presses()
        self.speed_range = speed_range
        self.speed = float(np.clip(speed, *speed_range))  # walking speed of W and S (m/s), +/- change it
        self._mouse = None
        glfw.set_key_callback(self.window, self._on_key)
        glfw.set_scroll_callback(self.window, self._on_scroll)
        glfw.set_cursor_pos_callback(self.window, self._on_cursor)

    def _on_key(self, window, key, _scancode, action, _mods) -> None:
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        if key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD, glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT):
            step = SPEED_STEP if key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD) else -SPEED_STEP
            self.speed = float(np.clip(round(self.speed + step, 3), *self.speed_range))
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif key == glfw.KEY_R:
            self.reset_requested = True
        elif key in PRESS_KEYS:
            self.presses.append(PRESS_KEYS[key])

    def pop_presses(self) -> List[str]:
        presses, self.presses = self.presses, []
        return presses

    def set_model(self, model: mujoco.MjModel) -> None:
        """Draw another world (e.g. the other terrain) from now on."""
        glfw.make_context_current(self.window)
        self.context.free()
        self.model = model
        self.scene = mujoco.MjvScene(model, maxgeom=2000)
        self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.heading = None

    def _on_scroll(self, _window, _dx, dy) -> None:
        self.camera.distance = float(np.clip(self.camera.distance * 0.9 ** dy, 0.25, 4.0))

    def _on_cursor(self, window, x, y) -> None:
        if self._mouse is not None and glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            self.orbit -= 0.3 * (x - self._mouse[0])
            self.camera.elevation = float(np.clip(self.camera.elevation - 0.3 * (y - self._mouse[1]), -89.0, 5.0))
        self._mouse = (x, y)

    @property
    def closed(self) -> bool:
        return bool(glfw.window_should_close(self.window))

    def held_keys(self) -> Set[str]:
        glfw.poll_events()
        return {name for name, codes in KEYS.items() if any(glfw.get_key(self.window, c) == glfw.PRESS for c in codes)}

    def draw(self, data: mujoco.MjData, position: np.ndarray, yaw: float, status: str,
             model: mujoco.MjModel = None) -> None:
        """``model``: the model simulating ``data``, if not the one the window was made for (same world)."""
        yaw_deg = float(np.degrees(yaw))
        if self.heading is None:
            self.heading = yaw_deg
        self.heading += 0.06 * ((yaw_deg - self.heading + 180.0) % 360.0 - 180.0)
        self.camera.lookat[:] = position
        self.camera.azimuth = self.heading + self.orbit
        width, height = glfw.get_framebuffer_size(self.window)
        if width == 0 or height == 0:  # minimized
            return
        view = mujoco.MjrRect(0, 0, width, height)
        mujoco.mjv_updateScene(model or self.model, data, self.option, None, self.camera, mujoco.mjtCatBit.mjCAT_ALL,
                               self.scene)
        mujoco.mjr_render(view, self.scene, self.context)
        grid = mujoco.mjtGridPos
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, grid.mjGRID_TOPLEFT, view, HELP, "", self.context)
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, grid.mjGRID_BOTTOMLEFT, view, status, "", self.context)
        glfw.swap_buffers(self.window)

    def close(self) -> None:
        self.context.free()
        glfw.destroy_window(self.window)
        glfw.terminate()
