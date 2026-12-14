"""Helper for scripts that use ``mujoco.viewer.launch_passive``."""

import atexit
import threading


def wait_for_viewer_at_exit(timeout: float = 5.0) -> None:
    """Call right after ``launch_passive``: lets the viewer thread finish closing before Python exits.

    MuJoCo shuts GLFW down at exit without waiting for that thread, which segfaults with MuJoCo 3.8.1 on Linux
    when the script closes the window itself. Exit handlers run last-in first-out, so this one has to be
    registered after the viewer has registered its own.
    """

    def wait() -> None:
        for t in threading.enumerate():
            if "_launch_internal" in t.name:
                t.join(timeout)

    atexit.register(wait)
