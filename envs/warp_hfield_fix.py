"""Runtime fix for MuJoCo Warp heightfield contact normals ("cracks of doom").

MuJoCo Warp collides a geom with a heightfield by running GJK/EPA against each
triangular prism under the geom. When a foot sits near a triangle edge, EPA can
return the prism's *side wall* as the minimum-penetration direction, so the
contact normal is horizontal and the foot slides into the crack between prisms.
On this robot that made ~70% of nominal-gait rollouts fall on terrain where CPU
MuJoCo never falls (even on an all-zero heightfield; worse with finer grids).

MJX resolves this in ``mjx/_src/collision_convex.py::_hfield_collision``:
"Check that we're in the half-space of the hfield norm. If not, pick the top
face norm." MuJoCo Warp 3.8.1 lacks that check. ``apply()`` rebuilds Warp's
heightfield kernel from its own source with the same correction inserted, then
swaps it in. Nothing in site-packages is modified. If the installed
mujoco_warp source no longer matches, ``apply()`` raises instead of guessing.
"""

from __future__ import annotations

import inspect
import linecache
import textwrap

_TARGET = """\
          frame_local = make_frame(w1 - w2)
          normal_local = wp.vec3(frame_local[0, 0], frame_local[0, 1], frame_local[0, 2])
"""

_FIX = _TARGET + """\
          # [hfield fix] normal not pointing out of the heightfield top => it came
          # from a prism side wall; use the triangle's top-face normal (as MJX does).
          if normal_local[2] < 1.0e-6:
            top_n = wp.cross(prism[4] - prism[3], prism[5] - prism[3])
            if top_n[2] < 0.0:
              top_n = -top_n
            normal_local = wp.normalize(top_n)
"""

_applied = False


def apply() -> None:
    """Patch ``mujoco_warp`` in-process. Call before the first ``mjw.step``."""
    global _applied
    if _applied:
        return
    from mujoco_warp._src import collision_convex as cc

    builder = cc.ccd_hfield_kernel_builder
    orig = getattr(builder, "__wrapped__", None)
    if orig is None:
        raise RuntimeError("mujoco_warp: ccd_hfield_kernel_builder layout changed; hfield fix not applied")
    src = textwrap.dedent(inspect.getsource(orig))
    if src.count(_TARGET) != 1:
        raise RuntimeError(
            "mujoco_warp: heightfield kernel source changed; hfield fix not applied. "
            "Check whether upstream now corrects side-wall normals, then update envs/warp_hfield_fix.py."
        )
    # New name => new key in mujoco_warp's kernel cache, so a previously built
    # unpatched kernel can never be returned.
    src = src.replace(_TARGET, _FIX).replace(
        "def ccd_hfield_kernel_builder(", "def ccd_hfield_kernel_builder_fixed("
    )
    filename = "<mujoco_warp_hfield_fix>"
    # Warp reads kernel source via inspect; register the generated code with linecache.
    linecache.cache[filename] = (len(src), None, src.splitlines(True), filename)
    exec(compile(src, filename, "exec"), cc.__dict__)
    cc.ccd_hfield_kernel_builder = cc.__dict__["ccd_hfield_kernel_builder_fixed"]
    _applied = True
