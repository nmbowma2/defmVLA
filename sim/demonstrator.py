"""Scripted pick-and-place demonstrator for DuoSim: IK waypoints for the arm on the cube's side, the other arm parked.

Waypoints (TCP, metres, rail frame; heights above the table top sim.table_z): above cube -> down -> close -> lift ->
above bowl -> lower -> open -> retreat.
Every IK call holds the approach straight down and the finger closing axis horizontal along `close_along`
(so the fingers straddle the cube instead of closing diagonally on it).
"""
import numpy as np


class Demonstrator:
    def __init__(self, sim, grasp_z=0.05, close_along="x", pre_z=0.18, carry_z=0.22, release_z=0.13, hold=20):
        self.sim, self.grasp_z, self.close_along = sim, grasp_z, close_along
        self.pre_z, self.carry_z, self.release_z, self.hold = pre_z, carry_z, release_z, hold

    CLEAR_MARGIN = 0.09      # carry: TCP this far above the top of the tallest obstacle (the carried cube hangs <= 5.2 cm)

    def waypoints(self, info):
        """[((x, y, z) TCP target, gripper target, steps)] and the IK options for them.
        Optional info (pick_place_wall / pick_largest): lift = height of the target's support above the table, size_ratio =
        its size / the standard cube's (grasp height scales with it), clear = top of the tallest obstacle above the table
        (the carry height follows it, so the lift shows the obstacle's height; with it, the move to the bowl passes a
        midpoint at carry height, as joint interpolation can sag between two far waypoints)."""
        (cx, cy), (bx, by), z0 = info["cube_xy"], info["bowl_xy"], self.sim.table_z
        grasp = z0 + info.get("lift", 0.0) + self.grasp_z * info.get("size_ratio", 1.0)
        pre = max(z0 + self.pre_z, grasp + self.pre_z - self.grasp_z)
        release = z0 + self.release_z
        if "clear" in info:
            carry = z0 + max(info["clear"] + self.CLEAR_MARGIN, self.release_z)
            mx, my = (cx + bx) / 2, (cy + by) / 2
            move = [((mx, my, carry), 1, 18), ((bx, by, carry), 1, 18)]
        else:
            carry = z0 + self.carry_z
            move = [((bx, by, carry), 1, 35)]
        pts = [((cx, cy, pre), 0, 30), ((cx, cy, grasp), 0, 25), ((cx, cy, grasp), 1, self.hold),
               ((cx, cy, carry), 1, 25), *move, ((bx, by, release), 1, 15),
               ((bx, by, release), 0, 15), ((bx, by, max(carry, z0 + self.carry_z)), 0, 20)]
        return pts, dict(close_along=self.close_along)

    def plan(self, info):
        """[(q7 target, gripper target, steps)] for the working arm of this episode: IK for each waypoint, seeded with
        the previous solution."""
        arm = info["arm"]
        pts, ik = self.waypoints(info)
        A, q_prev, out = self.sim.arms[arm], self.sim.home_q(arm), []
        for p, g, n in pts:
            q_prev, err, _ = A.solve(np.array(p), q0=q_prev, **ik)
            if err > 0.01:
                raise RuntimeError(f"IK failed for {arm} at {p}: position error {err:.3f} m")
            out.append((q_prev, g, n))
        return out

    def rollout(self, info, on_frame=None):
        """Run the plan; returns success. on_frame(rgb, depth, state, action) is called before every step (the
        recorder streams frames straight into its writer, so no second copy of an episode is held in RAM)."""
        sim, arm = self.sim, info["arm"]
        wps = self.plan(info)
        q_cur, g_cur = sim.home_q(arm), 0.0
        for q_t, g_t, n in wps:
            for i in range(1, n + 1):
                u = i / n
                tgt = sim.target(arm, np.append((1 - u) * q_cur + u * q_t, g_t if u > 0.3 else g_cur))
                if on_frame is not None:
                    rgb, dep = sim.images()
                    on_frame(rgb, dep, sim.state(), tgt)
                sim.step(tgt)
            q_cur, g_cur = q_t, g_t
        return sim.success()


class DrawerDemonstrator(Demonstrator):
    """Scripted drawer opening (scenario open_drawer; the drawer is DRAWER_JOINT in duo_env), same rollout / recording interface as Demonstrator.

    Waypoints (TCP, rail frame): in front of the handle -> onto the handle bar -> close -> pull straight back in
    `steps` IK steps -> open -> back off. The approach is horizontal (+x, towards the cabinet) and the fingers close
    vertically around the bar. Each arm grasps the bar `side_off` towards its own side of its centre."""

    def __init__(self, sim, pull=0.25, pre=0.10, inset=0.0, side_off=0.04, hold=15, steps=6):
        self.sim, self.pull, self.pre, self.inset, self.side_off, self.hold, self.steps = sim, pull, pre, inset, side_off, hold, steps

    def waypoints(self, info):
        hx, hy, hz = info["handle"]
        side_off = info.get("side_off", self.side_off)          # the scenario's own (duo_env.HANDLES), e.g. 0 for a knob
        y = hy + (side_off if info["arm"] == "left" else -side_off)
        gx = hx + self.inset
        pts = [((gx - self.pre, y, hz), 0, 40), ((gx, y, hz), 0, 25), ((gx, y, hz), 1, self.hold)]
        pts += [((gx - self.pull * i / self.steps, y, hz), 1, 10) for i in range(1, self.steps + 1)]
        pts += [((gx - self.pull, y, hz), 0, 12), ((gx - self.pull - 0.08, y, hz), 0, 20)]
        return pts, dict(close_along="z", approach=(1.0, 0.0, 0.0))
