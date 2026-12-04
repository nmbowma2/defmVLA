"""Isaac Sim environment for the prismatic FR3 duo (16-DoF bimanual, rail held fixed): table, cube + bowl, three
RGB-D cameras. Import AFTER creating the SimulationApp.

Layout (the same for state and action, so recorded data and rollouts agree):
    [left q1..q7, left gripper, right q1..q7, right gripper]   (+ rail position / target as a 17th entry with with_rail)
    gripper 0 = open .. 1 = closed.  state = measured, action = absolute joint-position target (gripper 0 / 1)

Cameras (RGB + planar depth): left_wrist, right_wrist (D405 on the hands), front (D435). Rig: sim/cameras.yaml.
Conditions: "normal", "low_contrast" (dim light, near-identical grey table / objects, neutral floor).
Scenarios (the arm, left or right, is fixed by the seed: even = left, odd = right, see sim/arms.py; the other one rests at its home pose, gripper open: the two
home poses are mirror images of each other, see home_q):
    pick_place              pick the opaque cube on the arm's side and put it in the bowl on that side
    pick_place_camo         the same with the cube coloured like the table: hard to see in RGB, plain in depth (a glass
                            cube was tried and dropped: Isaac's real-time renderer draws glass dark, i.e. EASIER in RGB)
    open_drawer             open the bottom drawer of NVIDIA's stock Sektion cabinet (the asset of Isaac Lab's
                            Isaac-Open-Drawer-Franka-v0), loaded from the Isaac asset server; success = drawer open >= 15 cm
    open_drawer_bar         the same, the bottom drawer's stock handle replaced by a thin bar along the whole drawer face
    open_drawer_knob        the same with a small round knob at the centre of the face instead (higher dexterity: ~1 cm
                            grasp tolerance). Both use the same instruction as open_drawer (see HANDLES)
    pick_place_wall         pick_place with a wall (coloured like the surface under it) between the cube and the bowl, of
                            random height: the carry height over it is only measurable in depth (sim/rig.py WALL)
    pick_largest            three red cubes of close sizes on thin camouflaged columns of random height; put the largest
                            in the bowl. Layouts are chosen so the largest often does not LOOK largest (sim/rig.py SIZE_TASK)
"""
import glob
import json
import os
from pathlib import Path

import numpy as np
import yaml
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.sensors.camera import Camera
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

from arms import arm_for_seed
from duo_kin import Arm, Chain, mirror_q
from rig import SIZE_TASK, WALL, front_view, layout, render_window, size_layout

HERE = Path(__file__).resolve().parent
CAMS = ["left_wrist", "right_wrist", "front"]
SIDES = ("left", "right")
ARM_DOF = ["fr3_joint%d" % i for i in range(1, 8)]
FINGERS = ["fr3_finger_joint1", "fr3_finger_joint2"]
FINGER_OPEN = 0.04                                      # finger joint travel (m): gripper 0 = open
STATE_ARM, STATE_GRIP = np.r_[0:7, 8:15], np.array([7, 15])     # where the joints / grippers sit in the 16-vector
# Rest pose of the RIGHT arm as on the physical system: the start pose of the working arm and the pose the idle arm holds.
# The left arm rests at its mirror image, mirror_q(REST_RIGHT) (see home_q).
REST_RIGHT = np.array([0, -0.5, 0, -2.4, 0, 1.9, 0.785])
# The pick-and-place layout (cube, bowl, table, mat) belongs to the camera rig: defaults in sim/rig.py, overridden
# by the `layout` section of the rig file (sim/cameras_full.yaml: placed for, and measured with, the 1280x720 ego camera).
TABLE_X_DRAWER = (0.18, 1.30)        # open_drawer: longer, the cabinet (x up to ~1.1) stands on it (sim only, no real cabinet)
# cabinet = None keeps the stock cabinet look, a colour paints all of it (handle too). mat = None: no mat (uniform table).
# pick_place_camo gives the cube the colour of the surface it stands on (the mat, else the table).
# normal table / mat albedos are tuned so the rendered ego image matches the real photos (white table ~(176,174,175),
# mat ~(32,38,36) in 8-bit RGB): rendered (177,174,176) and (33,39,36). The mat is matte (roughness 0.95, ior 1.1): with the
# default specular it cannot render darker than ~59, whatever its albedo.
CONDITIONS = {
    "normal": dict(dome=900.0, table=(0.174, 0.163, 0.170), mat=(0.017, 0.020, 0.019), cube=(0.85, 0.10, 0.10), bowl=(0.10, 0.25, 0.85),
                   neutral_floor=False, cabinet=None),
    "low_contrast": dict(dome=250.0, table=(0.46, 0.46, 0.46), mat=None, cube=(0.50, 0.49, 0.49), bowl=(0.41, 0.43, 0.46),
                         neutral_floor=True, cabinet=(0.47, 0.47, 0.47)),
}
TABLE_SURFACE, MAT_SURFACE = dict(roughness=0.8), dict(roughness=0.95, ior=1.1)

SCENARIOS = {                        # scenario -> language instruction
    "pick_place": "pick up the cube and place it in the bowl",
    "pick_place_camo": "pick up the cube and place it in the bowl",
    "open_drawer": "open the bottom drawer of the cabinet",
    # same cabinet and instruction, the stock bottom-drawer handle swapped for custom geometry (see HANDLES): the
    # instruction does not say which handle, so the policy has to read the handle's shape from the images
    "open_drawer_bar": "open the bottom drawer of the cabinet",
    "open_drawer_knob": "open the bottom drawer of the cabinet",
    "pick_place_wall": "pick up the cube and place it in the bowl",   # + a wall of random height to carry it over (rig.WALL)
    "pick_largest": "put the largest cube in the bowl",              # 3 cubes, sizes hidden from RGB (rig.SIZE_TASK)
}
DRAWER_SCENARIOS = ("open_drawer", "open_drawer_bar", "open_drawer_knob")
# Custom bottom-drawer handles (metres). Both stand off the drawer face so their grasp centre sits where the stock bar's
# did (STANDOFF = 3.2 cm in front of the face), so DrawerDemonstrator's approach and pull are unchanged.
#   bar : a thin round bar along the WHOLE drawer face (face width minus `margin` per end), on two posts at its ends.
#         side_off = where each arm grasps it, from the centre towards its own side.
#   knob: a small round knob (cap on a thin stem) at the centre of the face; the fingers close on the cap.
#         side_off 0: there is only one place to grasp it (tolerance ~ the cap radius, 1.25 cm).
HANDLE_STANDOFF = 0.032
HANDLES = {
    "open_drawer_bar": dict(kind="bar", radius=0.006, margin=0.015, post_radius=0.005, side_off=0.04),
    "open_drawer_knob": dict(kind="knob", cap_radius=0.0125, cap_len=0.022, stem_radius=0.006, side_off=0.0),
}
HANDLE_RGB = (0.08, 0.08, 0.09)       # dark metal, like the stock handle (low_contrast paints it the cabinet grey)
CUBE_SIZE = 0.05
BOWL_PARTS = [((0, 0, 0.005), (0.16, 0.16, 0.01)), ((0.075, 0, 0.03), (0.01, 0.16, 0.05)),    # (offset from the bowl
              ((-0.075, 0, 0.03), (0.01, 0.16, 0.05)), ((0, 0.075, 0.03), (0.16, 0.01, 0.05)),  # centre, size): base + 4 walls
              ((0, -0.075, 0.03), (0.16, 0.01, 0.05))]
BOWL_SUCCESS_M = 0.07                # cube centre within this of the bowl centre (x, y) and this above the table
CABINET_USD = "/Isaac/Props/Sektion_Cabinet/sektion_cabinet_instanceable.usd"   # relative to the Isaac asset root
CAB_NOM = (0.89, 0.0)            # cabinet origin xy (drawers face the robot, -x), randomised by +-CAB_JITTER
CAB_JITTER = (0.02, 0.03)
# Two limits pin the cabinet x (origin 0.87 .. 0.91):
#   - clear of the arms at rest (REST_RIGHT, mirrored): the door face is 0.324 in front of the origin and the D405s reach
#     x = 0.535 inside the cabinet's width, so the origin needs >= 0.859 (0.87 leaves 1.1 cm);
#   - bottom-drawer handle fully in the front camera (sim/cameras_full.yaml): origin <= ~0.915 (0.91 puts it on rows 5-41
#     of 720; 0.87 on 26-63). The old 0.74 +- 0.04 suited the old IK start pose, which sat further back.
CAB_Z = 0.4                      # cabinet origin above the surface it stands on (the table)
CAB_QUAT = (0.0, 0.0, 0.0, 1.0)  # 180 deg about z (w, x, y, z)
# Which drawer: the bottom one. With the calibrated ego camera (sim/cameras.yaml) and the cabinet on the real table
# height, the top-drawer handle (z ~ 0.80) is above the camera's view; the bottom one is in it.
DRAWER_JOINT = "drawer_bottom_joint"
HANDLE_OFF = np.array([-0.356, 0.0, 0.198])   # bottom-drawer handle bar centre from the cabinet origin (drawer closed)
#                      top drawer: joint "drawer_top_joint", handle offset (-0.356, 0, 0.327)
DRAWER_SUCCESS_M = 0.15                        # drawer travel 0..0.40 m
SOFT_FINGER_RGB = (0.80, 0.05, 0.05)   # the real soft fingers are red; the URDF importer drops the URDF colour
F32_MAX = float(np.finfo(np.float32).max)


def other_arm(arm):
    return "right" if arm == "left" else "left"


def usd_path(variant):
    hits = sorted(h for h in glob.glob(str(HERE / "robot" / "usd" / variant / "**" / f"duo_{variant}.usd*"), recursive=True)
                  if "payloads" not in h)
    if not hits:
        raise FileNotFoundError(f"no USD for variant '{variant}': run `python sim/build_usd.py` (needs Isaac Sim)")
    return hits[0]


def _focal(hfov_deg, aperture=20.955):
    return aperture / (2 * np.tan(np.radians(hfov_deg) / 2))


def _look_at(eye, target, up=(0, 0, 1.0)):
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = r, np.cross(r, f), -f, eye        # USD camera looks down -Z, up is +Y
    return M


def _cv_to_usd(T):
    """4x4 pose of an OpenCV optical frame (x right, y down, z forward) -> the same camera as a USD camera
    (x right, y up, looks down -z)."""
    T = np.array(T, float)
    T[:3, 1:3] *= -1.0
    return T


def _add_camera(stage, path, M):
    xf = UsdGeom.Xformable(UsdGeom.Camera.Define(stage, path).GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(Gf.Matrix4d(M.T.tolist()))
    return path


def _surface(obj, roughness, ior=None):
    """Set roughness (and ior: specular strength) on an isaacsim object's preview-surface material."""
    sh = obj.get_applied_visual_material().shaders_list[0]
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    if ior is not None:
        sh.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(ior)


def _material(stage, name, rgb, roughness):
    mat = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    sh = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _bind(prim, mat):
    """strongerThanDescendants also reaches the meshes inside instanceable prims, which cannot be edited themselves."""
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants)


def _paint_soft_fingers(stage, root):
    """Bind a red material to every soft-finger mesh under root (matched by link or mesh name, since fixed joints
    are merged at import): on the first matching prim of each branch (link, visual or mesh). Prints a warning when
    none matched."""
    mat, painted = _material(stage, "soft_finger_red", SOFT_FINGER_RGB, 0.6), []
    it = iter(Usd.PrimRange(stage.GetPrimAtPath(root)))
    for p in it:
        path = str(p.GetPath())
        low = path.lower()
        if "soft_finger" not in low and "mount_gripper" not in low:
            continue
        _bind(p, mat)
        if p.IsA(UsdGeom.Gprim):
            UsdGeom.Gprim(p).CreateDisplayColorAttr([Gf.Vec3f(*SOFT_FINGER_RGB)])
        painted.append(path)
        it.PruneChildren()                                       # its descendants are covered by this binding
    if painted:
        print(f"soft fingers painted red: {len(painted)} prims, e.g. {painted[:2]}", flush=True)
    else:
        print("WARNING: no soft-finger prims found to paint red", flush=True)


def _box(cls, path, lo_hi_x, lo_hi_y, z, height, color, **kw):
    """Axis-aligned box spanning x and y ranges, centred at height z."""
    (x0, x1), (y0, y1) = lo_hi_x, lo_hi_y
    return cls(path, name=path.rsplit("/", 1)[-1], position=np.array([(x0 + x1) / 2, (y0 + y1) / 2, z]),
               scale=np.array([x1 - x0, y1 - y0, height]), color=np.array(color), **kw)


def _uninstance(stage, root):
    """Turn every instanceable prim under root into an ordinary prim, so the asset's meshes and colliders can be edited
    (instance proxies are read-only). Returns how many were converted."""
    n = 0
    while True:
        inst = [p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.IsInstance()]
        if not inst:
            return n
        for p in inst:
            p.SetInstanceable(False)
        n += len(inst)


def _joint_link(stage, root, joint_name):
    """The drawer link a cabinet joint moves (its body whose name contains 'drawer')."""
    for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if p.GetName() == joint_name and p.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(p)
            for rel in (j.GetBody1Rel(), j.GetBody0Rel()):
                t = rel.GetTargets()
                if t and "drawer" in t[0].name.lower():
                    return stage.GetPrimAtPath(t[0])
    raise RuntimeError(f"no joint '{joint_name}' with a drawer body under {root}")


def _hide_stock_handle(stage, root):
    """Hide the stock bottom-drawer handle and switch off its collision. Matches prims whose name contains 'handle' on
    the bottom drawer (joints excluded), keeping the outermost of each branch. Returns (hidden paths, colliders off)."""
    hits = []
    it = iter(Usd.PrimRange(stage.GetPrimAtPath(root)))
    for p in it:
        path = str(p.GetPath()).lower()
        if "handle" in p.GetName().lower() and "bottom" in path and not p.IsA(UsdPhysics.Joint):
            hits.append(p)
            it.PruneChildren()
    if not hits:
        drawers = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if "drawer" in str(p.GetPath()).lower()]
        raise RuntimeError("no stock bottom-drawer handle found to replace; cabinet prims with 'drawer':\n  "
                           + "\n  ".join(drawers[:60]))
    off = 0
    for h in hits:
        if h.IsA(UsdGeom.Imageable):
            UsdGeom.Imageable(h).MakeInvisible()
        for q in Usd.PrimRange(h):
            if q.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(q).CreateCollisionEnabledAttr(False)
                off += 1
    return [str(h.GetPath()) for h in hits], off


def _cylinder(stage, path, axis, radius, height, offset):
    """Colliding cylinder at `offset` in its parent's frame."""
    c = UsdGeom.Cylinder.Define(stage, path)
    c.CreateAxisAttr(axis)
    c.CreateRadiusAttr(radius)
    c.CreateHeightAttr(height)
    c.CreateExtentAttr([(-radius if axis != "X" else -height / 2, -radius if axis != "Y" else -height / 2,
                         -radius if axis != "Z" else -height / 2),
                        (radius if axis != "X" else height / 2, radius if axis != "Y" else height / 2,
                         radius if axis != "Z" else height / 2)])
    c.AddTranslateOp().Set(Gf.Vec3d(*map(float, offset)))
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    return c


class DuoSim:
    def __init__(self, variant="actual", condition="normal", cameras_yaml=None, with_rail=False, scenario="pick_place"):
        if scenario not in SCENARIOS:
            raise ValueError(f"scenario must be one of {list(SCENARIOS)}")
        self.variant, self.condition, self.with_rail, self.scenario = variant, condition, with_rail, scenario
        self.task = SCENARIOS[scenario]
        with open(cameras_yaml or HERE / "cameras.yaml") as fh:
            self.cfg = yaml.safe_load(fh)
        self.layout = L = layout(self.cfg)
        self.fps, self.substeps = int(self.cfg["sim"]["fps"]), int(self.cfg["sim"]["substeps"])
        self.table_z = tz = float(self.cfg.get("scene", {}).get("table_z", 0.0))     # table top height (world z)
        self.state_dim = 16 + int(with_rail)
        cond = CONDITIONS[condition]
        self.world = World(stage_units_in_meters=1.0, physics_dt=1 / (self.fps * self.substeps), rendering_dt=1 / self.fps)
        stage = get_current_stage()
        self.world.scene.add_default_ground_plane()
        self._build_scene(stage, cond, L, tz)
        add_reference_to_stage(usd_path(variant), "/World/duo")
        stage.GetPrimAtPath("/World/duo").GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physx")
        _paint_soft_fingers(stage, "/World/duo")
        self.robot = self.world.scene.add(SingleArticulation(prim_path="/World/duo/Geometry/rail_link", name="duo"))
        # cameras: wrists on link7; front at the calibrated pose (sim/calibration_to_cameras.py) when present, else eye / target
        w, f = self.cfg["wrist"], self.cfg["front"]
        self.cam_cfg = {"left_wrist": w, "right_wrist": w, "front": f}
        link7 = lambda s: "/".join(["/World/duo/Geometry/rail_link/base_link"] + [f"{s}_fr3_link{i}" for i in range(1, 8)])
        paths = {f"{s}_wrist": _add_camera(stage, link7(s) + "/wrist_cam", self._wrist_local(s)) for s in SIDES}
        paths["front"] = _add_camera(stage, "/World/front_cam", _cv_to_usd(f["T_world_cam"]) if "T_world_cam" in f
                                     else _look_at(f["eye"], f["target"]))
        self.world.reset()
        # per camera: rendered size and crop (calibrated centre), the crop as slices, the usable depth range (finite
        # bounds, so +-inf readings always fall outside it)
        self.window, self.cams, self._crop, self._depth_range = {}, {}, {}, {}
        for n in CAMS:
            self.window[n] = v = render_window(self.cam_cfg[n])
            (W, H), (x0, y0) = self.cam_cfg[n]["resolution"], v["crop"]
            self._crop[n] = (slice(y0, y0 + H), slice(x0, x0 + W))
            if self.cam_cfg[n].get("depth_range"):
                near, far = self.cam_cfg[n]["depth_range"]
                self._depth_range[n] = (max(near, -F32_MAX), min(far, F32_MAX))
            c = self.cams[n] = Camera(prim_path=paths[n], name=n, resolution=v["resolution"])
            c.initialize()
            c.set_focal_length(_focal(v["hfov_deg"]) / 10.0)     # API takes cm-scaled units
            c.set_clipping_range(*self.cam_cfg[n]["clip"])
            c.add_distance_to_image_plane_to_frame()
        self.names = names = list(self.robot.dof_names)
        self.idx = {s: dict(arm=np.array([names.index(f"{s}_{n}") for n in ARM_DOF]),
                            fingers=np.array([names.index(f"{s}_{n}") for n in FINGERS])) for s in SIDES}
        self._arm_idx = np.concatenate([self.idx[s]["arm"] for s in SIDES])          # state order: left 7, right 7
        self._finger_idx = np.stack([self.idx[s]["fingers"] for s in SIDES])        # (2 sides, 2 fingers)
        self.slider = names.index("base_slider_joint")
        finger = np.array(["finger_joint" in nm for nm in names])
        kp, kd = np.where(finger, 2000.0, 800.0), np.where(finger, 100.0, 80.0)
        kp[self.slider], kd[self.slider] = 20000.0, 2000.0
        self.robot.get_articulation_controller().set_gains(kps=kp, kds=kd)
        if self.cabinet is not None:
            # the task drawer: free, damped (stays where it is pulled to); the other drawer and the doors held shut
            cn = list(self.cabinet.dof_names)
            self.drawer = cn.index(DRAWER_JOINT)
            ckp, ckd = np.full(len(cn), 1.0e4), np.full(len(cn), 1.0e3)
            ckp[self.drawer], ckd[self.drawer] = 0.0, 20.0
            self.cabinet.get_articulation_controller().set_gains(kps=ckp, kds=ckd)
        self.arms = {s: Arm(s, variant=variant) for s in SIDES}
        self._home = {}
        for _ in range(10):
            self.world.step(render=True)

    def _build_scene(self, stage, cond, L, tz):
        """Table (+ mat), floor, light, and the task objects: cube + bowl, or the cabinet for open_drawer."""
        self.table_x = TABLE_X_DRAWER if self.scenario in DRAWER_SCENARIOS else L["table_x"]
        _surface(_box(FixedCuboid, "/World/table", self.table_x, L["table_y"], (tz - 0.05) / 2, tz + 0.05, cond["table"]),
                 **TABLE_SURFACE)
        if cond["mat"] is not None:                                # 1 mm mat, its top 0.5 mm above the table top
            _surface(_box(FixedCuboid, "/World/mat", L["mat_x"], L["mat_y"], tz, 0.001, cond["mat"]), **MAT_SURFACE)
        if cond["neutral_floor"]:                                  # hide the blue grid floor
            for p in Usd.PrimRange(stage.GetPrimAtPath("/World/defaultGroundPlane")):
                if p.IsA(UsdGeom.Imageable):
                    UsdGeom.Imageable(p).MakeInvisible()
            _box(FixedCuboid, "/World/floor", (-3.55, 4.45), (-4.0, 4.0), -0.11, 0.1, np.array(cond["table"]) * 0.9)
        UsdLux.DomeLight.Define(stage, "/World/dome").CreateIntensityAttr(cond["dome"])
        self.cube, self.bowl, self.cabinet, self.bowl_xy = None, [], None, None
        self.handle_off, self.handle_side_off = HANDLE_OFF.copy(), None
        if self.scenario in DRAWER_SCENARIOS:
            from isaacsim.storage.native import get_assets_root_path
            assets = get_assets_root_path()
            if not assets:
                raise RuntimeError("open_drawer needs the Isaac asset server (stock Sektion cabinet); none is reachable")
            add_reference_to_stage(assets + CABINET_USD, "/World/cabinet")
            xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World/cabinet"))
            xf.ClearXformOpOrder()
            xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(CAB_NOM[0], CAB_NOM[1], tz + CAB_Z))
            xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*CAB_QUAT))
            if self.scenario in HANDLES:             # before the paint: low_contrast paints the new handle grey too
                self._swap_handle(stage, HANDLES[self.scenario], np.array([*CAB_NOM, tz + CAB_Z]))
            if cond["cabinet"] is not None:
                _bind(stage.GetPrimAtPath("/World/cabinet"), _material(stage, "cabinet_paint", cond["cabinet"], 0.7))
            self.cabinet =self.world.scene.add(SingleArticulation(prim_path="/World/cabinet", name="cabinet"))
            return
        camo = self.scenario == "pick_place_camo"                  # same colour / surface as what it stands on
        under = "mat" if cond["mat"] is not None else "table"
        under_surface = MAT_SURFACE if under == "mat" else TABLE_SURFACE
        self.wall, self.cubes, self.columns = None, [], []
        if self.scenario == "pick_largest":                        # cubes[-1] = the largest = the target (self.cube)
            for i, s in enumerate(SIZE_TASK["sizes"]):
                c = DynamicCuboid(f"/World/cube_{i}", name=f"cube_{i}", position=np.array([0.4 + 0.1 * i, 0.6, tz + s / 2]),
                                  scale=np.full(3, s), color=np.array(cond["cube"]), mass=0.08)
                col = FixedCuboid(f"/World/column_{i}", name=f"column_{i}",
                                  position=np.array([0.4 + 0.1 * i, 0.6, tz - SIZE_TASK["col_H"]]),
                                  scale=np.array([SIZE_TASK["foot"] * s, SIZE_TASK["foot"] * s, SIZE_TASK["col_H"]]),
                                  color=np.array(cond[under]))
                _surface(col, **under_surface)
                self.cubes.append(c)
                self.columns.append(col)
            self.cube = self.cubes[-1]
        else:
            self.cube = DynamicCuboid("/World/cube", name="cube", position=np.array([*L["cube_nom"], tz + CUBE_SIZE / 2]),
                                      scale=np.full(3, CUBE_SIZE), color=np.array(cond[under] if camo else cond["cube"]), mass=0.08)
            self.cubes = [self.cube]
            if camo:
                _surface(self.cube, **under_surface)
        if self.scenario == "pick_place_wall":                     # parked below the table until reset places it
            self.wall = FixedCuboid("/World/wall", name="wall", position=np.array([np.mean(WALL["x"]), 0.6, tz - WALL["H"]]),
                                    scale=np.array([WALL["x"][1] - WALL["x"][0], WALL["thick"], WALL["H"]]),
                                    color=np.array(cond[under]))
            _surface(self.wall, **under_surface)
        for i, (p, s) in enumerate(BOWL_PARTS):
            o = FixedCuboid(f"/World/bowl_{i}", name=f"bowl_{i}", position=np.array([*L["bowl_nom"], tz]) + np.array(p),
                            scale=np.array(s), color=np.array(cond["bowl"]))
            self.bowl.append((o, np.array(p, float)))             # (object, offset from the bowl centre)

    def _swap_handle(self, stage, spec, cab):
        """Replace the stock bottom-drawer handle with spec (HANDLES): hide the stock one (visual + collision), then attach
        the new geometry to the drawer link, so it moves with the drawer. Placed from the drawer's measured bounds (cabinet
        at its nominal pose `cab`, drawer shut): centre HANDLE_STANDOFF in front of the face, at the face's centre y and
        the stock handle's height. Sets self.handle_off (grasp centre from the cabinet origin) and self.handle_side_off."""
        n_inst = _uninstance(stage, "/World/cabinet")
        drawer = _joint_link(stage, "/World/cabinet", DRAWER_JOINT)
        hidden, n_col = _hide_stock_handle(stage, "/World/cabinet")
        if n_col == 0:
            print("WARNING: the stock handle has no collider of its own (merged into the drawer?): it still collides", flush=True)
        box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
                                ).ComputeWorldBound(drawer).ComputeAlignedRange()
        lo, hi = np.array(box.GetMin()), np.array(box.GetMax())
        width = hi[1] - lo[1]
        if box.IsEmpty() or not 0.2 < width < 1.2:
            raise RuntimeError(f"drawer {drawer.GetPath()} bounds {lo.round(3)}..{hi.round(3)} do not look like a drawer")
        centre = np.array([lo[0] - HANDLE_STANDOFF, (lo[1] + hi[1]) / 2, cab[2] + HANDLE_OFF[2]])
        # a world-aligned frame at the grasp centre, expressed in the drawer link's frame (USD: row vectors)
        link_w = UsdGeom.XformCache().GetLocalToWorldTransform(drawer)
        local = Gf.Matrix4d().SetTranslate(Gf.Vec3d(*map(float, centre))) * link_w.GetInverse()
        root = str(drawer.GetPath()) + "/custom_handle"
        xf = UsdGeom.Xform.Define(stage, root)
        xf.AddTransformOp().Set(local)
        if spec["kind"] == "bar":
            L = width - 2 * spec["margin"]
            _cylinder(stage, root + "/bar", "Y", spec["radius"], L, (0, 0, 0))
            for i, y in enumerate((-(L / 2 - 0.015), L / 2 - 0.015)):   # posts from the bar back to the face (+x)
                _cylinder(stage, f"{root}/post{i}", "X", spec["post_radius"], HANDLE_STANDOFF, (HANDLE_STANDOFF / 2, y, 0))
            desc = f"bar {L * 100:.1f} cm long, {spec['radius'] * 200:.1f} cm thick"
        elif spec["kind"] == "knob":
            stem = HANDLE_STANDOFF - spec["cap_len"] / 2                # from the back of the cap to the face
            _cylinder(stage, root + "/cap", "X", spec["cap_radius"], spec["cap_len"], (0, 0, 0))
            _cylinder(stage, root + "/stem", "X", spec["stem_radius"], stem, (spec["cap_len"] / 2 + stem / 2, 0, 0))
            desc = f"knob {spec['cap_radius'] * 200:.1f} cm across, {spec['cap_len'] * 100:.1f} cm deep"
        else:
            raise ValueError(f"unknown handle kind {spec['kind']}")
        _bind(xf.GetPrim(), _material(stage, "handle_metal", HANDLE_RGB, 0.35))
        self.handle_off, self.handle_side_off = centre - cab, float(spec["side_off"])
        print(f"handle swapped ({self.scenario}): {desc}; stock handle hidden {hidden} ({n_col} colliders off, "
              f"{n_inst} prims un-instanced); drawer face x={lo[0]:.3f} y={lo[1]:.3f}..{hi[1]:.3f}; grasp centre from cabinet "
              f"origin {self.handle_off.round(3)} (stock {HANDLE_OFF})", flush=True)

    # ---------- geometry helpers
    def _wrist_local(self, side):
        """D405 pose in the link7 frame as a USD camera (-Z forward, +Y up); fingers at the bottom of the frame.
        With wrist.T_flange_cam (the hand-eye calibration, flange = fr3_link8) that pose is used; otherwise the URDF
        d405 link + wrist.offset_xyz."""
        def link7_to(link):
            fk0 = lambda tip: Chain(f"{side}_{tip}", arm_prefix=f"{side}_fr3_joint", variant=self.variant).fk(np.zeros(7))
            return np.linalg.inv(fk0("fr3_link7")) @ fk0(link)
        wc = self.cfg["wrist"]
        if "T_flange_cam" in wc:
            return link7_to("fr3_link8") @ _cv_to_usd(wc["T_flange_cam"])
        cam = np.diag([-1.0, 1.0, -1.0, 1.0])
        cam[:3, 3] = wc["offset_xyz"]
        return link7_to("d405") @ cam

    def camera_info(self, square):
        """Intrinsics of every camera as rendered and after EpisodeWriter's centre square crop + resize to `square`
        (0 / None: stored exactly as rendered)."""
        out = {}
        for n in CAMS:
            c = self.cam_cfg[n]
            W, H = c["resolution"]
            fx = W / (2 * np.tan(np.radians(c["hfov_deg"]) / 2))
            (rw, rh), (x0, y0) = self.window[n]["resolution"], self.window[n]["crop"]
            out[n] = dict(resolution=[W, H], hfov_deg=c["hfov_deg"], fx=fx, fy=fx, cx=rw / 2 - x0, cy=rh / 2 - y0, clip=c["clip"],
                          depth_range=c.get("depth_range"))
            if square:
                s = square / min(W, H)
                out[n].update(square=dict(size=square, fx=fx * s, fy=fx * s, cx=square / 2, cy=square / 2,
                                          hfov_deg=float(np.degrees(2 * np.arctan(min(W, H) / 2 / fx)))))
        return out

    def home_q(self, side):
        """Start pose of the working arm and rest pose of the idle one: REST_RIGHT (the physical right arm's rest pose) for
        the right arm, its exact joint-space mirror for the left, so both hands, their fingers and their D405s rest
        mirror-symmetric."""
        if not self._home:
            q_left = mirror_q(REST_RIGHT)
            lim = self.arms["left"].lim
            if not ((q_left >= lim[:, 0]) & (q_left <= lim[:, 1])).all():
                raise RuntimeError(f"mirrored rest pose {q_left.round(3)} is outside the left arm's joint limits")
            self._home = dict(left=q_left, right=REST_RIGHT.copy())
        return self._home[side]

    def idle8(self, side):
        """8-entry target of the arm that is not working: its home pose, gripper open."""
        return np.append(self.home_q(side), 0.0)

    # ---------- episode
    def reset(self, seed, arm=None):
        """Randomise by seed: working arm (unless given: even seed = left, odd = right, so consecutive seeds split
        exactly; sim/arms.py) and the object pose (cube, or cabinet for open_drawer). Returns an info dict for the demonstrator."""
        rng = np.random.default_rng(seed)
        rng.choice(["left", "right"])  # the former random arm draw, kept so a given arm and the seed's own arm get the same layout
        arm = arm or arm_for_seed(seed)
        sgn = 1.0 if arm == "left" else -1.0
        if self.scenario in DRAWER_SCENARIOS:
            cab_xy =np.array([CAB_NOM[0] + rng.uniform(-CAB_JITTER[0], CAB_JITTER[0]),
                               CAB_NOM[1] + rng.uniform(-CAB_JITTER[1], CAB_JITTER[1])])
            cab = np.array([*cab_xy, self.table_z + CAB_Z])
            self.cabinet.set_world_pose(position=cab, orientation=np.array(CAB_QUAT))
            z = np.zeros(len(self.cabinet.dof_names))
            self.cabinet.set_joint_positions(z)
            self.cabinet.set_joint_velocities(z)
            self.cabinet.apply_action(ArticulationAction(joint_positions=z))
            extra = dict(cab_xy=cab_xy, handle=cab + self.handle_off)
            if self.handle_side_off is not None:
                extra["side_off"] = self.handle_side_off
        else:
            (cx, cy), (rx, ry), (bx, by) = (self.layout[k] for k in ("cube_nom", "cube_range", "bowl_nom"))
            if self.scenario == "pick_place_wall":                 # room for the wall between the cube and the bowl
                (cy, ry), by = WALL["cube_y"], WALL["bowl_y"]
            cube_xy = np.array([cx + rng.uniform(-rx, rx), sgn * (cy + rng.uniform(-ry, ry))])
            self.bowl_xy = np.array([bx, sgn * by])
            centre, mirror = np.array([*self.bowl_xy, self.table_z]), np.array([1.0, sgn, 1.0])
            for o, off in self.bowl:
                o.set_world_pose(position=centre + off * mirror)
            extra = dict(bowl_xy=self.bowl_xy.copy())
            if self.scenario == "pick_largest":
                lay = size_layout(rng, sgn, self.table_z, front_view(self.cfg))
                sizes, H = np.array(SIZE_TASK["sizes"]), SIZE_TASK["col_H"]
                for c, col, s, xy, h in zip(self.cubes, self.columns, sizes, lay["xy"], lay["lift"]):
                    top = h if h > 0 else -0.003                   # no column: sunk just below the table / mat
                    col.set_world_pose(position=np.array([*xy, self.table_z + top - H / 2]))
                    self._place_cube(c, xy, self.table_z + max(top, 0.0) + s / 2 + 0.001)
                cube_xy = lay["xy"][-1]
                extra.update(lift=float(lay["lift"][-1]), size_ratio=float(sizes[-1] / CUBE_SIZE),
                             clear=float(np.max(lay["lift"] + sizes)), illusion=lay["illusion"],
                             cubes_xy=lay["xy"].round(4).tolist(), lifts=lay["lift"].round(4).tolist())
            else:
                self._place_cube(self.cube, cube_xy, self.table_z + CUBE_SIZE / 2)
            if self.wall is not None:                              # only its top h shows above the table
                h = float(rng.uniform(*WALL["h"]))
                self.wall.set_world_pose(position=np.array([np.mean(WALL["x"]), sgn * WALL["y"], self.table_z + h - WALL["H"] / 2]))
                extra.update(clear=h, wall_h=h)
            extra["cube_xy"] = cube_xy
        q = np.zeros(len(self.names))
        q[self.idx[arm]["arm"]], q[self.idx[other_arm(arm)]["arm"]] = self.home_q(arm), self.home_q(other_arm(arm))
        q[self._finger_idx] = FINGER_OPEN
        self.robot.set_joint_positions(q)
        self.robot.set_joint_velocities(np.zeros_like(q))
        self.robot.apply_action(ArticulationAction(joint_positions=q))
        for _ in range(240):
            self.world.step(render=False)
        self.render_steps = self._render_until_static()
        return dict(arm=arm, seed=int(seed), **extra)

    def _render_until_static(self, min_steps=4, max_steps=40, calm_needed=3, tol=0.5):
        """Render the settled scene until no camera image changes any more (mean abs RGB change < tol for calm_needed
        renders in a row). The camera outputs can lag the physics by several frames, more with several Isaac processes
        on one GPU: with a fixed 4 render steps the first recorded frame of an episode was sometimes still the previous
        episode's last one. Returns the render steps taken."""
        prev, calm = None, 0
        for k in range(1, max_steps + 1):
            self.world.step(render=True)
            if k < min_steps:
                continue
            cur = {n: np.asarray(c.get_rgba())[..., :3].astype(np.int16) for n, c in self.cams.items()}
            same = prev is not None and all(cur[n].shape == prev[n].shape and cur[n].size and
                                            np.abs(cur[n] - prev[n]).mean() < tol for n in cur)
            calm = calm + 1 if same else 0
            if calm >= calm_needed:
                return k
            prev = cur
        print(f"WARNING: camera images still changing after {max_steps} render steps", flush=True)
        return max_steps

    def target(self, arm, work8, rail=0.0):
        """Full action vector: `work8` (7 joints + gripper) for the working arm, the other one held at its home (idle8)."""
        idle = self.idle8(other_arm(arm))
        v = np.concatenate([work8, idle] if arm == "left" else [idle, work8])
        return np.append(v, rail).astype(np.float32) if self.with_rail else v.astype(np.float32)

    # ---------- observe / act
    def state(self):
        q = np.asarray(self.robot.get_joint_positions())
        out = np.empty(self.state_dim, np.float32)
        out[STATE_ARM] = q[self._arm_idx]
        out[STATE_GRIP] = np.clip(1.0 - q[self._finger_idx].mean(axis=1) / FINGER_OPEN, 0, 1)
        if self.with_rail:
            out[16] = q[self.slider]
        return out

    def images(self):
        """RGB (uint8) and planar depth (float32 metres, 0 = no reading) of every camera, cropped to the rig resolution."""
        rgb, dep = {}, {}
        for n, c in self.cams.items():
            win = self._crop[n]
            rgb[n] = np.asarray(c.get_rgba())[win][..., :3].astype(np.uint8, order="C")
            d = np.asarray(c.get_current_frame()["distance_to_image_plane"]).squeeze()[win].astype(np.float32)
            dr = self._depth_range.get(n)
            # outside the sensor's usable range (NaN / inf always are) = no reading -> 0 (the dataset's invalid value)
            d[~((d >= dr[0]) & (d <= dr[1])) if dr else ~np.isfinite(d)] = 0.0
            dep[n] = d
        return rgb, dep

    def step(self, target):
        t = np.asarray(target, float)
        full = np.array(self.robot.get_joint_positions())
        full[self._arm_idx] = t[STATE_ARM]
        full[self._finger_idx] = (FINGER_OPEN * (1.0 - np.clip(t[STATE_GRIP], 0, 1)))[:, None]
        full[self.slider] = t[16] if self.with_rail and len(t) > 16 else 0.0
        self.robot.apply_action(ArticulationAction(joint_positions=full))
        for k in range(self.substeps):
            self.world.step(render=(k == self.substeps - 1))

    @staticmethod
    def _place_cube(cube, xy, z):
        cube.set_world_pose(position=np.array([*xy, z]), orientation=np.array([1.0, 0, 0, 0]))
        cube.set_linear_velocity(np.zeros(3))
        cube.set_angular_velocity(np.zeros(3))

    def cube_pos(self):
        return np.asarray(self.cube.get_world_pose()[0])

    def drawer_open(self):
        """Task-drawer travel in metres (0 = shut, 0.40 = fully out)."""
        return float(np.asarray(self.cabinet.get_joint_positions())[self.drawer])

    def success(self):
        if self.scenario in DRAWER_SCENARIOS:
            return self.drawer_open() >= DRAWER_SUCCESS_M
        return self._in_bowl(self.cube_pos())

    def _in_bowl(self, p):
        return bool((np.abs(p[:2] - self.bowl_xy) < BOWL_SUCCESS_M).all() and p[2] < self.table_z + BOWL_SUCCESS_M)

    def outcome(self):
        """What to log at the end of an episode (besides success)."""
        if self.scenario in DRAWER_SCENARIOS:
            return dict(drawer_open_m=round(self.drawer_open(), 3))
        if self.scenario == "pick_largest":                        # which cubes ended in the bowl (2 = the largest)
            return dict(cube_final=[round(float(v), 3) for v in self.cube_pos()],
                        in_bowl=[i for i, c in enumerate(self.cubes) if self._in_bowl(np.asarray(c.get_world_pose()[0]))])
        return dict(cube_final=[round(float(v), 3) for v in self.cube_pos()])

    def dump_camera_json(self, root, square):
        os.makedirs(root, exist_ok=True)
        meta = dict(scenario=self.scenario, task=self.task, table_z=self.table_z, layout={**self.layout, "table_x": self.table_x},
                    variant=self.variant, condition=self.condition, with_rail=self.with_rail, fps=self.fps, rig=self.cfg,
                    intrinsics=self.camera_info(square),
                    state_action_layout="[left q1..q7, left gripper, right q1..q7, right gripper" + (", rail]" if self.with_rail else "]"))
        with open(os.path.join(root, "cameras.json"), "w") as fh:
            json.dump(meta, fh, indent=1)
