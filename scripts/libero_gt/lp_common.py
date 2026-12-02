"""Shared helpers for the LIBERO-Pro ground-truth table.

Coordinate convention used everywhere in this folder:
    u = horizontal = x = column,  v = vertical = y = row,
    continuous pixel coordinates with pixel centres at (i + 0.5),
    origin at the top-left corner of the image the model sees.

Image chain (same as FastWAM experiments/libero):
    raw obs  = sim.render(...)            (OpenGL buffer, bottom row first, robosuite IMAGE_CONVENTION="opengl")
    rot      = raw[::-1, ::-1]            (get_libero_image, "rotate 180 degrees")
    model    = bilinear resize rot to 224x224   (_center_crop_resize; square -> no crop)
The 2-camera model input is [agentview | wrist] = 224 x 448, so agentview pixels keep their (u, v).
"""
import json
import os
import re

import numpy as np
from PIL import Image

RENDER_RES = 256          # FastWAM LIBERO_ENV_RESOLUTION
MODEL_RES = 224           # configs/data/libero_2cam.yaml, shape [3, 224, 224] per camera
NUM_STEPS_WAIT = 30       # configs/sim_libero.yaml EVALUATION.num_steps_wait
ENV_SEED = 42             # configs/train.yaml seed (get_libero_env(task, 256, cfg.get("seed")))
DUMMY_ACTION = [0, 0, 0, 0, 0, 0, -1]
CAMERA = "agentview"

WAM_ROOT = os.environ.get("WAM_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


# ----------------------------------------------------------------------------- image chain
def fastwam_center_crop_resize(image, width=MODEL_RES, height=MODEL_RES):
    """Copy of FastWAM eval_libero_single._center_crop_resize."""
    pil_image = Image.fromarray(image)
    src_w, src_h = pil_image.size
    scale = max(width / src_w, height / src_h)
    resized = pil_image.resize((round(src_w * scale), round(src_h * scale)), resample=Image.BILINEAR)
    rw, rh = resized.size
    left = max((rw - width) // 2, 0)
    top = max((rh - height) // 2, 0)
    return np.asarray(resized.crop((left, top, left + width, top + height)), dtype=np.uint8)


def raw_to_model_image(raw):
    """raw obs image (H, W, 3) -> image the model sees (224, 224, 3)."""
    return fastwam_center_crop_resize(np.ascontiguousarray(raw[::-1, ::-1]))


def raw_to_model_labels(raw_labels):
    """Same geometry as raw_to_model_image for an integer label map (nearest neighbour)."""
    rot = np.ascontiguousarray(raw_labels[::-1, ::-1])
    h, w = rot.shape
    scale = max(MODEL_RES / w, MODEL_RES / h)
    rw, rh = round(w * scale), round(h * scale)
    im = Image.fromarray(rot.astype(np.int32), mode="I").resize((rw, rh), resample=Image.NEAREST)
    left, top = max((rw - MODEL_RES) // 2, 0), max((rh - MODEL_RES) // 2, 0)
    return np.asarray(im.crop((left, top, left + MODEL_RES, top + MODEL_RES)), dtype=np.int32)


# ----------------------------------------------------------------------------- projection
def camera_params(sim, camera=CAMERA, res=RENDER_RES):
    cid = sim.model.camera_name2id(camera)
    return dict(
        pos=sim.data.cam_xpos[cid].copy(),
        rot=sim.data.cam_xmat[cid].reshape(3, 3).copy(),   # columns: camera x (right), y (up), z (backward)
        fovy=float(sim.model.cam_fovy[cid]),
        res=res,
    )


def project_world_to_raw(cam, xyz):
    """World points (N, 3) -> continuous pixel coords in the RAW obs buffer.

    MuJoCo camera looks along -z with +x right and +y up. In the raw buffer row 0 is the BOTTOM
    of the upright picture, so v_raw grows with camera +y. Returns (u_raw, v_raw, depth).
    """
    xyz = np.atleast_2d(np.asarray(xyz, dtype=np.float64))
    pc = (xyz - cam["pos"]) @ cam["rot"]          # world -> camera
    depth = -pc[:, 2]
    f = 0.5 * cam["res"] / np.tan(np.deg2rad(cam["fovy"]) / 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        u_raw = cam["res"] / 2.0 + f * pc[:, 0] / depth
        v_raw = cam["res"] / 2.0 + f * pc[:, 1] / depth
    return u_raw, v_raw, depth


def raw_to_model_uv(u_raw, v_raw, res=RENDER_RES):
    """Continuous coords in the raw buffer -> continuous coords in the 224 model image."""
    u_rot, v_rot = res - np.asarray(u_raw), res - np.asarray(v_raw)   # [::-1, ::-1]
    s = MODEL_RES / res                                               # square resize, no crop offset
    return u_rot * s, v_rot * s


def project_world_to_model(cam, xyz):
    """World points -> (u, v, depth, in_frame) in the model image. Nothing is clamped."""
    u_raw, v_raw, depth = project_world_to_raw(cam, xyz)
    u, v = raw_to_model_uv(u_raw, v_raw, cam["res"])
    in_frame = (depth > 0) & (u >= 0) & (u < MODEL_RES) & (v >= 0) & (v < MODEL_RES)
    return u, v, depth, in_frame


# ----------------------------------------------------------------------------- environment
def make_env(bddl_path, res=RENDER_RES):
    from libero.libero.envs import OffScreenRenderEnv

    return OffScreenRenderEnv(bddl_file_name=str(bddl_path), camera_heights=res, camera_widths=res)


def restore(env, init_state, env_seed=ENV_SEED, num_steps_wait=NUM_STEPS_WAIT):
    """Same order as FastWAM: get_libero_env -> env.seed; _run_episode -> reset, set_init_state, wait."""
    env.seed(env_seed)
    env.reset()
    obs = env.set_init_state(init_state)      # obs returned by reset() must not be used
    for _ in range(num_steps_wait):
        obs, _, _, _ = env.step(DUMMY_ACTION)
    return obs


def load_init_states(path):
    import torch

    return np.asarray(torch.load(path, weights_only=False))


# ----------------------------------------------------------------------------- BDDL
def parse_bddl(path):
    """Language, goal predicates and obj_of_interest read with LIBERO's own parser."""
    import libero.libero.envs.bddl_utils as BDDLUtils

    p = BDDLUtils.robosuite_parse_problem(str(path))
    text = open(path).read()
    m = re.search(r"\(:language\s*(.*?)\)", text, flags=re.S)
    return dict(
        language=m.group(1).strip() if m else p["language_instruction"],
        goal=[list(g) for g in p["goal_state"]],
        obj_of_interest=list(p["obj_of_interest"]),
    )


STATE_PREDICATES = {"open", "close", "turnon", "turnoff"}


def goal_roles(goal):
    """Split goal predicates into moved objects, destinations and articulated-state targets."""
    moved, dest, state = [], [], []
    for g in goal:
        name = g[0].lower()
        if name in STATE_PREDICATES:
            state.append((name, g[1]))
        elif len(g) == 3:
            moved.append(g[1])
            dest.append(g[2])
    return moved, dest, state


def goal_to_str(goal):
    return "(And " + " ".join("(" + " ".join(g) + ")" for g in goal) + ")"


# ----------------------------------------------------------------------------- scene queries
def entity_positions(env):
    """World xyz of every object / fixture body and of every region site (after sim.forward)."""
    e, sim = env.env, env.env.sim
    out = {}
    for name, bid in e.obj_body_id.items():
        kind = "object" if name in e.objects_dict else "fixture"
        out[name] = dict(kind=kind, xyz=sim.data.body_xpos[bid].copy())
    for name in e.object_sites_dict:
        try:
            sid = sim.model.site_name2id(name)
        except Exception:
            continue
        out[name] = dict(kind="region", xyz=sim.data.site_xpos[sid].copy(),
                         half_size=np.asarray(sim.model.site_size[sid]).copy())
    return out


def reach_points(env):
    """Points the gripper actually touches on articulated fixtures (the region centre is inside the fixture).

    <fixture>_<level>_handle : centre of the handle bar of a drawer = the collision geom of the drawer body that is
                               farthest from the drawer region along the slide-joint axis.
    <fixture>_knob           : centre of the geoms of the stove button body.
    Returns {name: dict(kind, xyz, of=<region or fixture this point stands for>)}.
    """
    e, sim = env.env, env.env.sim
    m, out = sim.model, {}
    for j in range(m.njnt):
        jn = m.joint_id2name(j) or ""
        bid = int(m.jnt_bodyid[j])
        if int(m.jnt_type[j]) == 2 and jn.endswith("_level"):          # drawer slide joint
            region = jn[:-len("_level")] + "_region"
            try:
                c = sim.data.site_xpos[m.site_name2id(region)]
            except Exception:
                continue
            ax = sim.data.xaxis[j]
            gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid and m.geom_group[g] == 0]
            g = max(gs, key=lambda g: abs((sim.data.geom_xpos[g] - c) @ ax))
            out[jn[:-len("_level")] + "_handle"] = dict(kind="handle", xyz=sim.data.geom_xpos[g].copy(), of=region,
                                                        geom=m.geom_id2name(g), body_id=bid)
        elif int(m.jnt_type[j]) == 3 and jn.endswith("_button"):      # stove knob (hinge)
            fixture = jn[:-len("_button")]
            gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid]
            if fixture in e.obj_body_id and gs:
                out[fixture + "_knob"] = dict(kind="knob", xyz=sim.data.geom_xpos[gs].mean(0), of=fixture, body_id=bid)
    return out


def apply_target_points(objs):
    """Rule for the point used in reach judging (in place).

    object / fixture : centre of the VISIBLE mask (the body origin can be at the base of the object or off the
                       mask, e.g. wine bottle, chocolate pudding); the origin projection is kept in origin_uv.
    handle / knob / region : the projected point itself.
    """
    for o in objs.values():
        o["origin_uv"] = list(o["uv"])
        if o["kind"] in ("object", "fixture") and o.get("mask_centroid_uv"):
            o["uv"], o["point_rule"], o["in_frame"] = list(o["mask_centroid_uv"]), "mask_centroid", True
        else:
            o["point_rule"] = "projected_point" if o["kind"] in ("handle", "knob", "region") else "origin_not_visible"
    return objs


def scene_points(env):
    """All judging points of the current sim state: {name: dict(kind, uv, origin_uv, in_frame, ...)}."""
    sim = env.env.sim
    cam = camera_params(sim)
    labels_raw, names = segmentation_labels(env)
    labels = raw_to_model_labels(labels_raw)
    objs = {}
    for name, e in reach_points(env).items():
        u, v, depth, inf = project_world_to_model(cam, e["xyz"])
        objs[name] = dict(kind=e["kind"], xyz=e["xyz"], uv=[float(u[0]), float(v[0])], in_frame=bool(inf[0]), of=e["of"])
    for name, e in entity_positions(env).items():
        u, v, depth, inf = project_world_to_model(cam, e["xyz"])
        o = dict(kind=e["kind"], xyz=e["xyz"], uv=[float(u[0]), float(v[0])], in_frame=bool(inf[0]))
        if e["kind"] != "region":
            o.update(mask_stats(labels, names.index(name)))
        objs[name] = o
    return apply_target_points(objs)


def hand_query_points(env, n=8, erode=2, camera=CAMERA, res=RENDER_RES):
    """Fixed rule for point-tracker queries: n visible pixels on the gripper HAND body (not the fingers, which get
    occluded; not the EEF site, which projects onto background), at least `erode` px inside the mask, chosen by
    farthest-point sampling started at the pixel closest to the mask centroid (deterministic).

    Returns dict(uv (n,2) model coords, world (n,3), body_ids (n,), local (n,3) body-frame coords).
    """
    import mujoco

    sim = env.env.sim
    m = sim.model
    cam = camera_params(sim, camera, res)
    seg = sim.render(camera_name=camera, width=res, height=res, segmentation=True)
    _, d = sim.render(camera_name=camera, width=res, height=res, depth=True)
    ext = m.stat.extent
    near, far = m.vis.map.znear * ext, m.vis.map.zfar * ext
    depth = near / (1.0 - d * (1.0 - near / far))
    geom = np.where(seg[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 1], -1)
    gb = np.asarray(m.geom_bodyid)
    names = [m.body_id2name(b) or "" for b in range(m.nbody)]
    is_hand = np.array([nm.startswith("gripper0") and "finger" not in nm for nm in names])
    mask = (geom >= 0) & is_hand[gb[np.clip(geom, 0, None)]]
    er = mask.copy()
    for dy in range(-erode, erode + 1):
        for dx in range(-erode, erode + 1):
            er &= np.roll(np.roll(mask, dy, 0), dx, 1)
    rows, cols = np.nonzero(er if er.sum() >= n else mask)
    if len(rows) == 0:
        return None
    pts = np.stack([cols, rows], 1).astype(np.float64)
    idx = [int(np.linalg.norm(pts - pts.mean(0), axis=1).argmin())]
    dist = np.linalg.norm(pts - pts[idx[0]], axis=1)
    while len(idx) < min(n, len(pts)):
        idx.append(int(dist.argmax()))
        dist = np.minimum(dist, np.linalg.norm(pts - pts[idx[-1]], axis=1))
    rows, cols = rows[idx], cols[idx]
    f = 0.5 * res / np.tan(np.deg2rad(cam["fovy"]) / 2.0)
    z = depth[rows, cols]
    pc = np.stack([(cols + 0.5 - res / 2) / f * z, (rows + 0.5 - res / 2) / f * z, -z], -1)
    world = cam["pos"] + pc @ cam["rot"].T
    bids = gb[geom[rows, cols]]
    R = sim.data.body_xmat[bids].reshape(-1, 3, 3)
    local = np.einsum("nji,nj->ni", R, world - sim.data.body_xpos[bids])
    u, v = raw_to_model_uv(cols + 0.5, rows + 0.5, res)
    return dict(uv=np.stack([u, v], 1), world=world, body_ids=bids, local=local,
                bodies=[names[b] for b in bids])


def similarity_transform(src, dst):
    """Least-squares 2D similarity (scale, rotation, translation) mapping src (N,2) -> dst (N,2). Returns f(p)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if len(src) == 1:
        t = dst[0] - src[0]
        return lambda p: np.asarray(p, float) + t
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    den = (a ** 2).sum()
    c = (a * b).sum() / den
    s = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / den
    M = np.array([[c, -s], [s, c]])
    return lambda p: (np.asarray(p, float) - ms) @ M.T + md


def body_at_uv(env, u_raw, v_raw, camera=CAMERA, res=RENDER_RES):
    """Id of the body that owns the pixel (raw buffer coords), -1 for background."""
    import mujoco

    sim = env.env.sim
    seg = sim.render(camera_name=camera, width=res, height=res, segmentation=True)
    r, c = int(np.clip(v_raw, 0, res - 1)), int(np.clip(u_raw, 0, res - 1))
    if seg[r, c, 0] != int(mujoco.mjtObj.mjOBJ_GEOM) or seg[r, c, 1] < 0:
        return -1
    return int(sim.model.geom_bodyid[seg[r, c, 1]])


def region_parent(env, region_name):
    """Object / fixture that a region site belongs to (e.g. basket_1_contain_region -> basket_1)."""
    best = None
    for name in env.env.obj_body_id:
        if region_name.startswith(name + "_") and (best is None or len(name) > len(best)):
            best = name
    return best


def segmentation_labels(env, camera=CAMERA, res=RENDER_RES):
    """Per-pixel owner in the RAW buffer: index into `names` (objects / fixtures / 'robot'), -1 otherwise."""
    import mujoco

    e, sim = env.env, env.env.sim
    seg = sim.render(camera_name=camera, width=res, height=res, segmentation=True)
    objtype, objid = seg[..., 0], seg[..., 1]
    names = list(e.obj_body_id.keys()) + ["robot"]
    root_of = {bid: i for i, bid in enumerate(e.obj_body_id.values())}
    nbody = sim.model.nbody
    body_label = np.full(nbody, -1, dtype=np.int32)
    for b in range(nbody):
        cur, guard = b, 0
        while cur > 0 and guard < 100:
            if cur in root_of:
                body_label[b] = root_of[cur]
                break
            cur, guard = int(sim.model.body_parentid[cur]), guard + 1
        if body_label[b] < 0:
            bname = sim.model.body_id2name(b) or ""
            if bname.startswith(("robot0", "gripper0")):
                body_label[b] = len(names) - 1
    geom_body = np.asarray(sim.model.geom_bodyid)
    labels = np.full(objid.shape, -1, dtype=np.int32)
    ok = (objtype == int(mujoco.mjtObj.mjOBJ_GEOM)) & (objid >= 0)
    labels[ok] = body_label[geom_body[objid[ok]]]
    return labels, names


def mask_stats(labels_model, idx):
    m = labels_model == idx
    n = int(m.sum())
    if n == 0:
        return dict(visible_px=0, bbox_uv=None, mask_centroid_uv=None)
    rows, cols = np.nonzero(m)
    return dict(
        visible_px=n,
        bbox_uv=[float(cols.min()), float(rows.min()), float(cols.max() + 1), float(rows.max() + 1)],
        mask_centroid_uv=[float(cols.mean() + 0.5), float(rows.mean() + 0.5)],
    )


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [jsonable(v) for v in x.tolist()]
    if isinstance(x, (np.floating, float)):
        return round(float(x), 5)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def dumps(x):
    return json.dumps(jsonable(x), ensure_ascii=False)
