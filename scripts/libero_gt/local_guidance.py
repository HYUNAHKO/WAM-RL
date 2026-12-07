"""Spatial-only video cross-attention and a prediction-based plate tracker for LIBERO IDM."""
import time

import numpy as np


def cell(uv):
    if uv is None:
        return None
    u, v = uv
    if not np.isfinite([u, v]).all() or not (0 <= u < 224 and 0 <= v < 224):
        return None
    return [int(v // 32), int(u // 32)]


def motion_centers(tracking, current, minimum_px=0.):
    """Keep the current cell for a slot whose tracked median moves less than minimum_px."""
    minimum_px=float(minimum_px)
    if not np.isfinite(minimum_px) or minimum_px<0:
        raise ValueError("The minimum predicted plate motion must be a finite nonnegative pixel distance.")
    raw=tracking["centers"]
    if cell(current) is None or minimum_px==0:
        return list(raw)
    return [candidate if cell(candidate) is not None and np.linalg.norm(np.asarray(candidate)-current)>=minimum_px
            else current for candidate in raw]


def make_local_bias(terms, token_indices, context_size, latent_frames, grid_h, grid_w, device):
    """Bias only each word's keys in its corresponding time and 3x3 agentview neighborhood."""
    import torch

    if (latent_frames, grid_h, grid_w) != (3, 7, 14):
        raise ValueError(f"Expected the two-view LIBERO 3x7x14 token grid; got {latent_frames, grid_h, grid_w}")
    bias = torch.zeros(latent_frames, grid_h, grid_w, context_size, device=device)
    for term in terms:
        indices = token_indices[term["word"]]
        if "field" in term:
            field = torch.as_tensor(term["field"], device=device, dtype=bias.dtype)
            if not indices or field.shape != bias.shape[:3] or not torch.isfinite(field).all():
                raise ValueError("Each text term requires finite time-aligned biases for its own token positions.")
            for index in indices:
                bias[..., index] += field
            continue
        if not indices or len(term["centers"]) != latent_frames:
            raise ValueError("Missing text positions or per-latent centers.")
        for t, center in enumerate(term["centers"]):
            rc = cell(center)
            if rc is None:
                continue
            row, col = rc
            for index in indices:
                bias[t, max(row-1,0):min(row+2,7), max(col-1,0):min(col+2,7), index] += 3.0
    return bias.flatten(0, 2)


def _still_tracking(center, reason):
    return dict(centers=[center] * 3, frame_uv=[center] * 9, accepted=[False] * 9,
                frame_reason=[reason] * 9, retained_points=[0] * 9, inlier_fraction=[0.] * 9,
                color_agreement=[0.] * 9, frame_displacement_px=[0.] * 9,
                changed_slots=[False] * 3, fallback=True)


def track_plate(reference_rgb, plate_mask, initial_uv, predicted):
    """Track only points seeded on the currently segmented plate in a generated nine-frame preview.

    Per-frame observations are never taken from future simulator states. Each
    failed future bin uses the current physical center. No points are re-seeded
    on a gripper or on generated background.
    """
    import cv2

    ref = np.ascontiguousarray(reference_rgb[:, :224], dtype=np.uint8)
    mask = np.asarray(plate_mask, dtype=bool)
    future = np.asarray(predicted)[:, :, :224]
    if ref.shape != (224,224,3) or mask.shape != ref.shape[:2] or future.shape != (9,224,224,3):
        raise ValueError("Tracking requires aligned agentview RGB, a 224x224 mask, and 9 generated RGB frames.")
    if cell(initial_uv) is None or mask.sum() < 30:
        return _still_tracking(initial_uv, "target offscreen or fewer than 30 current plate pixels")

    # Shi-Tomasi corners on visible initial plate geometry only. Current mask is
    # eroded to avoid seeding neighboring objects on the segmentation boundary.
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3,3),np.uint8))
    gray = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
    features = cv2.goodFeaturesToTrack(gray, maxCorners=80, qualityLevel=.004, minDistance=2,
                                       blockSize=3, mask=inner)
    if features is None or len(features) < 6:
        return _still_tracking(initial_uv, "too few features on the visible plate")
    seeds = features[:,0,:].copy()
    origin = np.asarray(initial_uv, np.float32)
    yy, xx = np.where(inner)
    plate_pixels = np.stack([xx,yy],axis=1).astype(np.float32)
    valid_initial = np.ones(len(seeds),bool)
    last_points = seeds.copy()
    last_gray = gray
    # Deliberately use normalized robust appearance under both large and small
    # physical masks. Minimum spread excludes tracks concentrated on a tiny occluder.
    trace = _still_tracking(initial_uv, "initial physical anchor")
    trace["accepted"][0] = True
    trace["retained_points"][0] = len(seeds)
    trace["inlier_fraction"][0] = 1.
    trace["color_agreement"][0] = 1.
    flow_cfg = dict(winSize=(15,15), maxLevel=2,
                    criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.02))
    for f in range(1,9):
        next_gray = cv2.cvtColor(np.ascontiguousarray(future[f]), cv2.COLOR_RGB2GRAY)
        ids = np.flatnonzero(valid_initial)
        if len(ids) < 6:
            trace["frame_reason"][f:] = ["lost initial plate features"] * (9-f)
            break
        source = np.ascontiguousarray(last_points[ids,None,:],dtype=np.float32)
        target, ok, _ = cv2.calcOpticalFlowPyrLK(last_gray,next_gray,source,None,**flow_cfg)
        back, back_ok, _ = cv2.calcOpticalFlowPyrLK(next_gray,last_gray,target,None,**flow_cfg)
        target = target[:,0,:]
        keep = (ok[:,0] > 0) & (back_ok[:,0] > 0) & (np.linalg.norm(back[:,0,:]-source[:,0,:],axis=1) <= 1.25)
        keep &= np.isfinite(target).all(1) & (target>=0).all(1) & (target<=223).all(1)
        ids, target = ids[keep], target[keep]
        valid_initial[:] = False
        valid_initial[ids] = True
        last_points[ids] = target
        last_gray = next_gray
        if len(ids) < 6:
            trace["frame_reason"][f] = "forward/backward flow rejected plate features"
            continue
        transform, consensus = cv2.estimateAffinePartial2D(seeds[ids],target,method=cv2.RANSAC,
                                 ransacReprojThreshold=2.,maxIters=350,confidence=.99,refineIters=8)
        if transform is None or consensus is None:
            trace["frame_reason"][f] = "no consistent plate transform"
            continue
        inliers = consensus[:,0].astype(bool)
        n = int(inliers.sum())
        trace["retained_points"][f] = n
        trace["inlier_fraction"][f] = n/len(seeds)
        if n < 6 or n/len(seeds) < .4 or np.ptp(seeds[ids][inliers],axis=0).min() < 4:
            trace["frame_reason"][f] = "insufficient consensus across initial plate surface"
            continue
        scale = np.linalg.norm(transform[:,0])
        candidate = transform[:,:2] @ origin + transform[:,2]
        if not .65 <= scale <= 1.5 or cell(candidate) is None:
            trace["frame_reason"][f] = "implausible scale or hidden predicted center"
            continue
        # Verify appearance on the original plate support after warping. An
        # advancing gripper cannot become the tracked object by moving past it.
        to = np.rint(plate_pixels @ transform[:,:2].T + transform[:,2]).astype(int)
        visible = ((to>=0) & (to<=223)).all(1)
        if visible.mean() < .8:
            trace["frame_reason"][f] = "predicted plate left the image"
            continue
        dx, dy = to[visible].T
        colors = abs(future[f,dy,dx].astype(float)-ref[yy[visible],xx[visible]].astype(float)).mean(1)
        agreement = float(np.mean(colors <= 32.))
        trace["color_agreement"][f] = agreement
        if agreement < .58:
            trace["frame_reason"][f] = "warped current plate appearance did not match prediction"
            continue
        trace["accepted"][f] = True
        trace["frame_reason"][f] = "plate feature and color consensus"
        trace["frame_uv"][f] = candidate.tolist()
        trace["frame_displacement_px"][f] = float(np.linalg.norm(candidate-origin))

    # Nine decoded frames correspond to latent bins [0], [1..4], [5..8].
    # At least 3 of 4 frames must pass independent geometry/appearance checks.
    for slot, indices in enumerate((range(1,5),range(5,9)),start=1):
        reliable = [trace["frame_uv"][i] for i in indices if trace["accepted"][i]]
        if len(reliable) >= 3:
            trace["centers"][slot] = np.median(reliable,axis=0).tolist()
    trace["changed_slots"] = [cell(p) != cell(initial_uv) for p in trace["centers"]]
    trace["fallback"] = any(sum(trace["accepted"][f] for f in ids)<3 for ids in (range(1,5),range(5,9)))
    return trace


def guided_inference(req, predict):
    """Run one static IDM plan or a paired preview and motion-adjusted IDM plan."""
    spec = req["local_guidance"]
    arm = spec["arm"]
    if arm == "adaptive":
        from adaptive_plate_guidance import adaptive_inference

        return adaptive_inference(req, predict)
    if arm not in ("A", "B", "C") or req["mode"] != "idm" or req.get("cfg",1.) != 1. or req.get("inject"):
        raise ValueError("Local plate/stove guidance requires IDM without a separate CFG or injection.")
    if any(req["text"].lower().split().count(word)!=1 for word in ("plate","stove")):
        raise ValueError("The plate-to-stove task requires exactly one occurrence of each named word.")
    plate = list(map(float,spec["plate_uv"])) if cell(spec.get("plate_uv")) is not None else None
    stove = list(map(float,spec["stove_uv"])) if cell(spec.get("stove_uv")) is not None else None
    if arm != "A" and "stove_uv" not in spec:
        raise ValueError("Dual-target guidance requires the current stove cook-region projection.")
    terms = [dict(word="plate", centers=[plate]*3)]
    if arm != "A":
        terms.append(dict(word="stove", centers=[stove]*3))
    start = time.perf_counter()
    first = dict(req, inject={"terms":terms}, want_video=arm=="C" or req.get("want_video",False))
    rep = predict(first)
    pilot_seconds = time.perf_counter()-start
    info = dict(arm=arm, plate_uv=plate, stove_uv=stove, plate_centers=[plate]*3,
                plate_cells=[cell(plate)]*3, stove_cell=cell(stove), spatial=3., global_amp=0.,
                preview_seconds=pilot_seconds if arm=="C" else 0., model_passes=1, final_reused_preview=False)
    if arm == "C":
        if "plate_mask" not in spec:
            raise ValueError("The motion tracker requires the current aligned segmentation mask.")
        pilot = rep["video"]
        tracking = track_plate(req["rgb"], spec["plate_mask"], plate, pilot)
        minimum_px=float(spec.get("minimum_motion_px",0.))
        centers=motion_centers(tracking,plate,minimum_px)
        info.update(tracking=tracking,plate_centers=centers,plate_cells=[cell(p) for p in centers],
                    minimum_motion_px=minimum_px)
        if any(cell(p)!=cell(plate) for p in centers):
            corrected = [dict(word="plate",centers=centers),terms[1]]
            rep = predict(dict(req,inject={"terms":corrected}, want_video=True))
            info["model_passes"] = 2
            # Measure agreement on the final prediction. The second pass may
            # alter the motion estimated on the pilot. This is diagnostic only.
            final_track = track_plate(req["rgb"], spec["plate_mask"], plate, rep["video"])
        else:
            info["final_reused_preview"] = True
            final_track = tracking
        info["final_plate_tracking"] = final_track
        info["final_slot_cell_match"] = [cell(p)==q for p,q in zip(final_track["centers"],info["plate_cells"])]
        info["final_slot_track_reliable"] = [
            final_track["accepted"][0], sum(final_track["accepted"][1:5]) >= 3, sum(final_track["accepted"][5:9]) >= 3]
        if req.get("want_guidance_preview"):
            rep["guidance_preview"] = pilot
        if not req.get("want_video"):
            rep.pop("video",None)
    info["seconds"] = time.perf_counter()-start
    rep["guidance"] = info
    return rep
