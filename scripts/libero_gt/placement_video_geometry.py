"""Resolve the current manipulated instance and destination directly from a placement BDDL goal."""

import numpy as np


def spatial_condition(env, task, rgb, acquired, policy):
    from lp_common import camera_params, project_world_to_model, raw_to_model_labels, segmentation_labels
    from video_trajectory_noise import current_gripper_mask, make_trajectory_spec

    goals = task["goal"]
    if len(goals) != 1 or len(goals[0]) != 3 or goals[0][0].lower() not in ("in", "on"):
        raise ValueError("Regional video control requires one directed BDDL In/On placement predicate.")
    _, target, destination = goals[0]
    e = env.env
    if target not in e.objects_dict:
        raise ValueError(f"Cannot resolve movable target {target}.")
    sim = e.sim
    if destination in e.obj_body_id:
        destination_xyz = sim.data.body_xpos[e.obj_body_id[destination]]
        destination_type = "body"
    else:
        try:
            site = sim.model.site_name2id(destination)
        except (ValueError, KeyError) as exc:
            raise ValueError(f"Cannot resolve BDDL destination {destination}.") from exc
        if site < 0:
            raise ValueError(f"Cannot resolve BDDL destination {destination}.")
        destination_xyz = sim.data.site_xpos[site]
        destination_type = "site"
    labels, owners = segmentation_labels(env)
    obj = raw_to_model_labels(labels) == owners.index(target)
    hand = current_gripper_mask(env)
    camera = camera_params(sim)
    def project(xyz):
        u,v,_,valid = project_world_to_model(camera, xyz)
        return [float(u[0]),float(v[0])] if valid[0] else None
    # Use the actual success site on the fixture rather than the fixture's body origin.
    target_uv = project(sim.data.body_xpos[e.obj_body_id[target]])
    goal_uv = project(destination_xyz)
    if policy == "FT":
        spec = make_trajectory_spec(obj, hand, target_uv, goal_uv, acquired)
    elif policy in ("TSA", "TSA0"):
        from video_temporal_attention import make_temporal_spec
        # Competing identities previously confused in observed development trials.
        # Tasks outside these known pairs use only the positive instance correspondences.
        contrasts = {"cream_cheese_1": "alphabet_soup_1", "alphabet_soup_1": "cream_cheese_1",
                     "plate_1": "akita_black_bowl_1", "akita_black_bowl_1": "plate_1"}
        competitor = contrasts.get(target)
        other = (raw_to_model_labels(labels) == owners.index(competitor)
                 if competitor in owners else np.zeros_like(obj))
        spec = make_temporal_spec(obj, hand, other, target_uv, goal_uv, acquired, 2 if policy == "TSA" else 0)
        spec["distractor_id"] = competitor if competitor in owners else None
    elif policy == "PPROI":
        spec = dict(profile="object_motion", target_mask=obj, target_uv=target_uv, input_rgb=rgb)
    elif policy in ("BPP", "BBASE"):
        spec = dict(profile="paper_i2v" if policy=="BPP" else "identity")
    else:
        raise ValueError(f"Unknown spatial video policy {policy}.")
    provenance = dict(bddl_target_id=target,bddl_destination_id=destination,destination_type=destination_type,
                      target_pixels=int(obj.sum()),hand_pixels=int(hand.sum()),target_uv=target_uv,
                      destination_uv=goal_uv,acquired=bool(acquired),language=task["language"])
    spec["placement_geometry"] = provenance
    request = {"video_refinement":spec}
    if policy in ("BPP","BBASE"):
        request["base_video_bridge"] = dict(target_mask=obj,hand_mask=hand,zero=False)
    return request, provenance
