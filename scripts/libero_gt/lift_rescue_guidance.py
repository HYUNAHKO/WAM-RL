"""Development L: the original J prefix and a query-logit correction only during a real lift."""

import numpy as np

from action_video_guidance import make_j_request, run_j
from query_attention_search import finite_candidates, objective_parameters, spatial_basis


def make_l_request(request, env, data, names, step, plate_uv, stove_uv):
    return make_j_request(request, env, data, names, step, plate_uv, stove_uv)


def run_l(request, conn, env, data, names, step, first_probe=False):
    idx = names.index("plate_1")
    height = data["obj_pos"][-1][idx][2] - data["obj_pos"][0][idx][2]
    if height < 0.03 or not (data["left_contact"][-1] or data["right_contact"][-1]):
        return run_j(request, conn, first_probe)
    sim = env.env.sim
    table = sim.model.geom_name2id("table_collision")
    geoms = {sim.model.geom_name2id(n) for n in env.env.objects_dict["plate_1"].contact_geoms}
    for c in sim.data.contact[: sim.data.ncon]:
        if (c.geom1 == table and c.geom2 in geoms) or (c.geom2 == table and c.geom1 in geoms):
            return run_j(request, conn, first_probe)
    if first_probe:
        run_j(request, conn, True)
    info, masks = finite_candidates(request, env, data, names, step)
    basis = spatial_basis(env, data, names, info)
    physical = objective_parameters(data, names, info)
    conn.send(
        dict(
            request,
            action_video_bank={"anchor": masks["anchor"]},
            action_video_audit=True,
            attention_optimization=dict(basis=basis, physical=physical, rounds=3),
        )
    )
    reply = conn.recv()
    if "error" in reply:
        raise RuntimeError(reply["error"])
    choices = reply.pop("action_bank")
    reference = reply["action"]
    if not all(np.array_equal(choices[k]["action"], reference) for k in ("anchor", "gradient_anchor")):
        raise ValueError("Native J anchor mismatch in the lift rescue.")
    candidate = choices["gradient_optimized"]["action"]
    audit = reply["action_video_audit"]["optimization"]
    before = int((reference[:10, -1] > 0).sum())
    after = int((candidate[:10, -1] > 0).sum())
    accept = audit["objective_before"] - audit["objective_after"] > 0.002 and (
        not physical["desired_closing"] or after >= min(before, 9)
    )
    if accept:
        reply["action"] = candidate
    reply["guidance"].update(
        arm="L",
        rescue_gate=True,
        optimized=accept,
        attention_optimization=audit,
        current_height_m=float(height),
        physical_objective=physical,
        native_anchor_all_32_equal=True,
        original_first10_close=before,
        optimized_first10_close=after,
        video_sha256=reply["video_latents_sha256"],
    )
    return reply
