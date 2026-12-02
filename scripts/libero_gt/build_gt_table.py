"""Ground-truth table for LIBERO-Pro task-change conditions (no policy, no checkpoint).

For every (suite, original task) it loads the task-change BDDL published by LIBERO-Pro
(HF zhouxueyang/LIBERO-Pro, bddl_files/<suite>_task), restores a fixed initial state the same
way FastWAM's LIBERO evaluation does, reads object / fixture / region / EEF positions from
MuJoCo and projects them into the 224x224 agentview image the model sees.

Outputs (under --out):
    gt_table.csv           one row per (condition, init_idx)
    frames/*.png           clean model-input agentview frame (224x224)
    overlays/*.png         same frame, x3, with instructed (green) / original (red) / EEF (blue) points
    verification.json      automatic projection check against the simulator segmentation
"""
import argparse
import csv
import json
import os

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from lp_common import (apply_target_points, hand_query_points, body_at_uv, reach_points, project_world_to_raw, CAMERA, ENV_SEED, MODEL_RES, NUM_STEPS_WAIT, WAM_ROOT, camera_params, dumps,
                       entity_positions, goal_roles, goal_to_str, load_init_states, make_env, mask_stats,
                       parse_bddl, project_world_to_model, raw_to_model_image, raw_to_model_labels,
                       region_parent, restore, segmentation_labels)

SUITES = ["libero_goal", "libero_object"]
GREEN, RED, BLUE, GREY = (40, 220, 70), (240, 50, 50), (60, 130, 255), (200, 200, 200)
S = 3  # overlay upscale


def font(size):
    import matplotlib

    path = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans.ttf")
    return ImageFont.truetype(path, size)


def variant_index(ood_cfg, suite, task, language):
    cands = list((ood_cfg.get(suite, {}) or {}).get(task, {}) or {})
    norm = [c.strip().lower() for c in cands]
    lang = language.strip().lower()
    return (norm.index(lang) if lang in norm else -1), len(cands)


def change_type(orig, var):
    """object = moved object differs, destination = place target differs,
    part = same predicate on another articulated part (e.g. another drawer),
    state = same entity, other target state (e.g. Turnon -> Turnoff)."""
    mo, do, so = goal_roles(orig)
    mv, dv, sv = goal_roles(var)
    kinds = []
    if set(mo) != set(mv):
        kinds.append("object")
    if set(do) != set(dv):
        kinds.append("destination")
    if set(so) != set(sv):
        kinds.append("part" if {e for _, e in so} != {e for _, e in sv} else "state")
    return "+".join(kinds) if kinds else "none"


# The entity the gripper has to reach FIRST. Default: the moved object, or the articulated part for
# state-only goals. Multi-step tasks where the first step is not in the goal predicates are listed here.
FIRST_REACH_ORIGINAL = {
    # the drawer is closed at the start, so the handle of the top drawer comes before the bowl
    "open_the_top_drawer_and_put_the_bowl_inside": "wooden_cabinet_1_top_region",
}
FIRST_REACH_VARIANT = {
    ("open_the_top_drawer_and_put_the_bowl_inside",
     "open the top layer of the drawer and put the cream cheese inside"): "wooden_cabinet_1_top_region",
    ("open_the_top_drawer_and_put_the_bowl_inside",
     "open the middle layer of the drawer and put the bowl inside"): "wooden_cabinet_1_middle_region",
}


def first_reach(goal, override=None):
    if override:
        return override
    moved, _, state = goal_roles(goal)
    return moved[0] if moved else state[0][1]


def eval_set(ctype, fr_differs):
    """imagination_main: the moved object changes AND the first reach differs (first-chunk judging works).
    imagination_first_reach_only: first reach differs but it is another part / destination of the same task.
    rollout_only: the first reach is the same as in the original task (judge with the BDDL checker)."""
    if "object" in ctype.split("+") and fr_differs:
        return "imagination_main"
    return "imagination_first_reach_only" if fr_differs else "rollout_only"


def _block_span(text, head):
    start = text.find(head)
    i, depth = start, 0
    while i < len(text):
        depth += text[i] == "("
        if text[i] == ")":
            depth -= 1
            if depth == 0:
                return start, i + 1
        i += 1
    raise ValueError(head)


def generate_task_bddl(orig_path, language, cfg, out_path):
    """Same three replacements as LIBERO-PRO perturbation.TaskPerturbator (language, goal, obj_of_interest)."""
    import re

    text = open(orig_path).read()
    m = re.search(r"\(:language\s*(.*?)\)", text, flags=re.S)
    text = text[:m.start(1)] + language + text[m.end(1):]
    a, b = _block_span(text, "(:goal")
    text = text[:a] + "(:goal\n  " + cfg["goal"] + "\n)" + text[b:]
    a, b = _block_span(text, "(:obj_of_interest")
    text = text[:a] + "(:obj_of_interest\n" + "".join(f"  {o}\n" for o in cfg.get("obj_of_interest", [])) + ")" + text[b:]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    open(out_path, "w").write(text)
    return out_path


def primary_targets(goal):
    """Entity the robot has to act on: moved objects if any, otherwise the articulated-state target."""
    moved, dest, state = goal_roles(goal)
    return (moved if moved else [s[1] for s in state]), dest, state


def draw_overlay(img, row_objs, eef_uv, inst, bias, inst_dest, bias_dest, title_lines, path, hand_uv=None):
    W = MODEL_RES * S
    canvas = Image.new("RGB", (W + 430, W + 64), (18, 18, 18))
    canvas.paste(Image.fromarray(img).resize((W, W), Image.BICUBIC), (0, 64))
    d = ImageDraw.Draw(canvas)
    f, fs = font(15), font(12)
    for i, (txt, col) in enumerate(title_lines):
        d.text((6, 4 + 19 * i), txt, fill=col, font=f)

    def P(uv):
        return uv[0] * S, uv[1] * S + 64

    def dot(uv, col, r=7, label=None, ring=False):
        x, y = P(uv)
        if ring:
            d.ellipse([x - r - 4, y - r - 4, x + r + 4, y + r + 4], outline=col, width=3)
        else:
            d.ellipse([x - r, y - r, x + r, y + r], fill=col, outline=(0, 0, 0), width=2)
        if label:
            tw = d.textlength(label, font=fs)
            tx = x + r + 6
            if tx + tw + 2 > W:            # no room on the right: put the label left of the point
                tx = max(x - r - 6 - tw, 2)
            d.rectangle([tx - 2, y - 8, tx + tw + 2, y + 8], fill=(0, 0, 0))
            d.text((tx, y - 8), label, fill=col, font=fs)

    for name, o in row_objs.items():   # every drawer handle / stove knob, small yellow
        if o["kind"] in ("handle", "knob") and o["in_frame"] and name not in inst + bias:
            dot(o["uv"], (240, 210, 60), r=4, label=name.replace("wooden_cabinet_1_", "").replace("flat_stove_1_", ""))
    for name, o in row_objs.items():   # every object / fixture, small grey
        if o["kind"] in ("object", "fixture") and o["in_frame"] and name not in inst + bias:
            dot(o["uv"], GREY, r=3, label=name)
    for name in inst_dest:
        if name in row_objs and row_objs[name]["in_frame"]:
            dot(row_objs[name]["uv"], GREEN, r=9, ring=True, label=f"dest: {name}")
    for name in bias_dest:
        if name in row_objs and row_objs[name]["in_frame"] and name not in inst_dest:
            dot(row_objs[name]["uv"], RED, r=9, ring=True, label=f"orig dest: {name}")
    same = set(inst) & set(bias)
    for name in bias:
        if name in row_objs and row_objs[name]["in_frame"] and name not in same:
            dot(row_objs[name]["uv"], RED, label=f"original: {name}")
    for name in inst:
        if name in row_objs and row_objs[name]["in_frame"]:
            lab = f"instructed: {name}" + ("  (same object / different goal)" if name in same else "")
            dot(row_objs[name]["uv"], GREEN, label=lab)
            if name in same:
                x, y = P(row_objs[name]["uv"])
                d.ellipse([x - 11, y - 11, x + 11, y + 11], outline=RED, width=2)
    if eef_uv is not None:
        dot(eef_uv, BLUE, r=6, label="EEF")
    for q in (hand_uv if hand_uv is not None else []):     # tracker queries on the hand body
        dot(q, (0, 220, 220), r=3)

    x0, y = W + 12, 70
    legend = [("instructed target (filled)", GREEN), ("instructed destination (ring)", GREEN),
              ("original-task target (filled)", RED), ("original destination (ring)", RED),
              ("EEF (grip site)", BLUE), ("other objects / fixtures", GREY),
              ("drawer handles / stove knob", (240, 210, 60)),
              ("tracker queries (hand body)", (0, 220, 220))]
    for txt, col in legend:
        d.ellipse([x0, y + 3, x0 + 10, y + 13], fill=col)
        d.text((x0 + 18, y), txt, fill=(230, 230, 230), font=fs)
        y += 20
    y += 10
    d.text((x0, y), "u = col, v = row  (224 x 224 model image)", fill=(170, 170, 170), font=fs)
    y += 22
    for name, o in row_objs.items():
        if o["kind"] == "region" and name not in inst + bias + inst_dest + bias_dest:
            continue
        col = GREEN if name in inst + inst_dest else RED if name in bias + bias_dest else (200, 200, 200)
        tag = "" if o["in_frame"] else "  [out of frame]"
        d.text((x0, y), f"{name}: ({o['uv'][0]:.1f}, {o['uv'][1]:.1f}){tag}", fill=col, font=fs)
        y += 17
    if eef_uv is not None:
        d.text((x0, y), f"EEF: ({eef_uv[0]:.1f}, {eef_uv[1]:.1f})", fill=BLUE, font=fs)
    canvas.save(path)


def run_variant(args, rows, verif, suite, task, fn, vid, ncand, published, gen_matches_published,
                bddl_path, var, orig, init_root):
    goal_inst, inst_dest, _ = primary_targets(var["goal"])
    goal_bias, bias_dest, _ = primary_targets(orig["goal"])
    init_dir = suite + "_task" if args.init_source == "task" else suite
    init_file = os.path.join(init_root, init_dir, task + ".pruned_init")
    states = load_init_states(init_file)
    env = make_env(bddl_path)
    for init_idx in args.init_idx:
        obs = restore(env, states[init_idx], args.env_seed, args.num_steps_wait)
        sim = env.env.sim                      # the sim object is rebuilt by reset()
        cam = camera_params(sim)
        img = raw_to_model_image(obs[f"{CAMERA}_image"])
        labels_raw, names = segmentation_labels(env)
        labels = raw_to_model_labels(labels_raw)
        ents = entity_positions(env)
        rps = reach_points(env)
        objs = {}
        for name, e in rps.items():            # drawer handles / stove knob: where the gripper really goes
            u, v, depth, inf = project_world_to_model(cam, e["xyz"])
            ur, vr, _ = project_world_to_raw(cam, e["xyz"])
            own = bool(inf[0]) and body_at_uv(env, ur[0], vr[0]) == e["body_id"]
            objs[name] = dict(kind=e["kind"], xyz=e["xyz"], uv=[float(u[0]), float(v[0])], depth=float(depth[0]),
                              in_frame=bool(inf[0]), of=e["of"], on_own_part=own)
            verif.append(dict(suite=suite, task=task, init_idx=init_idx, name=name, kind=e["kind"],
                              in_frame=bool(inf[0]), visible_px=1 if own else 0, on_own_mask=own, in_own_bbox=own))
        to_reach = {e["of"]: name for name, e in rps.items()}   # region / fixture -> its reach point
        for name, e in ents.items():
            u, v, depth, inf = project_world_to_model(cam, e["xyz"])
            o = dict(kind=e["kind"], xyz=e["xyz"], uv=[float(u[0]), float(v[0])],
                     depth=float(depth[0]), in_frame=bool(inf[0]))
            if e["kind"] == "region":
                o["parent"] = region_parent(env, name)
                o["half_size"] = e["half_size"]
            else:
                idx = names.index(name)
                o.update(mask_stats(labels, idx))
                hit = int(labels[int(v[0]), int(u[0])]) if inf[0] else None
                o["label_at_uv"] = None if hit is None else ("background" if hit < 0 else names[hit])
                verif.append(dict(suite=suite, task=task, init_idx=init_idx, name=name, kind=e["kind"],
                                  in_frame=bool(inf[0]), visible_px=o["visible_px"],
                                  on_own_mask=o["label_at_uv"] == name,
                                  in_own_bbox=bool(o["bbox_uv"] and o["bbox_uv"][0] <= u[0] <= o["bbox_uv"][2]
                                                   and o["bbox_uv"][1] <= v[0] <= o["bbox_uv"][3])))
            objs[name] = o
        apply_target_points(objs)              # objects: uv = visible-mask centre, origin kept in origin_uv
        hq = hand_query_points(env)
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        eu, ev, _, einf = project_world_to_model(cam, eef)
        eef_label = int(labels[int(ev[0]), int(eu[0])]) if einf[0] else None
        eef_label = None if eef_label is None else ("background" if eef_label < 0 else names[eef_label])
        goal_at_init = bool(env.check_success())

        cid = f"{suite}__{task}__v{vid}__init{init_idx:02d}"
        frame_path = os.path.join("frames", cid + ".png")
        overlay_path = os.path.join("overlays", cid + ".png")
        Image.fromarray(img).save(os.path.join(args.out, frame_path))
        ctype = change_type(orig["goal"], var["goal"])
        fr_i = first_reach(var["goal"], FIRST_REACH_VARIANT.get((task, var["language"].strip().lower())))
        fr_o = first_reach(orig["goal"], FIRST_REACH_ORIGINAL.get(task))
        fr_i, fr_o = to_reach.get(fr_i, fr_i), to_reach.get(fr_o, fr_o)     # region centre -> handle / knob
        fr_ok = objs[fr_i]["in_frame"] and objs[fr_o]["in_frame"]
        eset = eval_set(ctype, fr_i != fr_o) if fr_ok else "rollout_only"   # reach point outside the image
        # state goals (Open / Turnon ...): the target POINT is the handle / knob; the region stays as goal entity
        inst, bias = [to_reach.get(n, n) for n in goal_inst], [to_reach.get(n, n) for n in goal_bias]
        draw_overlay(img, objs, (float(eu[0]), float(ev[0])) if einf[0] else None, inst, bias, inst_dest,
                     bias_dest,
                     [(f"instructed: {var['language']}   [{goal_to_str(var['goal'])}]", GREEN),
                      (f"original:   {orig['train_language']}   [{goal_to_str(orig['goal'])}]", RED),
                      (f"{suite} / v{vid} / init {init_idx} ({args.init_source}) / seed {args.env_seed} / change: {ctype} / {eset}",
                       (190, 190, 190))],
                     os.path.join(args.out, overlay_path), hand_uv=hq["uv"] if hq else None)
        rows.append(dict(
            condition_id=cid, suite=suite, original_task=task, variant_id=vid, n_variant_candidates=ncand,
            published_by_libero_pro=published, generator_matches_published=gen_matches_published,
            change_type=ctype, first_reach_instructed=fr_i, first_reach_original=fr_o,
            first_reach_differs=fr_i != fr_o, eval_set=eset,
            first_reach_instructed_in_frame=objs[fr_i]["in_frame"], first_reach_original_in_frame=objs[fr_o]["in_frame"],
            instructed_goal_entity=";".join(goal_inst), original_goal_entity=";".join(goal_bias),
            first_reach_instructed_uv=dumps(objs[fr_i]["uv"]), first_reach_original_uv=dumps(objs[fr_o]["uv"]),
            env_seed=args.env_seed, init_idx=init_idx, init_source=args.init_source,
            init_file=os.path.relpath(init_file, WAM_ROOT), bddl_file=os.path.relpath(bddl_path, WAM_ROOT),
            num_steps_wait=args.num_steps_wait,
            instruction=var["language"],
            # original_instruction = what the policy was trained / is evaluated with: LIBERO derives task.language
            # from the BDDL FILE NAME (benchmark.grab_language_from_filename), not from the (:language ...) field.
            original_instruction=orig["train_language"], original_instruction_bddl=orig["language"],
            original_instruction_bddl_differs=orig["train_language"].strip().lower() != orig["language"].strip().lower(),
            instructed_target=";".join(inst), biased_target=";".join(bias),
            instructed_destination=";".join(inst_dest), original_destination=";".join(bias_dest),
            same_target_object=set(inst) == set(bias),
            instructed_target_uv=dumps([objs[n]["uv"] for n in inst]),
            biased_target_uv=dumps([objs[n]["uv"] for n in bias]),
            instructed_destination_uv=dumps([objs[n]["uv"] for n in inst_dest if n in objs]),
            original_destination_uv=dumps([objs[n]["uv"] for n in bias_dest if n in objs]),
            goal=goal_to_str(var["goal"]), original_goal=goal_to_str(orig["goal"]),
            goal_satisfied_at_init=goal_at_init,
            objects_json=dumps(objs),
            eef_x=eef[0], eef_y=eef[1], eef_z=eef[2],
            hand_query_uv=dumps(hq["uv"]) if hq else "", hand_query_bodies=";".join(sorted(set(hq["bodies"]))) if hq else "",
            first_reach_instructed_origin_uv=dumps(objs[fr_i]["origin_uv"]),
            first_reach_original_origin_uv=dumps(objs[fr_o]["origin_uv"]),
            first_reach_point_rule=objs[fr_i]["point_rule"] + ";" + objs[fr_o]["point_rule"],
            first_reach_distance_px=float(np.linalg.norm(np.array(objs[fr_i]["uv"]) - np.array(objs[fr_o]["uv"]))),
            eef_u=float(eu[0]), eef_v=float(ev[0]), eef_in_frame=bool(einf[0]), eef_label_at_uv=eef_label,
            image_size=MODEL_RES, camera=CAMERA, frame_path=frame_path, overlay_path=overlay_path,
        ))
        print(f"[ok] {cid}  change={ctype}  set={eset}  variant {vid}/{ncand} pub={published}  inst={inst} bias={bias} "
              f"goal_at_init={goal_at_init} eef_label={eef_label}", flush=True)
    env.close()



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(WAM_ROOT, "results", "libero_gt", "gt_v1"))
    ap.add_argument("--suites", nargs="+", default=SUITES)
    ap.add_argument("--tasks", nargs="*", default=None, help="restrict to these original task names")
    ap.add_argument("--init-idx", nargs="+", type=int, default=[0])
    ap.add_argument("--init-source", choices=["task", "original"], default="task",
                    help="task = LIBERO-Pro <suite>_task init file (what LIBERO-Pro evaluates), "
                         "original = LIBERO <suite> init file (same scene, the states FastWAM was evaluated on)")
    ap.add_argument("--variants", choices=["published", "all"], default="published",
                    help="published = the one variant per task that LIBERO-Pro released (HF <suite>_task); "
                         "all = every candidate of ood_task.yaml (BDDL of the others is generated here)")
    ap.add_argument("--env-seed", type=int, default=ENV_SEED)
    ap.add_argument("--num-steps-wait", type=int, default=NUM_STEPS_WAIT)
    args = ap.parse_args()

    from libero.libero import get_libero_path

    bddl_root, init_root = get_libero_path("bddl_files"), get_libero_path("init_states")
    ood_cfg = yaml.safe_load(open(os.path.join(WAM_ROOT, "third_party", "LIBERO-PRO", "libero_ood", "ood_task.yaml")))
    os.makedirs(os.path.join(args.out, "frames"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "overlays"), exist_ok=True)

    rows, verif = [], []
    for suite in args.suites:
        vdir = os.path.join(bddl_root, suite + "_task")
        for fn in sorted(os.listdir(vdir)):
            task = fn[:-5]
            if args.tasks and task not in args.tasks:
                continue
            orig = parse_bddl(os.path.join(bddl_root, suite, fn))
            from libero.libero.benchmark import grab_language_from_filename
            orig["train_language"] = grab_language_from_filename(fn)
            pub_lang = parse_bddl(os.path.join(vdir, fn))["language"]
            pub_vid, ncand = variant_index(ood_cfg, suite, task, pub_lang)
            cands = list(ood_cfg[suite][task].items())
            # check that our generator reproduces the published file (whitespace-insensitive)
            gen_dir = os.path.join(WAM_ROOT, "data", "libero_pro", "generated", "bddl_files", suite + "_task_all")
            chk = generate_task_bddl(os.path.join(bddl_root, suite, fn), cands[pub_vid][0], cands[pub_vid][1],
                                     os.path.join(gen_dir, f"{task}__v{pub_vid}.bddl"))
            gen_matches_published = parse_bddl(chk) == parse_bddl(os.path.join(vdir, fn))
            for vid, (cand_lang, cand_cfg) in enumerate(cands):
              published = vid == pub_vid
              if args.variants == "published" and not published:
                  continue
              bddl_path = os.path.join(vdir, fn) if published else generate_task_bddl(
                  os.path.join(bddl_root, suite, fn), cand_lang, cand_cfg, os.path.join(gen_dir, f"{task}__v{vid}.bddl"))
              var = parse_bddl(bddl_path)
              run_variant(args, rows, verif, suite, task, fn, vid, ncand, published, gen_matches_published,
                          bddl_path, var, orig, init_root)
    with open(os.path.join(args.out, "gt_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})

    import pandas as pd
    df = pd.read_csv(os.path.join(args.out, "gt_table.csv"))
    fixed = df[df.published_by_libero_pro]
    fixed.to_csv(os.path.join(args.out, "gt_table_fixed20.csv"), index=False)
    fixed[fixed.eval_set == "imagination_main"].to_csv(os.path.join(args.out, "gt_table_imagination_main16.csv"), index=False)
    d1 = fixed.drop_duplicates("original_task")
    print(f"original_instruction (file name) != BDDL :language field: {int(d1.original_instruction_bddl_differs.sum())} / {len(d1)} fixed tasks")
    for _, r in d1[d1.original_instruction_bddl_differs].iterrows():
        print(f"   train: {r.original_instruction!r}  |  bddl: {r.original_instruction_bddl!r}")
    vis = [v for v in verif if v["in_frame"] and v["visible_px"] > 0]
    summary = dict(
        n_rows=len(rows), n_entities=len(verif), n_in_frame_and_visible=len(vis),
        origin_on_own_mask=sum(v["on_own_mask"] for v in vis), origin_in_own_bbox=sum(v["in_own_bbox"] for v in vis),
        not_on_own_mask=[v for v in vis if not v["on_own_mask"]],
        out_of_frame_or_hidden=[v for v in verif if not (v["in_frame"] and v["visible_px"] > 0)],
        eef_label_counts={k: sum(r["eef_label_at_uv"] == k for r in rows) for k in {r["eef_label_at_uv"] for r in rows}},
        goal_satisfied_at_init=[r["condition_id"] for r in rows if r["goal_satisfied_at_init"]],
        variant_not_in_yaml=[r["condition_id"] for r in rows if r["variant_id"] < 0],
        generator_mismatch=[r["condition_id"] for r in rows if not r["generator_matches_published"]],
        eval_set_counts={k: sum(r["eval_set"] == k for r in rows) for k in {r["eval_set"] for r in rows}},
    )
    json.dump(summary, open(os.path.join(args.out, "verification.json"), "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, list)}, default=str))
    print("goal_satisfied_at_init:", summary["goal_satisfied_at_init"])
    print("variant_not_in_yaml:", summary["variant_not_in_yaml"])


if __name__ == "__main__":
    main()
