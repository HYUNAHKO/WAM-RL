"""B1 instruction maps for Scene 2 eval tasks (deterministic, seed 0).
shuffled (keyed by eval task name): true instruction -> instruction of another eval task in the same scene & level whose instructed
object (source) differs; prefer same arm and same action so only the object reference changes."""
import os
import json, random, sys
from pathlib import Path
RT = Path(os.environ["WAM_ROOT"]) / "third_party/RoboTwin"; sys.path.insert(0, str(RT))
from robofollow.registry import evaluation
scene = sys.argv[1] if len(sys.argv) > 1 else "scene2"
m = evaluation(scene); rng = random.Random(0)
tasks = list(m.TASKS.values()); shuffled = {}; rows = []
for t in tasks:
    same = [u for u in tasks if u.level_tag == t.level_tag and u.source != t.source and u.instruction != t.instruction]
    pref = [u for u in same if u.arm == t.arm and u.action == t.action]
    pick = rng.choice(sorted(pref or same, key=lambda u: u.name))
    shuffled[t.name] = pick.instruction
    rows.append({"task": t.name, "level": t.level_tag, "source": t.source, "instruction": t.instruction,
                 "shuffled_from_task": pick.name, "shuffled_source": pick.source, "shuffled_instruction": pick.instruction,
                 "same_arm_action": bool(pref)})
out = Path(os.environ["WAM_ROOT"]) / f"configs/instruction_map_shuffled_{scene}.json"
out.write_text(json.dumps(shuffled, indent=1))
Path(str(out).replace(".json", "_table.json")).write_text(json.dumps(rows, indent=1))
print(len(shuffled), "instructions mapped;", sum(r["same_arm_action"] for r in rows), "/", len(rows), "same arm+action")
