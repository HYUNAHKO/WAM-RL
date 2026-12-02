// Builds the midterm deck as .pptx (same content as the Claude artifact; look taken from Dreamer_AI611_*.pptx:
// white slides, Arial, regular black titles top-left, grey body, blue footer band with course name + page number).
// Run: NODE_PATH=<dir with node_modules> node build_pptx.js <out.pptx>
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const IMG = path.join(__dirname, "img");
const OUT = process.argv[2] || path.join(__dirname, "WAM_RL_midterm.pptx");
const SIZE = { "chart_aftertouch.png": [1776, 632], "chart_inject.png": [1207, 597], "chart_position.png": [1008, 665],
  "chart_rwr.png": [1207, 631], "chart_split.png": [1239, 631], "chart_ablation.png": [1299, 651], "chart_testtime.png": [1241, 642], "grid_still.png": [1804, 1036],
  "inject_check.png": [896, 672], "rwr_before_after_still.png": [2726, 482] };
const BLUE = "1F4899", RED = "E03131", BLACK = "000000", GREY = "555555", DARK = "252525", LIGHT = "EEEEEE";
const COURSE = "AI 611: Deep Reinforcement Learning (Fall 2026)";

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";                     // 10 x 5.625 in
pres.theme = { headFontFace: "Arial", bodyFontFace: "Arial" };
pres.title = "When the Scene Overrides the Instruction: Exploration-Guided RL for a World Action Model";
pres.author = "Hyunah Ko";

const footer = [
  { rect: { x: 0, y: 5.335, w: 10, h: 0.29, fill: { color: BLUE }, line: { color: BLUE, width: 0 } } },
  { text: { text: COURSE, options: { x: 0.12, y: 5.335, w: 6, h: 0.29, fontSize: 9, color: "FFFFFF", valign: "middle", margin: 0 } } },
];
pres.defineSlideMaster({
  title: "CONTENT", background: { color: "FFFFFF" }, objects: [
    ...footer,
    { placeholder: { options: { name: "title", type: "title", x: 0.45, y: 0.28, w: 9.1, h: 0.6, fontSize: 22, bold: false, color: BLACK, align: "left", valign: "middle", margin: 0 }, text: "" } },
  ], slideNumber: { x: 9.2, y: 5.335, w: 0.7, h: 0.29, fontSize: 9, color: "FFFFFF", align: "right" },
});
pres.defineSlideMaster({
  title: "COVER", background: { color: "FFFFFF" }, objects: [
    ...footer,
    { rect: { x: 5.0, y: 0, w: 5.0, h: 0.55, fill: { color: BLUE }, line: { color: BLUE, width: 0 } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.35, w: 8.8, h: 1.5, fontSize: 25, bold: false, color: BLACK, align: "center", valign: "middle", margin: 0 }, text: "" } },
  ], slideNumber: { x: 9.2, y: 5.335, w: 0.7, h: 0.29, fontSize: 9, color: "FFFFFF", align: "right" },
});

// speaker notes = the talk script (speaker_script.md), followed by the short backup note of the slide
const SCRIPT = {};
fs.readFileSync(path.join(__dirname, "speaker_script.md"), "utf8").split(/^## /m).slice(1).forEach((blk) => {
  const m = blk.match(/^(\d+)\. [^\n]*\n([\s\S]*?)(?:\n---|$)/);
  if (m) SCRIPT[+m[1]] = m[2].replace(/\n(?!\n)/g, " ").replace(/ +/g, " ").trim();
});
const STAGES = ["Problem", "Diagnosis", "Exploration", "RL", "Limits & next"];
const STAGE_OF = { 2: 0, 3: 0, 4: 0, 5: 0, 6: 1, 7: 1, 8: 1, 9: 1, 10: 2, 11: 2, 12: 3, 13: 3, 14: 3, 15: 3, 16: 4, 17: 4, 18: 4, 19: 4 };
let section = null, slideNo = 0;
function slide(title, notes, master) {
  slideNo += 1;
  const s = pres.addSlide({ masterName: master || "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  s.addNotes((SCRIPT[slideNo] || "") + (notes ? "\n\nBackup: " + notes : ""));
  if (slideNo in STAGE_OF) {            // progress strip: where we are in the talk
    const runs = [];
    STAGES.forEach((t, i) => {
      runs.push({ text: t, options: { bold: i === STAGE_OF[slideNo], color: i === STAGE_OF[slideNo] ? BLUE : "A8A8A8" } });
      if (i < STAGES.length - 1) runs.push({ text: "   ›   ", options: { color: "C8C8C8" } });
    });
    s.addText(runs, { x: 0.45, y: 0.05, w: 9.1, h: 0.2, fontSize: 9, isTextBox: true, margin: 0, valign: "middle", fontFace: "Arial" });
  }
  return s;
}
function take(s, t, y) { s.addText("So: " + t, { x: 0.45, y: y || 4.6, w: 9.1, h: 0.3, fontSize: 12.5, bold: true, color: BLUE, isTextBox: true, margin: 0, valign: "middle", fontFace: "Arial" }); }
function fit(file, maxW, maxH) { const [w, h] = SIZE[file]; const k = Math.min(maxW / w, maxH / h); return { w: w * k, h: h * k }; }
function img(s, file, x, y, maxW, maxH, alt) { const d = fit(file, maxW, maxH); s.addImage({ path: path.join(IMG, file), x, y, w: d.w, h: d.h, altText: alt }); return d; }
function video(s, clip, still, x, y, maxW, maxH) {
  const d = fit(still, maxW, maxH);
  s.addMedia({ type: "video", path: path.join(IMG, clip), x, y, w: d.w, h: d.h,
    cover: "image/png;base64," + fs.readFileSync(path.join(IMG, still)).toString("base64") });
  return d;
}
function text(s, t, o) { s.addText(t, Object.assign({ isTextBox: true, margin: 0, valign: "top", fontFace: "Arial" }, o)); }
function card(s, x, y, w, h, title, body, bodySize) {
  text(s, [{ text: title, options: { bold: true, fontSize: 13, color: BLACK, breakLine: true } },
           { text: body, options: { fontSize: bodySize || 11, color: GREY } }], { x, y, w, h, paraSpaceAfter: 4 });
}
function bullets(s, x, y, w, h, items, size) {
  text(s, items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
       { x, y, w, h, fontSize: size || 12.5, color: "353535", paraSpaceAfter: 6 });
}
function stat(s, x, y, w, num, label, color) {
  text(s, num, { x, y, w, h: 0.75, fontSize: 44, bold: true, color: color || BLACK });
  text(s, label, { x, y: y + 0.8, w, h: 0.75, fontSize: 11.5, color: GREY });
}
function source(s, t) { text(s, t, { x: 0.45, y: 4.93, w: 9.1, h: 0.36, fontSize: 9, color: GREY, valign: "bottom" }); }
function step(s, x, y, w, h, title, body) {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, fill: { color: LIGHT }, line: { color: LIGHT, width: 0 }, rectRadius: 0.05 });
  text(s, [{ text: title, options: { bold: true, fontSize: 12, color: BLACK, breakLine: true } }, { text: body, options: { fontSize: 10, color: GREY } }],
       { x: x + 0.12, y: y + 0.1, w: w - 0.24, h: h - 0.2, paraSpaceAfter: 3 });
}
function flow(s, y, h, steps) {
  const w = 1.98, gap = 0.36;
  steps.forEach((st, i) => {
    const x = 0.45 + i * (w + gap);
    step(s, x, y, w, h, st[0], st[1]);
    if (i < steps.length - 1) s.addShape(pres.ShapeType.rightArrow, { x: x + w + 0.07, y: y + h / 2 - 0.09, w: 0.22, h: 0.18, fill: { color: BLUE }, line: { color: BLUE, width: 0 } });
  });
}

// ---------------------------------------------------------------- 1 cover
section = "Problem"; pres.addSection({ title: section });
let s = slide("When the Scene Overrides the Instruction:\nExploration-Guided RL for a World Action Model",
  "Flow: problem → where it fails → why sampling gives no reward signal → exploration by attention injection → reward-weighted regression → limits.", "COVER");
text(s, "Diagnosis, attention-guided exploration, and reward-weighted regression on Fast-WAM", { x: 0.6, y: 2.95, w: 8.8, h: 0.35, fontSize: 13, color: GREY, align: "center" });
text(s, "Presenter: Hyunah Ko", { x: 0.6, y: 3.55, w: 8.8, h: 0.3, fontSize: 13, color: GREY, align: "center" });
text(s, "[presentation date]", { x: 0.6, y: 3.95, w: 8.8, h: 0.3, fontSize: 13, color: GREY, align: "center" });

// ---------------------------------------------------------------- 2 motivation
s = slide("Motivation and main question",
  "Fast-WAM supports two modes with one checkpoint: act after generating future frames (IDM), or act from the first frame only. LIBERO-Pro task-change conditions keep the scene and initial states and change only the instruction and the success condition.");
text(s, "A World Action Model generates future frames before it outputs actions.", { x: 0.45, y: 0.98, w: 9.1, h: 0.35, fontSize: 15, bold: true, color: BLACK });
flow(s, 1.5, 1.15, [["Instruction + first frame", "“Put the plate on the stove” and the current camera images."],
  ["Video DiT", "Generates 9 future frames. Reads the text by cross-attention."],
  ["Action expert", "Attends to the generated frames (and the text) and outputs 32 actions."],
  ["Robot", "Executes 10 actions, then the loop repeats."]]);
card(s, 0.45, 3.0, 4.3, 1.6, "Question", "If only the object in the instruction changes while the scene stays the same, does the model follow the new instruction, or does it repeat the task it learned in that scene?", 11.5);
card(s, 5.2, 3.0, 4.35, 1.6, "Two kinds of failure", "Faithful: the gripper goes to the object named in the changed instruction.\nBiased: the gripper goes to the object of the original task.", 11.5);

take(s, "we test this by changing only the instruction in a trained scene.");
// ---------------------------------------------------------------- 3 setup
s = slide("Setup: 16 LIBERO-Pro task-change conditions",
  "The judge is unreliable on one chunk (9 frames), so two stitched chunks (17 frames) are used. Success is always measured against the changed goal.");
bullets(s, 0.45, 1.05, 4.5, 3.6, [
  "Conditions: 6 from Goal and 10 from Object. Only conditions where the instructed and the original object are far enough apart in the image to tell which one the gripper goes to.",
  "Model: the official Fast-WAM Optional-IDM checkpoint with the official config (10 steps, seed 42).",
  "Prompt: the changed instruction is given directly. The official evaluation code passes the original instruction."]);
card(s, 5.3, 1.05, 4.25, 1.4, "Measure 1: real behaviour (simulator) = reward", "The first object displaced by more than 2 cm during the rollout. Ground truth, no tracker involved. This is the reward used for RL later.", 11.5);
card(s, 5.3, 2.75, 4.25, 1.4, "Measure 2: future-frame judge", "CoTracker follows the gripper in the generated future frames and decides which object it goes to. Accuracy on demonstrations: 96–97%.", 11.5);

take(s, "simulator behaviour is the ground truth, and later the reward.");
// ---------------------------------------------------------------- 4 problem
s = slide("Given the changed instruction, 61% still do the original task",
  "The remaining ~32% fail both. With the original instruction, changed-goal success is 0.6%.");
stat(s, 0.45, 1.1, 2.8, "7.5%", "succeed on the changed instruction", RED);
stat(s, 3.6, 1.1, 2.8, "60.6%", "ignore the instruction and complete the original training task", RED);
stat(s, 6.75, 1.1, 2.8, "100%", "complete the original task when given the original instruction (sanity check)");
text(s, "First object touched: instructed object 21.2%, original object 61.9%, another object 16.9%.", { x: 0.45, y: 3.1, w: 9.1, h: 0.35, fontSize: 12.5, color: GREY });
text(s, "Results split by condition. In 3 of 16 conditions the robot goes to the instructed object in all 10 runs; in 7 conditions it performs the original task in all 10 runs.", { x: 0.45, y: 3.55, w: 9.1, h: 0.6, fontSize: 12.5, color: GREY });
source(s, "16 main conditions × 10 initial states = 160 episodes, IDM mode, seed 42");

take(s, "the model is not broken, it does not listen. Where does it go wrong?");
// ---------------------------------------------------------------- 5 cases (video)
s = slide("Generated future frames and real rollouts, four cases",
  "Cases: “put the plate on the stove” (puts the bowl), “pick the milk” (picks the ketchup), “put the wine bottle on the plate” (grasps it but does not finish), “pick the alphabet soup” (success).");
let d = video(s, "grid.mp4", "grid_still.png", 0.45, 1.0, 6.0, 3.45);
card(s, 0.45 + d.w + 0.3, 1.0, 9.55 - (0.45 + d.w + 0.3), 1.5, "How to read it", "Left panel: future frames generated by the model. Right panel: real rollout (2× speed).\nGreen ring: object in the changed instruction. Red ring: object of the original task.", 10.5);
card(s, 0.45 + d.w + 0.3, 2.7, 9.55 - (0.45 + d.w + 0.3), 2.0, "What it shows", "Top row: the instruction is ignored. The gripper already goes to the red ring in the generated frames, and the robot does the same.\nBottom row: the instruction is followed. Generated frames and real behaviour again agree.", 10.5);

take(s, "the generated future already shows which object the robot will go to.");
// ---------------------------------------------------------------- 6 where
section = "Diagnosis"; pres.addSection({ title: section });
s = slide("Actions follow future frames that go to the original task",
  "The bottleneck is the text → future-frame step. The action side executes the future frames faithfully.");
// bottleneck diagram: instruction -> future frames -> actions
const bx = [[0.45, "Instruction", "“Put the plate on the stove”"], [3.85, "Future frames", "generated by the video DiT"], [7.25, "Actions", "what the robot really does"]];
bx.forEach(([x, t, b]) => step(s, x, 1.85, 2.3, 0.85, t, b));
s.addShape(pres.ShapeType.rightArrow, { x: 2.9, y: 2.14, w: 0.8, h: 0.28, fill: { color: RED }, line: { color: RED, width: 0 } });
s.addShape(pres.ShapeType.rightArrow, { x: 6.3, y: 2.14, w: 0.8, h: 0.28, fill: { color: BLUE }, line: { color: BLUE, width: 0 } });
text(s, [{ text: "25%", options: { fontSize: 26, bold: true, color: RED, breakLine: true } }, { text: "go to the instructed object", options: { fontSize: 10, color: GREY } }], { x: 2.3, y: 1.0, w: 2.0, h: 0.8, align: "center" });
text(s, [{ text: "98.8%", options: { fontSize: 26, bold: true, color: BLUE, breakLine: true } }, { text: "actions follow the frames", options: { fontSize: 10, color: GREY } }], { x: 5.7, y: 1.0, w: 2.0, h: 0.8, align: "center" });
text(s, "BROKEN LINK", { x: 2.45, y: 2.47, w: 1.7, h: 0.25, fontSize: 10, bold: true, color: RED, align: "center" });
text(s, "FAITHFUL LINK", { x: 5.85, y: 2.47, w: 1.7, h: 0.25, fontSize: 10, bold: true, color: BLUE, align: "center" });
card(s, 0.45, 3.1, 2.85, 1.4, "Future frames are wrong", "Only 25% of the generated futures go to the instructed object (2-chunk judge).", 10.5);
card(s, 3.58, 3.1, 2.85, 1.4, "They predict the behaviour", "The future-frame judgement agrees with the object actually touched in 94.7% of episodes (n = 133); 82.0% with only the frames generated before the robot moves.", 10.5);
card(s, 6.7, 3.1, 2.85, 1.4, "Actions follow them", "Video-swap: with different instructions for the frames and the action-side text, the action follows the frames. Text alone moves it about 10% as much.", 10.5);
source(s, "Video-swap: 80 open-loop observations. Agreement: episodes that touched one of the two candidate objects.");

take(s, "the bottleneck is the text → future-frame step.");
// ---------------------------------------------------------------- 7 modes (table)
s = slide("The mode without future-frame generation is equally biased",
  "Not compared with the teammate's baseline (23.1 / 14.8): the condition set and the prompt source differ.");
const hd = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: BLUE } } });
s.addTable([
  [hd("Setting"), hd("Changed-goal success"), hd("Original task completed"), hd("Instructed object touched first")],
  ["IDM (generates future frames) + changed instruction", "7.5%", "60.6%", "21.2%"],
  ["first_frame (no generation) + changed instruction", "8.8%", "52.5%", "21.9%"],
  ["IDM + original instruction", "0.6%", "100%", "0%"],
], { x: 0.45, y: 1.05, w: 9.1, colW: [3.7, 1.7, 1.8, 1.9], fontSize: 11.5, fontFace: "Arial", color: DARK, border: { type: "solid", color: "D0D0D0", pt: 0.5 }, rowH: 0.42, valign: "middle" });
text(s, "The bias is not specific to video generation.", { x: 0.45, y: 3.1, w: 9.1, h: 0.35, fontSize: 15, bold: true, color: BLACK });
text(s, "The video DiT shared by both modes recalls the original task from the scene. The part to fix is the text pathway of this shared backbone.", { x: 0.45, y: 3.55, w: 9.1, h: 0.6, fontSize: 12.5, color: GREY });
source(s, "160 episodes per setting. The gap between 7.5% and 8.8% is within noise at this sample size.");

take(s, "fix the text pathway of the shared backbone. First, the cheap options.");
// ---------------------------------------------------------------- 8 test-time
s = slide("No reward signal from sampling: seeds, CFG, negative prompts",
  "Even with a continuous reward (how far the trajectory leans toward the instructed object), within-group variance is 1.7% of the total, at tracker-noise level.");
const pl = [[0.45, "Plan A: sample and reward", "Generate several futures, reward the correct ones (GRPO-style)."], [3.58, "No reward signal", "Correct futures: 25% → 29% with 16 seeds. Nine conditions: 0 of 16."], [6.7, "Plan B: explore by intervention", "Change the future frames directly, then learn from the result."]];
pl.forEach(([x, t, b], i) => { step(s, x, 0.98, 2.85, 0.78, t, b); if (i < 2) s.addShape(pres.ShapeType.rightArrow, { x: x + 2.9, y: 1.28, w: 0.2, h: 0.18, fill: { color: i === 0 ? RED : BLUE }, line: { color: i === 0 ? RED : BLUE, width: 0 } }); });
d = img(s, "chart_testtime.png", 0.45, 1.9, 5.0, 2.6, "Bar chart: original model 25.0%, best of 16 seeds 28.7%, text CFG 7 23.8%, negative-prompt guidance w = 5 27.8%.");
card(s, 5.75, 1.9, 3.8, 0.85, "Seeds barely change the output", "Median spread of the gripper end point across seeds is 3.3 px; the gripper moves 66 px.", 10);
card(s, 5.75, 2.8, 3.8, 0.85, "CFG and negative prompts do not help", "23.8% and 27.8%. In 32 of 80 pairs the two instructions give practically the same future frames.", 10);
card(s, 5.75, 3.7, 3.8, 0.85, "So within-group rewards are all equal", "Even a continuous reward has only 1.7% of its variance within a group.", 10);
source(s, "Seeds: 16 conditions × 5 initial states × 16 seeds = 1280. CFG and negative guidance implemented on the video stage only (the released code ignores text_cfg_scale).");

take(s, "Plan A has no reward signal. We need another way to explore.");
// ---------------------------------------------------------------- 9 why
s = slide("The model memorised (object, position, skill) combinations",
  "Supporting evidence: the object word's cross-attention looks more at its own location in 36–38% of cases with the changed instruction, versus 66–69% with the original one (coarse 7×7 grid).");
d = img(s, "chart_position.png", 0.45, 1.0, 4.9, 3.6, "Scatter plot: distance of the instructed object from its training position against the share of future frames that go to it.");
card(s, 5.65, 1.0, 3.9, 1.2, "Position", "Object suite: the only working condition has the instructed object exactly at its training position. The nine failing ones are 16–30 cm away. Rank correlation −0.70.", 10.5);
card(s, 5.65, 2.25, 3.9, 1.2, "Skill", "Goal suite: positions match training. The wine bottle, picked up in training, is reached 100%. The plate, only pushed in training, is never picked (0%).", 10.5);
card(s, 5.65, 3.5, 3.9, 1.1, "Scene cue", "Removing the original object from the scene raises the instructed share from 24.4% to 44.7%. Five conditions stay at 0.", 10.5);
source(s, "In all 16 conditions the instructed object was a target in some training task. Positions read from initial state 0 only; 16 conditions, so this is a hypothesis.");

take(s, "text alone cannot beat a memorised combination. We intervene directly.");
// ---------------------------------------------------------------- 10 inject
section = "Exploration and RL"; pres.addSection({ title: section });
s = slide("Exploration by attention injection: push only the text pathway",
  "Using the tracker judgement alone as an RL reward would invite this kind of reward hacking. It already showed up during exploration.");
bullets(s, 0.45, 1.05, 4.7, 2.9, [
  "In the text cross-attention of the video DiT, attention to the instructed object's word is increased (word amplification plus a bias around the object's location).",
  "The action expert is untouched. With zero injection the output is identical to the original model.",
  "Reward-hacking warning: the strongest setting scores 71% by the tracker judge, but the video is broken. The gripper does not move and the judge is fooled."], 12);
d = img(s, "inject_check.png", 5.45, 1.0, 4.1, 3.3, "Future frames for “pick the milk”: no injection, word amplification 5, and amplification 5 with location bias 6 where the video breaks.");
text(s, "Top: no injection. Middle: word amplification 5. Bottom: amplification 5 + location bias 6 (video breaks).", { x: 5.45, y: 1.0 + d.h + 0.08, w: 4.1, h: 0.45, fontSize: 9.5, color: GREY });

take(s, "the reward is the real behaviour in the simulator, never the judge alone.");
// ---------------------------------------------------------------- 11 closed loop
s = slide("The exploration policy changes real behaviour",
  "After the open-loop video-swap, this confirms in closed loop that changing the future frames changes the behaviour. The judge said 60% for strong injection; the real figure is 37.5%.");
d = img(s, "chart_inject.png", 0.45, 1.0, 5.3, 3.6, "Grouped bars: instructed object touched first. All: 20.0 / 40.0 / 37.5%. Goal: 36.7 / 90.0 / 90.0%. Object: 10.0 / 10.0 / 6.0%.");
card(s, 6.05, 1.0, 3.5, 1.05, "Goal is almost fully fixed", "36.7% → 90.0%. The action expert is untouched, so the change comes from the future frames alone.", 10.5);
card(s, 6.05, 2.1, 3.5, 0.95, "Object does not move", "These are the conditions where the object is away from its training position.", 10.5);
card(s, 6.05, 3.1, 3.5, 1.55, "Success does not rise", "Changed-goal success: 7.5% → 6.2% (weak), 2.5% (strong). In Goal, 27 of 30 touch the instructed object and none succeeds. Strong injection leaves 28.7% touching nothing.", 10.5);
source(s, "16 main conditions × initial states 0–4 = 80 closed-loop episodes per setting. Weak = word amplification 2 + location bias 3; strong = amplification 5.");

take(s, "exploration works on Goal. Next: make the model do it without injection.");
// ---------------------------------------------------------------- 12 RL problem
s = slide("The RL problem: a sparse reward the policy never reaches",
  "RWR follows from max E[r] − β·KL(π ‖ π_old), whose solution is π* ∝ π_old · exp(r/β); it is fitted by reward-weighted maximum likelihood, here with the flow-matching loss as the surrogate. Approximations: samples come from μ and not π_old, with no importance weights; the regression target is the real rollout video, not the generated frames.");
const mdp = [["State", "camera images, proprioception, instruction"], ["Policy π", "the video model; its action is the imagined future, executed by the frozen action expert"], ["Reward", "1 if the instructed object is moved first, else 0 (sparse, end of episode)"], ["Trained part", "text cross-attention of the video model"]];
mdp.forEach(([k, v], i) => { text(s, k, { x: 0.45, y: 1.05 + i * 0.72, w: 1.3, h: 0.6, fontSize: 13, bold: true, color: BLACK }); text(s, v, { x: 1.8, y: 1.05 + i * 0.72, w: 3.3, h: 0.66, fontSize: 11.5, color: GREY }); });
step(s, 5.55, 1.0, 4.0, 1.05, "Exploration fails", "The policy is nearly deterministic. In 9 of 16 conditions every sample has reward 0, so an on-policy update has nothing to learn from.");
s.addShape(pres.ShapeType.downArrow, { x: 7.46, y: 2.1, w: 0.18, h: 0.22, fill: { color: BLUE }, line: { color: BLUE, width: 0 } });
step(s, 5.55, 2.37, 4.0, 1.05, "Behaviour policy μ: attention injection", "Explores in a directed way and collects rewarded rollouts. The data are off-policy.");
s.addShape(pres.ShapeType.downArrow, { x: 7.46, y: 3.47, w: 0.18, h: 0.22, fill: { color: BLUE }, line: { color: BLUE, width: 0 } });
step(s, 5.55, 3.74, 4.0, 0.8, "Target policy π: no injection", "Improved by reward-weighted regression, weight exp(r / β).");
source(s, "RWR: maximise E[r] − β·KL(π ‖ π_old), giving π* ∝ π_old · exp(r / β). No importance weights between μ and π are used yet.");

take(s, "this is exploration plus off-policy learning; the next slide gives the update.");
// ---------------------------------------------------------------- 12 RWR method
s = slide("Reward-weighted regression (RWR) on rewarded rollouts",
  "Reward-Weighted Regression: weight executed trajectories by exp(R/β) and retrain with the original loss. Here β = 0.25, so 99.7% of the weight is on reward-1 episodes.");
flow(s, 1.05, 1.35, [["1. Explore", "Closed-loop rollouts with weak injection. 6 Goal conditions × initial states 0–29 = 180 episodes."],
  ["2. Reward", "R = 1 if the simulator shows the instructed object was touched first. 156 of 180."],
  ["3. Update", "Flow-matching on real rollout video weighted by exp(R/β), up to first contact. Text only, no injection."],
  ["4. Evaluate", "Closed loop without injection on held-out initial states 30–49."]]);
bullets(s, 0.45, 2.65, 9.1, 1.85, [
  "Trained part: only the text cross-attention of the video DiT (1.1 B parameters). The action expert is frozen.",
  "Against forgetting: 60 original-instruction rollouts fill half of every batch.",
  "1500 steps, 16 minutes. The target is the simulator's real video, not generated video, so the judge cannot be fooled.",
  "Round 2 repeats steps 1–3 with the trained policy itself and no injection (on-policy)."], 12);

take(s, "explore with injection, learn without it.");
// ---------------------------------------------------------------- 13 RWR result (video)
s = slide("After RWR the policy follows the instruction without injection",
  "The two pick-the-plate conditions rose from 0 of 20 to 17 and 20 of 20. The share completing the original task fell from 49.2% to 0%. Grounding rises sharply but success does not.");
stat(s, 0.45, 0.98, 2.8, "94.2%", "touch the instructed object first (original model: 40.0%)", BLUE);
stat(s, 3.6, 0.98, 2.8, "100%", "original task completed with the original instruction (no forgetting)");
stat(s, 6.75, 0.98, 2.8, "3.3%", "changed-goal success (original model: also 3.3%)", RED);
video(s, "rwr_before_after.mp4", "rwr_before_after_still.png", 0.45, 2.75, 9.1, 2.1);
source(s, "6 Goal conditions × held-out initial states 30–49 = 120 episodes, no injection. Other sampling seeds: 94.2%, 94.2%; other training seeds: 95.0%, 91.7%. All 20 original tasks, original instruction: Goal 96% → 99%, Object 99% → 98%. Clip: initial state 30, 2× speed.");

take(s, "grounding is learned and nothing is forgotten, but success is unchanged.");
// ---------------------------------------------------------------- 14 ablation
s = slide("Ablation: exploration unlocks the zero-reward conditions",
  "Rewarded rollouts of 30 per condition without injection: 5, 30, 0, 0, 30, 13; with injection: 22, 30, 15, 29, 30, 30. A second round on the RWR model's own rollouts gives 95.8%: 168 of its 180 rollouts are already rewarded, so the reward is saturated. Without exploration the rewarded set is 78 rollouts, with exploration 156.");
d = img(s, "chart_ablation.png", 0.45, 0.98, 5.9, 3.55, "Grouped bars per condition, instructed object touched first out of 20 held-out episodes, for the original model, RWR without exploration, exploration without the reward filter, and RWR with both. Plate onto the stove: 0, 0, 4, 17. Plate onto the cabinet: 0, 0, 19, 20. Push the cream cheese: 4, 11, 17, 17. Cream cheese onto the rack: 4, 19, 19, 19. The two wine-bottle conditions: 20 for every model.");
card(s, 6.55, 0.98, 3.0, 1.15, "No rewarded sample, no change", "The two plate conditions have 0 of 30 rewarded on-policy rollouts and stay at 0 of 20.", 10);
card(s, 6.55, 2.18, 3.0, 1.15, "Exploration supplies the reward", "With injection they yield 15 and 29 of 30 rewarded rollouts, and reach 17 and 20 of 20.", 10);
card(s, 6.55, 3.38, 3.0, 1.2, "The reward matters where exploration is mixed", "Plate → stove is rewarded in half of the injected rollouts: 4 of 20 without the filter, 17 with it.", 10);
source(s, "All 6 conditions: original 40.0%, RWR without exploration 58.3%, exploration without filter 82.5%, RWR 94.2% (91.7–95.0 over 3 training seeds). Held-out initial states 30–49, no injection, 120 episodes per model. Ablation arms: one training seed.");

take(s, "on-policy RL stalls without rewarded samples; exploration plus reward teaches grounding.");
// ---------------------------------------------------------------- 15 after touch
section = "Limits and next steps"; pres.addSection({ title: section });
s = slide("Why success does not rise: unpractised skills after contact",
  "Medians: plate lifted 1.2–1.7 cm; wine bottle carried from 25 to 11 cm and from 12 to 7 cm of the goal; cream cheese from 38 to 25 cm. The reward covers only the segment up to first contact, so a reward for the segment after contact is needed.");
d = img(s, "chart_aftertouch.png", 0.45, 0.98, 9.1, 3.05, "Stacked bars per condition of what happens after the robot touches the instructed object: never lifted, lifted but not carried, carried part way, reached goal without success, success.");
text(s, "Of 113 episodes with contact: never lifted 30.1%, lifted but not carried 15.0%, carried part way 50.4%, success 3.5%.", { x: 0.45, y: 4.1, w: 9.1, h: 0.35, fontSize: 12, color: GREY });
source(s, "Round 1 model, held-out initial states. In training the plate was only pushed and the cream cheese only picked. The destination is the same as in the original task in all six conditions.");

take(s, "the reward must cover what happens after contact.");
// ---------------------------------------------------------------- 16 split
s = slide("The policy transfers to unseen instructions in 3 of 4 cases",
  "Split A trains on push cream cheese, wine bottle onto plate, plate onto cabinet, wine bottle into bowl. Split B trains on wine bottle onto plate, plate onto stove, wine bottle into bowl, cream cheese onto rack. Changed-goal success on held-out conditions stays low: 0 of 40 and 2 of 40.");
d = img(s, "chart_split.png", 0.45, 1.0, 5.3, 3.6, "Grouped bars, instructed object touched first out of 20, on four untrained conditions: plate onto the stove 0 / 0 / 17, cream cheese onto the rack 4 / 19 / 19, push the cream cheese 4 / 11 / 17, plate onto the cabinet 0 / 19 / 20.");
card(s, 6.05, 1.0, 3.5, 1.2, "Train on 4 conditions, test on the other 2", "Two splits. The held-out objects (plate, cream cheese) appear in training only with a different destination.", 10.5);
card(s, 6.05, 2.25, 3.5, 1.1, "8 of 80 → 49 of 80", "Instructed object touched first on conditions never trained on (37–49 over 3 training seeds). Training on all six gives 73 of 80.", 10.5);
card(s, 6.05, 3.4, 3.5, 1.25, "One condition does not transfer", "“Plate onto the stove” stays at 0 of 20 unless it is trained directly. It was also the hardest condition for injection.", 10.5);
source(s, "Initial states 30–49, no injection, 20 episodes per condition. Other sampling seeds: 44 and 48 of 80; other training seeds: 42 and 37 of 80. Object suite: 10% → 10%.");

take(s, "within a scene it is more than memorising six new combinations.");
// ---------------------------------------------------------------- 17 summary
s = slide("What has been shown so far",
  "“RL fixed instruction following” would overstate it. What is shown is that behaviour found by exploration can be absorbed into the policy and partly generalises within a scene.");
const st = [["1. Problem", "Changed instruction: 7.5% success, 61% do the original task."], ["2. Diagnosis", "Futures 25% correct; actions follow them 98.8%."], ["3. No reward signal", "Seeds, CFG, negative prompts: 25–29%."],
  ["4. Exploration", "Attention injection: Goal 37% → 90% in real behaviour."], ["5. RWR", "Without injection: 40% → 94%. No forgetting. Needs both exploration and the reward."], ["6. Generalisation", "Unseen instructions, same scene: 8 → 49 of 80. Object suite: none."]];
st.forEach(([t, b], i) => {
  const x = 0.45 + (i % 3) * 3.13, y = 1.05 + Math.floor(i / 3) * 1.45;
  step(s, x, y, 2.75, 1.1, t, b);
  if (i % 3 < 2) s.addShape(pres.ShapeType.rightArrow, { x: x + 2.82, y: y + 0.46, w: 0.24, h: 0.18, fill: { color: BLUE }, line: { color: BLUE, width: 0 } });
});
text(s, [{ text: "Not solved: ", options: { bold: true, color: RED } }, { text: "task success stays at 3%, the on-policy round adds nothing (reward saturated), and conditions with a new object position do not move.", options: { color: GREY } }], { x: 0.45, y: 4.05, w: 9.1, h: 0.6, fontSize: 12.5 });
// ---------------------------------------------------------------- 18 next
s = slide("Toward a full RL loop: three problems to solve by the final",
  "Success rate is not the main metric in the talk. Grounding (instructed object touched first) is the main one; success is reported as it is.");
card(s, 0.45, 1.05, 2.85, 2.7, "1. A reward that reaches success", "There is no signal after contact. Use the distance of the object to the instructed destination as potential-based reward shaping, with advantage weighting in on-policy rounds. So far the spread within a condition is only 1–1.5 cm.", 11);
card(s, 3.58, 1.05, 2.85, 2.7, "2. Generalising to unseen combinations", "Training on diverse conditions has to break the memorised combinations. The Object suite also has a position problem; a teacher conditioned on the target location is a candidate.", 11);
card(s, 6.7, 1.05, 2.85, 2.7, "3. Comparing RL methods", "Compare RWR, GRPO (policy gradient) and unfiltered imitation, with and without off-policy correction (clipped importance ratio). Rewards are validated with simulator behaviour, not the tracker judgement.", 11);
text(s, "Limits of the experiments: 10–20 runs per condition, 1–3 seeds, 16 main conditions, video-swap on 80 open-loop observations, ablation arms with one training seed, task success unchanged.", { x: 0.45, y: 4.0, w: 9.1, h: 0.7, fontSize: 11.5, color: GREY });

pres.writeFile({ fileName: OUT }).then((f) => console.log("wrote", f));
