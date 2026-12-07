# Action preferences from real placements after target changes

The goal is to improve **first-attempt physical success** when an instruction names a different object or the scene moves it. Collect successful and failed trajectories from frozen behavior policies. Preferences require different executed actions from the same physical input and an observed official success. Generated videos and historical success-rate tables by themselves do not supply these labeled controls.

## Collection and evidence

| Change | Evidence | Exclusions |
|---|---|---|
| Target identity | Original/changed BDDL target identifiers, instruction and predicate, trajectory of the named body | Track wording-only changes with identical semantics separately. Placing a distractor does not satisfy the changed target. |
| Object position | Hashes of official perturbed and original files, matched reset index, measured initial coordinates in both scenes | A different file name alone does not demonstrate a different target position. |
| Task completion | First true active BDDL state, timestamped executed 7D actions at 20 Hz, object position, pad contacts and two physical RGB views | Initially solved scenes, interrupted trials and video-judge ratings cannot provide terminal physical labels. Failures must complete the 400-control budget. |

Report `success@1` using one predesignated policy and sampling seed per start. For harvesting also report all attempts, verified successes, distinct action trajectories after deduplication, conditioning contexts with at least one success among K draws and trainable success/failure pairs. Count neither multiple frames of one success nor episodes mined from a historical performance table as independent physical successes.

## Pairing contract

`scripts/libero_gt/collect_placement_preferences.py` records the concatenated 224×448 camera views, 8D proprioception, full simulator reset state, each decision step, proposed 32-action chunk, executed controls, terminal predicate, contacts and actual RGB. Each trajectory retains its behavior model, weight SHA, policy and model noise seed. The environment receives a sign-binarized grip command. The source continuous margin is tagged when available.

`scripts/libero_gt/export_placement_preferences.py` matches the same prompt, exact BDDL, target ID, reset state, simulation seed, two cameras and proprioception. Different behavior checkpoints, policies and noise seeds may supply the two sides. Exact action duplicates are discarded and one context contributes at most one pair. At the first divergent executed prefix, both prior action histories and current RGB/proprioception must match byte-for-byte. Use the common executed length, usually at most ten actions, with the overall episode preference as weak supervision. Each episode remains accessible with its trace SHA.

- `episodes.jsonl` contains source traces, physical endpoints, first displaced object over 2 cm, maximum target elevation and simultaneous pad-contact flags. Two-pad contact includes supported objects.
- `pairs.jsonl` contains `prompt`, `context`, `chosen`, `rejected` and `matched_decision`. Read the actual `actions[start:stop]`, together with `replan_rgb[decision_index]` and `replan_state[decision_index]`.
- `summary.json` distinguishes attempted, unique, successful and paired counts. Reject cross-split collisions for either the same physical reset or all perturbation twins belonging to one scene-family and init index. Reserve separate scene/layout groups and perturbations for external generalization. Earlier held-out starts 30–34 cannot train the policy.

## A continuous-action objective for FastWAM

Given identical context c and normalized winner/loser action prefixes a⁺/a⁻, choose one σ and Gaussian noise ε for both sides. Convert the gripper to the official dataset convention before normalization. The environment executes `sign(1−2g_data)`; when saved, the continuous margin reconstructs `g_data=(1−margin)/2`. Traces that retained only the discrete sign can supervise the executed binary grip label. If required, exclude their gripper dimension explicitly. The noisy input is `z=(1−σ)a+σε` and the target velocity is `ε−a`.

For the trainable actor and its frozen reference at the same input, let the weighted mean squared errors be E_θ and E_ref. Define D(a)=E_θ(a)−E_ref(a). The per-pair loss is `−log sigmoid(β[D(a⁻)−D(a⁺)])`. The implementation in `scripts/libero_gt/flow_action_preference.py` is a *surrogate flow-denoising preference objective*: it scores only shared executed prefix positions and fills unexecuted input positions with identical Gaussian noise on both sides. Continuous deterministic Euler proposals do not come with token log-probabilities. Diffusion-DPO and work extending preference objectives to flow matching establish image alignment precedents. Evaluate robotic effects in the simulator. [Diffusion-DPO](https://arxiv.org/abs/2311.12908) · [Flow-matching objective and assumptions](https://arxiv.org/html/2605.21123v1)

Start with trainable adapters or selected parameters in the **original FastWAM action expert**, frozen reference, visual/text encoders and normalizer. Supply observational video keys/values, prompt and proprioception to both sides. Use gradient-enabled `_denoise_action_with_video_cache` for the actor; the inference entry point itself runs without gradients. For Optional-IDM, generate a **shared** future video cache from the same observation and fixed reference seed for both action candidates. Feeding each candidate's differing generated video changes both conditioning and action. The unmodified original base actor only reads current-image tokens. Optimizing its imagined future alone has no causal route to native actions. [FastWAM action path](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/fastwam.py#L703-L738)

Inspect a first real pair through its native traces, indices, images, contact and terminal success. One or two pairs can test the data path and gradient sign. An exploratory training target is at least 20 distinct training reset layouts with usable pairs and coverage of both identity and position perturbations, plus at least ten unseen layouts set aside beforehand. Those counts do not guarantee statistical power. A small adapter pilot can precompute frozen reference velocities on one GPU; evaluate frozen pre/post snapshots on paired `success@1`, preserving separate reports for harvest rate, first object touched, lift, transport and placement.

## Executable workflow

From the repository root, export the completed physical traces into a new directory. If at least one matched pair exists, `matched_prefixes.npz` contains the shared RGB and proprioception, each executed action prefix and its optional continuous grip margin. Use only positions selected by `valid_prefix`. The `training_tensor_row` field in `pairs.jsonl` indexes the NPZ.

```bash
r=runs/libero_goal/plate_on_stove/placement_search_01
python -B scripts/libero_gt/export_placement_preferences.py "$r/preference_candidates" "$r/export_for_training"
```

After the training budget is agreed and matched training pairs exist, the following pilot can run in a new directory. It loads a single original model. It changes only the 7,175 parameters in the final 1024→7 action projection, obtaining the actual 30-block action features and frozen reference predictions on the same noise and timestep. FP32 deltas are optimized and merged into a deployment BF16 `original_action_head.pt`. The training receipt records each update, loss, gradient norm and source hashes. Running one minibatch tests the training path; policy performance requires a separate unseen physical evaluation.

```bash
WAM_ROOT="$PWD" PYTHONPATH="$PWD/scripts/sitecustom" \
  runs/attention_video/plate_on_stove/.venv/bin/python -B \
  scripts/libero_gt/train_original_preference_head.py "$r/export_for_training" "$r/first_head_pilot" \
  --steps 1 --lr 1e-4 --beta 0.1 --seed 2026
```
