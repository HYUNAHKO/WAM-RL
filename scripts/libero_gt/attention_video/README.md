# Read language attention on a FastWAM prediction

These scripts capture one seeded baseline IDM inference on a LIBERO observation. Each frame shows the model's decoded RGB alongside a copy labelled with the word receiving the largest attention mass in each 32×32 image cell. Both RGB and attention come from the same forward pass. The leftmost seven columns of the model grid correspond to agentview and the rightmost seven to the wrist camera.

## Run from the repository root

After staging the FastWAM sources and model files as described below, run:

```bash
bash scripts/libero_gt/attention_video/run_example.sh
```

The launcher uses the released LIBERO Optional-IDM checkpoint and one GPU. It reuses the observation under `runs/attention_video/plate_on_stove/samples/` if present. If the shared observation is absent or incomplete, it retrieves one public sample into the new run directory with bounded HTTP range requests. Each run also keeps its temporary files there. Each invocation writes the capture, its log, and both 4 fps videos into a new `run.*` directory under `runs/attention_video/plate_on_stove/`. To select an unused directory, pass `--out`.

Set `WAM_PYTHON` to select a configured FastWAM Python. By default the launcher checks the repository's `envs/fastwam/bin/python` and then the local experiment environment in `runs/attention_video/plate_on_stove/.venv/`. The CPU video renderer uses `python3` or the interpreter in `WAM_RENDER_PYTHON`. Set `DIFFSYNTH_MODEL_BASE_PATH` to select an existing model cache with the expected Wan-AI layout; the default is `checkpoints/`. Third-party sources, cached weights, environment packages, raw inputs and per-run intermediates stay outside Git. The two reviewed example MP4s and their public provenance are under `results/libero_gt/attention_video/`.

## Inputs and execution

The capture command explicitly runs one GPU inference and uses already staged model files in offline mode. The renderer runs on CPU. Use the FastWAM environment, model files and observation format described in the repository README and `scripts/libero_gt/imag_dump_obs.py`. Place the released checkpoint and dataset statistics in `checkpoints/fastwam_release/`. The observation NPZ contains condition_id, both raw camera images, end-effector position, xyzw quaternion and gripper joint positions. Supply a table with a unique matching condition_id, instruction and original_instruction. The sample below uses the repository's condition table and its default observation dump. From the repository root, in Bash:

```bash
export WAM_ROOT="$PWD"
source scripts/fw_env.sh
case_id=libero_goal__push_the_plate_to_the_front_of_the_stove__v0__init00
"$FWPY" scripts/libero_gt/attention_video/capture.py --condition "$case_id" \
    --prompt changed --seed 42 --check-forward --out "$PWD/attention_capture.npz"
python scripts/libero_gt/attention_video/render.py attention_capture.npz \
    --view agentview --scope instruction --out attention_instruction_4fps.mp4
python scripts/libero_gt/attention_video/render.py attention_capture.npz \
    --view agentview --scope prompt --out attention_full_prompt_4fps.mp4
```

Pass `--obs` and `--table` for an independently sourced sample. Use `--view wrist` for the other camera. Each output needs a fresh path. The renderer requires NumPy, Pillow, imageio-ffmpeg and the DejaVu Sans font. It uses the imageio-ffmpeg binary by default. Use `--ffmpeg /usr/bin/ffmpeg` to select another FFmpeg build with libx264. Inspect the result with `ffprobe -v error -select_streams v:0 -show_entries stream=width,height,avg_frame_rate,nb_frames,duration -of json attention_instruction_4fps.mp4`.

## What the labels measure

- A forward pre-hook observes each video expert cross-attention inside the video denoising stage. It computes probabilities using the module's normalized query and key, its head dimension and its original context mask. The module produces the model's output with its usual forward method. Optional `--check-forward` reruns the seeded model without hooks and checks both action and video latents.
- For every grid cell, probabilities are averaged across all heads, all video blocks and all denoising steps. The NPZ retains all three latent times, both views and every context position, including padding, EOS and the appended proprioception token. The denominator is the full original context. Neither rendered view renormalizes the probabilities.
- The renderer sums subtoken probabilities within each space-delimited word occurrence. It retains capitalization and attached punctuation. A word repeated in two places is ranked separately. Each label shows the winning word, its one-based occurrence number in the selected scope and its percentage of the full attention mass. Color identifies that occurrence.
- `--scope prompt` includes the fixed English template and instruction. `--scope instruction` ranks only words from the supplied task sentence. Both exclude special tokens, padding, standalone whitespace and robot-state context from the candidates; their mass stays in the denominator. Winners among words can thus have low percentages.
- The model has three temporal latents and nine decoded frames. In zero-based indexing, the conditioned first frame uses latent 0, future frames 1–4 use latent 1, and frames 5–8 use latent 2. A grid held across four consecutive frames represents temporal compression. The MP4 is nine frames at 4 fps (2.25 seconds).
- These overlays measure baseline cross-attention. The separate logit-bias experiments in `scripts/libero_gt/imag_server.py` use simulated object coordinates to intervene during generation. See `notes/attention_inference.md` and `results/libero_gt/n3_attn/attn_report.txt` for the authors' experiment results.

## Public LIBERO example

The example starts from the first recorded observation in `libero_goal/put_the_bowl_on_the_stove_demo.hdf5`, group `data/demo_0/obs`, from the public dataset `yifengzhu-hf/LIBERO-datasets` at revision `f13aa24a3da8c43c7225569f28c562979fa0e35a`. Its original instruction is “put the bowl on the stove.” For the visualization, the model receives “Put the plate on the stove” with the same scene. Both 128×128 OpenGL camera images are rotated 180° and resized to 224×224 as in the FastWAM input pipeline. The eight state values are end-effector XYZ, three axis-angle components and two finger joint positions. This is a new prediction on a recorded demonstration. The authors' N3 observation was initialized separately in the simulator.

From the repository root, with the model configured as above:

```bash
python scripts/libero_gt/attention_video/prepare_public_sample.py --out public_demo_sample
"$FWPY" scripts/libero_gt/attention_video/capture.py \
    --obs public_demo_sample/obs.npz --table public_demo_sample/table.csv \
    --source-metadata public_demo_sample/provenance.json \
    --condition libero_goal__put_the_bowl_on_the_stove__public_demo0_frame0 \
    --prompt changed --seed 42 --check-forward --out public_demo_capture.npz
for scope in instruction prompt; do
    python scripts/libero_gt/attention_video/render.py public_demo_capture.npz --view agentview \
        --scope "$scope" --out "public_demo_${scope}_4fps.mp4"
done
```

The demonstration reader requests just the HDF5 ranges needed for one observation. The original HDF5 is 509,123,820 bytes. Extracting this example transferred 269,548 bytes across nine HTTP ranges. It requires h5py and the dependencies imported by `prepare_public_sample.py`. The example output files in `results/libero_gt/attention_video/` are `plate_on_stove_instruction_4fps.mp4` and `plate_on_stove_prompt_4fps.mp4`.

The example run used 30 video blocks, 24 attention heads and ten denoising steps. The independent uninstrumented replay had zero maximum absolute difference for both the 32-step action chunk and the video latents. In the instruction-only view, `stove` won 48, 48 and 49 cells, respectively, across the three 7×7 grids. The only other winners were `plate` in the first grid and `Put` in the second. In the full prompt, the `the` immediately after `executing` won all 147 cells. The tokenizer represents `stove` with two pieces and `plate` with one. The cell label indicates a ranking under the displayed aggregation and does not supply an object mask.

## Matched RGB predictions and measured attention changes

```bash
bash scripts/libero_gt/attention_video/run_example.sh --compare-n4
```

The 4 fps Korean comparison uses the same immutable public observation, proprioception, instruction, seed, action horizon and denoising schedule for all five runs. Set `WAM_KOREAN_FONT` to a Korean OpenType/TrueType font if your renderer lacks Noto Sans CJK. The trial folder contains the full, unrounded observation and probability arrays. The published movie and JSON are in `results/libero_gt/attention_video/`.

For the `plate` key alone, the five (global, regional) logit offsets are (0,0), (+2,0), (+2,+3), (0,+3) and (−2,+3). The region is a fixed 3×3 block in the initial 224-pixel agentview, centred on the object's physical body origin projected from this recorded demonstration. All 49 cells receive the global offset. Nine also receive the regional offset. The wrist view gets only the global offset. Every denoising step and video block receives the same bias. The robot action expert is unmodified. New controls use the same inference implementation as the published weak intervention.

Each colored layer on RGB shows measured `plate` attention after full-context softmax, aggregated over 24 heads, 30 video blocks and ten denoising steps. Probability uses a single scale across all conditions and times. The right panel uses one symmetric, zero-centered scale for the paired condition minus baseline, in percentage points. These are measured predictions along distinct denoising trajectories. They cannot be obtained directly from the values added to logits. The 9 frames use three visual latent time groups (0, 1–4, 5–8). A chapter holds the reconstructed first frame for 1.5 seconds, then plays all nine actual decoded frames at 4 fps. Four chapters compare each intervention with baseline, followed by a six-second five-condition summary.

The renderer prints no invented changes: ranges, counts and means come from the stored float probabilities. Probability mass is summed over the word's actual token positions. Counts of top-ranked words distinguish the task sentence from the full prompt and exclude padding, EOS, and proprioception from candidates. All context slots stay in the probability denominator. The last slide counts instruction-only winners. Center-region membership refers to a fixed patch neighborhood around the initial body projection. Off-screen execution and task completion are outside this open-loop prediction.
