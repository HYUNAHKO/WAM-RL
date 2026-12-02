# Speaker script — WAM_RL_midterm.pptx (19 slides, about 15.5 minutes)

Slide numbers match `WAM_RL_midterm.pptx` and the Claude artifact. Times are rough targets.

---

## 1. Title (0:20)
Hello, I'm Hyunah Ko. Our project asks whether a World Action Model actually follows its instruction, and whether
reinforcement learning can make it do so. I will go through the diagnosis first, then how we created a reward signal,
and then what reward-weighted regression did and did not fix.

## 2. Motivation and main question (1:00)
A World Action Model does not output actions directly. It first generates a short video of the future, and an action
expert then reads that video and outputs the actions. The robot executes a few of them and the loop repeats.
Our question is simple. Take a scene the model was trained on, keep everything the same, and change only the object
in the instruction. Does the model follow the new instruction, or does it repeat the task it learned in that scene?
We call the first outcome faithful and the second one biased.

## 3. Setup (0:50)
We use the task-change conditions of LIBERO-Pro, which change the instruction and the success condition but keep the
scene. We selected 16 conditions where the instructed object and the original object are far enough apart to tell
which one the gripper goes to. The model is the official Fast-WAM checkpoint with the official settings.
We measure two things. The first is the real behaviour in the simulator: which object the robot moves first. This
needs no tracker, and it later becomes our reward. The second is a judge on the generated future frames, which tracks
the gripper with CoTracker.

## 4. Problem (0:50)
Here is the main problem. With the changed instruction, the robot succeeds in only 7.5 percent of 160 episodes.
In 61 percent it ignores the instruction and completes the original training task. If we give the original
instruction, it completes the original task every time, so the model is not broken. It is simply not listening.
The behaviour also splits sharply by condition: three conditions always follow the instruction, seven never do.

## 5. Four cases (0:50)
This clip shows four cases. In each one, the left panel is the future the model generated and the right panel is the
real rollout. The green ring is the object we asked for and the red ring is the object of the original task.
In the top row we ask for the plate and for the milk, and the robot goes to the bowl and the ketchup. Notice that the
generated future already goes to the red ring. In the bottom row the model does follow the instruction, and again the
generated future and the real behaviour agree.

## 6. Where it fails (0:50)
So where does it go wrong? Only 25 percent of the generated futures go to the instructed object. The generated future
and the real behaviour agree in 95 percent of episodes, and in 82 percent even when we use only the frames generated
before the robot moves. And when we give one instruction to the video and a different
one to the action expert, the action follows the video 99 percent of the time.
So the action expert faithfully executes the imagined future. The imagined future is what goes to the original task.

## 7. The mode without generation (0:40)
One might think this is a problem of video generation. It is not. Fast-WAM can also act from the first frame without
generating a future, and that mode is just as biased: 8.8 percent success against 7.5. The bias sits in the backbone
that both modes share, in how it reads the text.

## 8. No reward signal from sampling (1:00)
Our original plan was standard: sample several futures, reward the ones that follow the instruction, and train with
policy gradient. That requires at least some samples to be correct. They are not. With 16 different seeds, the share
of correct futures goes from 25 to only 29 percent, and nine conditions have zero correct samples out of 16. The model
is almost deterministic. Classifier-free guidance and a negative prompt with the original instruction do not help
either. So there is no reward signal for on-policy RL, and we needed another way to explore.

## 9. Why: memorised combinations (0:50)
Before that, why does it fail? In the Object suite, the only condition that works is the one where the instructed
object sits exactly where it was in its own training task. The nine failing ones have it 16 to 30 centimetres away.
In the Goal suite the positions are the same as in training, and there the skill matters: the wine bottle, which was
picked up in training, is always reached, while the plate, which was only pushed, is never picked.
So the model seems to have memorised combinations of object, position and skill. With 16 conditions this is a
hypothesis, not a proof.

## 10. Exploration by attention injection (1:00)
To explore, we intervene directly on the text pathway. In the cross-attention of the video model, we increase the
attention to the word of the instructed object, and add a small bias around where that object is. The action expert
is not touched, and with zero injection the output is identical to the original model.
One warning came out of this. With a very strong injection, our tracker judge reported 71 percent correct, but the
video was simply broken, as in the bottom row. This is reward hacking before any training. From here on, the reward
is the real behaviour in the simulator, not the judge.

## 11. The exploration policy changes real behaviour (0:50)
With injection turned on in closed loop, the robot touches the instructed object first in 90 percent of Goal
episodes, up from 37. Only the future frames were changed, so this is a direct intervention result: fix the imagined
future and the behaviour follows. The Object suite does not move, which matches the position story. And task success
does not rise; I will come back to that.

## 12. The RL problem (0:50)
Let me state this as a reinforcement learning problem. The state is the camera images, the proprioception and the
instruction. The policy is the video model: its action is the imagined future, which the frozen action expert turns
into motor commands. The reward is sparse and comes at the end: one if the instructed object is the first one moved.
The policy is nearly deterministic, so in nine conditions every sample has reward zero and there is nothing for an
on-policy method to learn from. Attention injection is our behaviour policy: it explores in a directed way, and what
we then improve is the target policy without injection. So this is off-policy learning. We do not correct for the
mismatch between the two policies yet, and I will come back to that in the limits.

## 13. Reward-weighted regression (1:00)
Injection needs the true object position, so it is an exploration tool, not a solution. We distil it with
reward-weighted regression. We roll out with weak injection, give reward one when the simulator shows that the
instructed object was touched first, and retrain on the real rollout video weighted by the exponential of the reward.
The training input is the plain instruction with no injection. We train only the text cross-attention of the video
model, keep the action expert frozen, and mix in rollouts with the original instruction to prevent forgetting.
The whole update takes 16 minutes. Almost all the weight falls on the rewarded rollouts; the next slides check what the exploration and the reward each contribute.

## 14. Result after RWR (0:50)
On held-out initial states and with no injection, the trained policy touches the instructed object first in 94
percent of episodes, up from 40. With the original instruction it still does the original task every time, so
nothing was forgotten. The clip shows the original model on the left and the trained one on the right.
We repeated this with two more sampling seeds and two more training seeds and got between 92 and 95 percent. On all 20 original tasks the success rate is unchanged. But task success stays at 3 percent.

## 15. Ablation (1:00)
Which part does the work, the exploration or the reward? We trained two more models with the same settings.
The orange bars use reward-weighted regression on the original model's own rollouts, with no injection. The two plate
conditions have zero rewarded rollouts out of 30, and after training they are still at zero of 20. Where the original
model sometimes succeeds, on-policy learning does help: the rack condition goes from 4 to 19.
The light blue bars use the injected rollouts but ignore the reward. That already unlocks the cabinet condition, but
putting the plate on the stove, where only half of the injected rollouts are correct, reaches 4 of 20 without the
reward and 17 with it. So exploration supplies the rewarded samples, and the reward selects among them.
A second round on the trained policy's own rollouts gave no further gain, because the touched-or-not reward was
already saturated.

## 16. Why success does not rise (0:50)
We looked at what happens after contact. With the plate, the robot reaches it but cannot lift it. With the wine
bottle and the cream cheese, it lifts and carries them about half way and then loses them. When asked to push the
cream cheese, it picks it up instead. So the policy now finds the right object, but it cannot perform a skill it never
practised with that object. Our reward only covered the motion up to contact.

## 17. Generalisation (0:50)
Does this generalise, or did we just teach six more combinations? We trained on four conditions and tested on the
other two, in two splits. On conditions never trained on, the instructed object is touched first in 49 of 80
episodes, up from 8. Across sampling and training seeds it ranges from 37 to 49 of 80. Three of the four held-out conditions transfer. One does not: putting the plate on the stove.
And nothing transfers to the Object suite, where the object positions differ from training.

## 18. Summary (0:40)
To summarise. The model ignores a changed instruction. The cause is the imagined future, which the actions follow.
Sampling gives no reward signal. Attention injection opens exploration and changes real behaviour, and the ablation shows that both the exploration and the reward are needed. Reward-weighted
regression absorbs that into the policy and partly generalises within a scene. Success and position generalisation
are not solved.

## 19. Toward a full RL loop (0:40)
For the final, three things. First, a reward that reaches success: how close the object gets to the instructed
destination, used with advantage weighting in on-policy rounds. Second, training over more diverse conditions to
break the memorised combinations, including the position problem in the Object suite. Third, a fair comparison of
RWR, GRPO and plain unfiltered imitation. Demonstrations of the changed tasks do not exist, so imitation of the exploration rollouts is the supervised baseline. Thank you.

---

## Likely questions
- **Is this really RL?** Round 1 is reward-weighted regression on rollouts of an exploration policy. The ablation shows the
  reward changes the outcome where exploration is mixed (4 vs 17 of 20). Round 2 is on-policy but the binary reward was saturated. A continuous reward and advantage weighting are the plan for the final.
- **Why not just fine-tune on demonstrations?** Demonstrations exist for some Goal conditions only, and not for
  counterfactual combinations. A simulator reward is available everywhere. The comparison is planned.
- **How reliable are the numbers?** 10–20 episodes per condition and one seed. The effects reported are large
  (40 → 94 %, 8 → 49 of 80), but per-condition figures are noisy.
- **Does the injection use privileged information?** Yes, the object position from the simulator. It is used only
  for exploration; the trained policy gets the plain instruction.
