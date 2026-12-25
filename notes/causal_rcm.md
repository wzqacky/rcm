# Causal rCM Walkthrough
Paper: https://arxiv.org/pdf/2606.25473

Causal-rCM turns few-step video diffusion into a streaming model. It keeps the two objectives from rCM and applies them in sequence. First, consistency distillation teaches the student to denoise the next chunk quickly given a clean history. Then distribution matching teaches it to keep generating coherent video when that history comes from its own outputs.

### The three training stages

| Stage | What the model sees | What it learns |
|---|---|---|
| 1. Train a causal teacher | Clean earlier chunks from a training clip and a noisy current chunk | Standard diffusion denoising under causal attention. The Wan experiments start from bidirectional checkpoints and use synthetic training clips. |
| 2. Teacher-forcing consistency distillation (`tf_dcm` or `tf_scm`) | The same supplied history for both the causal teacher and student | How to jump to the clean endpoint in a few steps. dCM compares predictions at two nearby points on the teacher’s trajectory. sCM measures the instantaneous change with a JVP. |
| 3. Self-forcing distribution matching (`sf_dmd`) | Earlier chunks the student generated during its own rollout | How to handle the context it will actually encounter at inference. A bidirectional teacher and a learned fake-score network evaluate the noised, completed rollout and supply a DMD update. |

The two teachers have different jobs. The causal teacher supplies a trajectory the student can learn from with the same information available. The bidirectional teacher evaluates the resulting video as a whole during training. Imagine the student has already generated a slightly warped wheel. Teacher forcing gives it clean examples of how a wheel should move. Self-forcing gives it practice continuing from the warped wheel it actually produced, where a small mistake could otherwise compound across chunks.

### Why such design choice of two teacher types
#### Causal teacher during Stage 2.
CausVid already used a bidirectional teacher’s denoising trajectories to initialize a causal student. The issue is that **a full-clip teacher can give different denoising targets for the same noisy current chunk and the same past, depending on what happens later in the clip.** A causal student has to give the same prediction in both cases. For squared-error regression onto ODE endpoints, the best it can do is predict the conditional mean of those targets. Causal Forcing analyzes this mismatch. The same information mismatch also matters for TF-sCM, where the teacher supplies the direction used in the JVP.
So the important constraint is what the teacher can see when it produces the target. A bidirectional backbone queried only on the available prefix and current chunk would remove the future dependency. Whether it gives good denoising trajectories under that query is a separate empirical question. Training a causal teacher gives Causal-rCM a direct way to match the student’s conditioning.

#### Bidirectional teacher during Stage 3.
Causal-rCM uses DMD to score a completed student rollout. A bidirectional teacher can use later frames to assess whether an earlier frame fits the clip. That’s useful for clip-level distribution matching, and the student still generates causally at inference. A causal teacher that scores each chunk given its prefix instead gives a conditional training signal. For interactive control, that can be a better fit. If a steering command arrives after a frame was emitted, a causal scorer evaluates that frame using the commands that were available at the time.
The catch with reusing the stage-2 teacher as-is is that it learned to denoise against clean training histories. In stage 3 it would score against student-generated histories, which may already contain drift. 
Later work tested this directly. Causal Self Forcing found that clean-context scoring could be weak, and that a causal Diffusion-Forcing teacher and critic scoring with heavily noised rollout histories beat their bidirectional-teacher baseline on Wan2.2-5B. This is the necessary setup for using causal teacher during Stage 3 (a causal teacher that has already adjusted for noisy history).

