# Codebase Overview

The repo has two training paths and a shared Wan backbone. The original rCM path denoises a whole video bidirectionally. The Causal-rCM path generates one latent chunk at a time. To study the distillation methods, start in `rcm/models/`. To study how autoregression works, start with the causal inference loop and follow its attention mask and KV cache into the backbone.

## How a training run reaches the loss

`scripts/train.py` loads the distillation config registry and the selected experiment. The presets live in rCM experiments and causal experiments. They select the model class, checkpoints, and training mode.

Both model classes expose `training_step_closures()`. That method decides which losses run on a given iteration. The shared trainer executes each closure, calls `.backward()`, and steps the selected optimizer. This split is worth knowing when tracing joint rCM, alternating student and fake-score updates, or replayed self-forcing.

## Where to read each technique

| Technique | Code to read | What to look for |
|---|---|---|
| Bidirectional dCM | `_student_dcm_step` | Advance a noisy latent along the teacher ODE for a finite interval. Match the student’s clean predictions at the two ends. |
| Bidirectional sCM | `_student_scm_step`, `_student_rf_scm_step` | Build the JVP direction from the teacher velocity and the timestep tangent. Compare the TrigFlow-wrapped and native rectified-flow variants. |
| Bidirectional DMD | `_student_dmd_step`, `fake-score update` | Generate a few-step clip, add noise, compare the teacher and fake-score predictions, and turn their difference into a detached target. |
| Causal teacher training | `_tf_step`, `_df_step` | Both regress rectified-flow velocity. Teacher forcing supplies clean history. Diffusion forcing samples a noise level per chunk and exposes the model to noisy history. |
| Causal dCM and sCM | `_tf_dcm_step`, `_tf_scm_step` | Apply consistency distillation with a causal teacher. In sCM, the history’s tangent is zero. The noisy target moves along the teacher velocity. |
| Self-forcing DMD | `_sf_step` | The student generates a clip chunk by chunk using its own history. The native path keeps gradients through each chunk’s final denoising pass. Replay builds the rollout first, then recomputes those passes one chunk at a time to save activation memory. |


## How the autoregressive infrastructure works

1. Start with `causal_rollout_sampling()`. The outer loop picks the next latent chunk. The inner loop denoises it while reading the previous chunks’ cached keys and values. The default path then runs the finished chunk at `t=0` to append clean K/V. `--context_from_last_step` instead appends K/V during the final denoising pass. `--distilled` selects few-step predict-and-re-noise sampling, and the same script also has a multi-step ODE path.
2. Read the attention mask and KV cache together. BlockPattern defines how latent frames become chunks. In packed teacher forcing, noisy chunk B can read clean chunk A and its own noisy tokens. In a rollout, chunk B reads the cached K/V for generated chunk A. READONLY lets the current chunk attend without committing its intermediate state. APPEND commits the state that future chunks will see.
3. Follow the call into Wan self-attention. `DistributedAttention` is where context-parallel all-to-all and KV handling meet. For sCM, the JVP-enabled Wan backbone carries activations and tangents together through the layers, including the custom masked attention kernel.
