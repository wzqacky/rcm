# WAN jvp verison
Two versions of WAN backbone implementation: `rcm/networks/wan2pt1.py` and `rcm/networks/wan2pt1_jvp.py`.

They implement the same Wan2.1 backbone. `WanModel_JVP` adds a forward pass that **also computes how the prediction changes when you nudge the inputs.** The rCM student needs that derivative for continuous-time consistency distillation. The teacher, fake-score network, and standalone inference use the regular WanModel. Both classes get the same architecture settings for a given model size.

A JVP is a Jacobian-vector product, or a directional derivative. Here the question is: **If I move the noisy video latent and the diffusion timestep a tiny amount along the teacher’s trajectory, how does the student’s prediction change?** The training loop passes those directions alongside the inputs with `withT=True` and gets back `(prediction, tangent)`. It uses the tangent to build the loss, then uses ordinary backpropagation to update the weights.


## Diff
The main difference is how the same Wan2.1 T2V backbone runs, and that goes deeper than the top-level forward method. `WanModel_JVP` dispatches to `_forward` by default and `_forward_jvp` with `withT=True`. The JVP path carries the prediction and its directional derivative through the individual layers. Forward dispatch · Attention block

There are also differences when `withT=False`:

- Attention. The JVP model sets up PyTorch scaled dot-product attention for full attention and exposes a `naive_attn` option. The regular model can select FlashAttention 3 on supported hardware.
- RoPE and caching. The regular model requests fused RoPE and has extra cache handling for causal inference and extrapolation. The JVP model uses unfused RoPE.
- Image conditioning. For I2V, the regular model’s image projection uses `nn.LayerNorm`, while the JVP version uses `WanLayerNorm`.

## `torch.func.jvp(...)`
`torch.func.jvp` runs a function and returns its usual output plus how fast that output changes along a direction you supply. In this repo, the direction tells the student Wan model how to vary the noisy video latent and the diffusion timestep together. PyTorch jvp docs (https://docs.pytorch.org/docs/2.16/generated/torch.func.jvp.html)

### How jvp works
```py
value, tangent = torch.func.jvp(f, (x, t), (dx, dt))
```

- `(x, t)` are the primals, the inputs where you evaluate f.
- `(dx, dt)` are the input tangents, with one matching tensor per input. They define the direction of the change.
- value is `f(x, t)`. tangent is the first-order rate of change of $f(x + \epsilon*dx, t + \epsilon*dt)$ at $\epsilon = 0$, with the same shape as value, i.e. the derivative of the output along the incoming direction $t_x$.

For example, if $f(x, t) = x * t$, the output tangent is $dx * t + x * dt$ by the product rule. That’s exactly the calculation the repo makes when it multiplies the noisy latent by a time-dependent input scale. Both the latent and the scale have a tangent, so both terms matter. PyTorch applies these derivative rules as it executes the forward computation, without building the full Jacobian. [Forward-mode AD tutorial](https://docs.pytorch.org/tutorials/intermediate/forward_ad_usage.html)

The next layer receives both the usual output $y$ and its tangent $t_y$, then applies the same chain rule. In Wan, the Q/K/V projections first produce $t_q$, $t_k$, and $t_v$. The attention kernel uses those to compute the attention output tangent, which continues through the rest of the network. Forward-mode AD carries an input perturbation toward the output.

> Special Note: rCM asks for one directional derivative per example. The trainer supplies a specific direction (dx, dt) from the teacher prediction and the timestep scaling. Imagine moving along the path $(x + \epsilon \cdot dx, t + \epsilon \cdot dt)$. Even though x is a huge tensor, there’s only one scalar knob, $\epsilon$. The JVP gives the rate of change of every output element as you turn that knob. It propagates one tangent through the network and never constructs the full Jacobian.

### How Wan uses it

1. The trainer chooses the direction. In the default sCM path, the teacher’s prediction supplies the direction for the noisy latent, and a time-dependent factor sets the timestep tangent. The trainer passes both pairs into the student with `withT=True`. The text conditioning and model weights are held fixed for this derivative.
2. Wan carries `(value, tangent)` through the layers. torch.func.jvp handles pieces like the patch projection, timestep embedding, and Q/K/V projections. The Q/K/V projections produce `(q, k, v)` and `(dq, dk, dv)`, and a dedicated Triton attention kernel consumes both to produce the attention output and its tangent. This is why the implementation uses several small jvp calls around a custom attention path.
3. The trainer uses the tangent to build the loss. It computes the tangent inside `torch.no_grad()`, which disables reverse-mode gradient recording while forward-mode AD still runs. Then it makes a separate ordinary student forward pass whose prediction receives the gradients that update the weights.

## Additional: Difference in the handling of denoising
```py
net_output_B_C_T_H_W = net(
    x_B_C_T_H_W=(xt_B_C_T_H_W * c_in_B_1_T_1_1).to(**self.tensor_kwargs),
    timesteps_B_T=c_noise_B_1_T_1_1.squeeze(dim=[1, 3, 4]).to(**self.tensor_kwargs),
    **condition.to_dict(),
).float()

# EDM reconstruction of x0
x0_pred_B_C_T_H_W = c_skip_B_1_T_1_1 * xt_B_C_T_H_W + c_out_B_1_T_1_1 * net_output_B_C_T_H_W

F_pred_B_C_T_H_W = (torch.cos(time_B_1_T_1_1) * xt_B_C_T_H_W - x0_pred_B_C_T_H_W) / torch.sin(time_B_1_T_1_1)
return DenoisePrediction(x0=x0_pred_B_C_T_H_W, F=F_pred_B_C_T_H_W)
```

`F_pred` is the predicted TrigFlow velocity. The raw Wan output already represents a velocity, **in Rectified Flow coordinates.** The wrapper uses that output to reconstruct a clean latent estimate, then expresses the prediction as a TrigFlow velocity.

Why the x0 reconstruction works. Let t be TrigFlow time. The scaling code converts it to Rectified Flow time u and rescales the noisy latent to z:
$$
u = \frac{\operatorname{sin}t}{\operatorname{cos}t + \operatorname{sin}t}
$$


In Rectified Flow, $z=(1-u)x_0+u\epsilon$ and the velocity is $v=\epsilon-x_0$. So $z=x_0+uv$, which gives $\hat{x}_0=z-u\hat{v}$. That’s your $c_skip * xt + c_out * \text{net\_output}$ line, since $c_skip = 1 / (\operatorname{cos}(t) + \operatorname{sin}(t))$ and $c_out = -u$.

Why `F_pred` has that formula. The TrigFlow path is $x_t=\operatorname{cos}(t)x_0+\operatorname{sin}(t)\epsilon$. Differentiating it with respect to $t$ and eliminating $\epsilon$ gives
$$
\frac{dx_t}{dt} = \frac{\operatorname{cos}(t)x_t-x_0}{\operatorname{sin}t}
$$


The code plugs in the reconstructed $\hat{x}_0$ to get `F_pred`. So the sequence is `raw RF velocity → clean latent estimate → TrigFlow velocity`.

### Is such conversion necessary?
The conversion is necessary **when the loss is written in TrigFlow coordinates and the network is Wan, which predicts Rectified Flow (RF) velocity.** It lets the same Wan weights supply the predictions that the default sCM loss expects. The repo also implements an RF-space sCM loss, selected with `use_rf_scm=True`, that uses RF velocity and its JVP directly. Default and RF training paths

The intuition is that the same clean-to-noise ratio can come at a different overall scale. At the midpoint, RF mixes $0.5 \times \text{clean} + 0.5 \times \text{noise}$, while TrigFlow mixes $0.707 \times \text{clean} + 0.707 \times \text{noise}$. The ratio is the same, and the TrigFlow latent is $\sqrt{2}$ times larger. TrigFlow’s sine and cosine coefficients keep the variance constant when clean data and independent noise have equal variance. The wrapper rescales the latent and maps the timestep so Wan sees the input it expects. [TrigFlow formulation](https://proceedings.iclr.cc/paper_files/paper/2025/file/7e9c2053258b1bdd32ff2654802cd594-Paper-Conference.pdf#page=4) 

The velocity changes because both the scale and the clock change. If $x_t=a(t) z_{u(t)}$, where $x_t$ is the TrigFlow latent and $z_u$ is the RF latent, then

$$
\frac{dx_t}{dt}
=\underbrace{a'(t)z_u}_{\text{changing scale}}
+\underbrace{a(t)u'(t)\frac{dz_u}{du}}_{\text{RF velocity at the mapped timestep}}.
$$

Wan predicts $dz_u/du$. The `x0_pred → F_pred` calculation is how this wrapper gets $dx_t/dt$. That’s also why `student_F_withT` propagates the JVP through the scaling and output conversion as well as through Wan itself.

### Why TrigFlow?
rCM inherited TrigFlow from Lu and Song’s sCM paper. The rCM team also reported a practical reason to keep it for bidirectional distillation: the TrigFlow-based loss trained more stably in their experiments. Their wrapper lets them use that loss with pretrained Rectified Flow models like Wan, without retraining the teacher.

The important distinction is what happens after the coordinate conversion. TrigFlow and RF can give the same clean-latent estimate and agree on when the consistency tangent is zero. But the training loss weights and normalizes that tangent. A time-dependent scale can therefore change how strongly examples at different noise levels contribute to the update. It also changes the magnitudes propagated through the JVP in mixed precision. The rCM paper reports that its inherited cosine weighting and JVP rearrangement helped even under BF16. 

The follow-up gives a concrete limit to that result. For causal teacher-forcing sCM, the authors report smoother videos with the direct RF loss and choose it for that setting. So TrigFlow was an inherited recipe with an observed stability benefit in the original setting, and the preferred choice changed with the training setup.