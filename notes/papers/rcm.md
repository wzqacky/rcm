# rCM Walkthrough
Paper: https://arxiv.org/pdf/2510.08431

rCM teaches a diffusion model to jump from noise to a clean sample in a few steps. It combines two training signals. Continuous-time consistency teaches the student where a teacher’s denoising trajectory should end. Score distillation checks the distribution of samples the student actually produces when it takes those long jumps.


### 1. Continuous-time consistency learns the endpoint

A diffusion teacher predicts a local velocity and follows it through many denoising steps. A consistency student predicts the clean endpoint $f_\theta(x_t,t)$ directly. Every point on the same teacher trajectory should yield the same endpoint. In continuous time, that means
$$
\frac{d}{dt}f_\theta(x_t,t) = \partial_t f_\theta + J_x f_\theta v_{teacher}(x_t,t) \approx 0
$$

The Jacobian–vector product (JVP) answers a specific question. If you nudge both the latent and the time along the teacher’s trajectory, how much does the student’s endpoint prediction change? The authors found that errors in this local training signal can propagate toward higher noise levels, where the student has to make its longest jumps. Fine text and stable object geometry across video frames were particularly sensitive.

### 2. Score distillation trains on the student’s own outputs

The student generates a sample in a few steps and adds noise back to it. The frozen teacher and an auxiliary fake-score network then denoise the same noisy sample. The auxiliary network learns the current student distribution, so the gap between the two predictions gives a direction for moving the student’s distribution toward the teacher’s. This is distribution matching distillation (DMD), a reverse-KL-style objective on the noised distributions. The student trains with:
$$
\mathcal{L}_{sCM} + \lambda \mathcal{L}_{DMD}
$$

> Intuition: Imagine a prompt for a car driving past the camera. Training on external examples exposes the student to different lanes, angles, and motions. Training on its own outputs lets it correct artifacts it actually generates, such as a wheel that warps from frame to frame. The second signal can improve realism even if the student mostly generates one camera angle. The first gives it a reason to preserve the other angles too. That’s the paper’s mode-covering and mode-seeking trade-off.

### TrigFlow
The intuition is to use the angle to track the clean-to-noise ratio and normalize away the overall scale. Picture the clean and noise coefficients as a point in a plane. Dividing both coefficients by their joint length puts that point on the unit circle, where they become $(\operatorname{cos} t, \operatorname{sin} t)$. The angle goes from 0 for clean data to $\pi/2$ for pure noise. With independent clean data and noise of equal variance, the mixture keeps that variance because $\cos^2t+\sin^2t=1$. Differentiating the mixture also gives a simple velocity target, $v=-\sin(t)x_0+\cos(t)\epsilon$.


### Preliminary: JVP vs. VJP
A JVP asks how the model’s prediction changes when you nudge its input in a particular direction. 
A VJP asks how a scalar loss changes when you nudge the inputs or parameters that produced the prediction. Both use the same local derivative, the Jacobian J.

In the context of neural network, during forward:
Take $y=Wx+b$. Hold the weights fixed and nudge the input from $x$ to $x+\delta x$. The output changes by:
$$
\delta y = [W(x + \delta x)+b]-(Wx+b) = W\delta x
$$

So $W$ here maps the input to its contribution to the output, and that same $W$ maps a change in the input to a change in the output.

| Operation | What you start with | What you get |
|---|---|---|
| JVP, $Jv$ | An input perturbation v | The resulting change in the output |
| VJP, $J^{⊤} u$ | Output sensitivities $u=\nabla_{y} L$ | The sensitivities of L to the inputs or parameters |

rCM uses both in the same training step. For the JVP, the input is the pair $(x_t,t)$, and the direction is $(v_{teacher}(x_t,t),1)$. This moves the latent and the clock together along the teacher’s trajectory. The resulting derivative tells you how much the student’s predicted clean endpoint drifts along that trajectory. For a simple example, if the teacher travels at constant velocity v, the exact endpoint predictor is $f(x,t)=x-vt$. Moving the latent by v dt and the clock by dt makes the two changes cancel. That cancellation is what consistency training tries to learn

#### Backpropagation: VJP
Backpropagation is efficient because a scalar loss has one output sensitivity to start from, and that sensitivity can be propagated back to every weight in one sweep.

Say your network has $P$ parameters collected in $\theta$, and outputs one scalar loss $L(\theta)$. Its Jacobian $J_{L}$ has shape $1 \times P$. You can use it in two ways:

A JVP starts by choosing a weight perturbation $\delta W$ and propagating its effect forward. At the scalar loss, it returns one number for that entire perturbation. To recover every weight gradient via JVPs, you’d need one independent direction per weight. You can batch those directions, but then each intermediate activation has to carry sensitivities for all those directions. With one scalar loss, reverse mode carries one sensitivity per activation and reuses it across the weights.

## Mode-seeking vs. mode-covering
Let $p$ be the target (teacher) distribution and $q$ the student. The useful thing to look at is who supplies the samples in the expectation.

| Objective | Where it looks | What gets penalized | Training data | Results |
|---|---|---|---|---|
| Forward KL, $$\mathbb E_p[\log(p/q)]$$ | Where the target puts mass | The student assigns too little probability to a target example | Offline (teacher-generated/ real data) | Covers the whole teacher dist. => mode-covering: blurried, high diversity |
| Reverse KL, $$\mathbb E_q[\log(q/p)]$$ | Where the student puts mass | The student generates something the target considers unlikely | On-policy (self-generated) | Mode-seeking (mode collapse): good quality, bad diversity |

> Forward divergence, commonly used in pre-training, is known to encourage "mode-covering", which often results in spread-out densities and low sample quality; reverse divergence, in contrast, commonly used in post-training, is inherently "mode-seeking" and excels in generation quality.

For rCM, this explains why the two losses complement each other. sCM’s actual loss is tangent regression on externally supplied examples. That gives the student supervision even for variations it rarely generates itself. DMD applies a reverse-KL-style update to noised student outputs, using the difference between the teacher’s score and the estimated student score. It can correct artifacts that appear during the student’s own few-step rollout, while sCM continues to expose it to a wider range of examples. For video, think of the difference between learning that a car can turn in several plausible ways and learning to keep its wheels coherent in the turn the student actually generated.