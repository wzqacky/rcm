# Consistency Models
As a preliminary to the two papers from this repo, here introduces two works: CM and sCM.

## CM (Consistency Models)
Paper: https://arxiv.org/abs/2303.01469

The key idea in the original Consistency Models paper is to learn the whole denoising map. **A diffusion model gives you a direction at the current noisy point, and a solver follows those directions until it reaches a clean sample; the consistency model takes the noisy point and predicts where that trajectory ends.**

### How can local training teach a long jump?

Pick two nearby points on the same probability-flow ODE trajectory. One is noisier than the other, but both lead to the same clean sample. So train the model to agree on its prediction:

$$
f_\theta(x_{t+1}, t+1) \approx f_{target}(x_t , t)
$$

The model is built to return its input at the clean boundary, $f(x,0)=x$. The original paper uses a small positive cutoff $\epsilon$ for that boundary. The boundary fixes the right answer at one end of each trajectory. Agreement between neighbors carries that answer to higher noise levels. This is why the model can learn a long jump even though each training pair spans a short interval. Different trajectories still have different endpoints.

### Where do the training pairs come from?

- **Consistency distillation.** Start with a noised training example. Take one short solver step using a pretrained diffusion teacher. The teacher supplies the neighboring input. A slowly updated copy of the student supplies the endpoint prediction at that input. This is the clever part: each update gets a clean-endpoint target without running the teacher all the way to the clean boundary.
- **Consistency training from scratch.** Take a clean training example and add the same Gaussian noise draw at two nearby scales. In the small-step limit, these pairs supply an estimate of the local training signal using data and noise alone.

> Link to sCM. The original discrete method asks, “Do these two nearby points predict the same endpoint?” sCM asks, “If I move an infinitesimal amount along this path, how fast does the endpoint prediction change?”

## sCM (Continuous-time Consistency Model)
Paper: https://arxiv.org/html/2410.11081v2#S2.SS2


sCM learns the endpoint of the teacher’s denoising trajectory. A diffusion teacher gives you a local velocity at $x_t$. To reach a clean sample, you integrate that velocity through many steps. The sCM student learns a function $f_{\theta}(x_t,t)$ that returns the endpoint directly. The supervision comes from a simple property of that function: as you move along one teacher trajectory, the endpoint stays the same. 

### Why consistency gives you the endpoint

Take two states on the same teacher trajectory, $x_t$ and $x_{t-\delta t}$. They should give the same clean prediction. At $t=0$, the model is built to satisfy $f_\theta(x,0)=x$. Put those together and you get the endpoint: if the prediction is constant all the way down the trajectory, its value must be the clean state reached at $t=0$. The boundary condition gives each trajectory its own answer.

### Where the JVP comes in

A discrete consistency model takes a short numerical step along the teacher ODE and compares the student’s predictions at the two ends. sCM takes the infinitesimal limit and asks how fast the predicted endpoint changes as both the latent and time move together:

$$
\frac{d}{dt}f_\theta(x_t,t)
=
\underbrace{\partial_t f_\theta(x_t,t)}_{\text{advance time}}
+
\underbrace{J_x f_\theta(x_t,t)\,v_{\rm teacher}(x_t,t)}_{\text{move the latent}}
\;\approx\;0.
$$

> Note that $f_\theta$ is the predicted clean endpoint here.

That’s a JVP in the input direction \((v_{\rm teacher},1)\). The two terms can each be large. Consistency means they cancel along the teacher’s path. This also explains why the code first noises a training example to get $x_t$, then queries the teacher at that point. The noising operation chooses where to train. The teacher velocity chooses which direction to differentiate.

### What the rCM code actually trains

The TrigFlow version writes the clean prediction as $f_{\theta}(x_t,t)=cos(t)x_t-sin(t)F_{\theta}(x_t,t)$. This enforces the boundary condition at zero noise and lets the student start from a pretrained velocity predictor. The code uses the JVP to build a normalized correction g, then regresses the network output toward its own current output plus that correction:

$$
\mathcal L_{\rm sCM}
=
\big\|F_\theta-\operatorname{stopgrad}(F_\theta)-g\big\|^2.
$$

Here g is held fixed during backpropagation. The two copies of $F_\theta$ have the same numerical value, but only the first carries a parameter gradient. So the MSE is a way to turn the measured endpoint drift into a weight update.

The loss can be read as: applying a sqaured loss on the correction term $\text{F\_theta\_sg} + g$, where g is built from how much its clean prediction drifts along the teacher’s path. If the clean prediction is already constant along that path, the consistency derivative is zero and there’s no correction from this term.

#### Deriving g from the clean prediction

Write $c=\cos t$, $s=\sin t$, $F=F_\theta(x_t,t)$ for the student’s velocity, and $V=F_{teacher}(x_t,t)$ for the teacher’s velocity. The student reconstructs the clean latent as
$$
\begin{align*}
x_t &= (\cos t) x_0 + (\sin t)\epsilon \\
v_t &= -(\sin t)x_0 + (\cos t)\epsilon \\
(\cos t)x_t - (\sin t)v_t &= (\cos t)^ 2x_0 + (\sin t\cos t)\epsilon + (\sin t)^2x_0 + (\sin t \cos t) \epsilon \\
\hat{x}_0&=c x_t-s F
\end{align*}
$$
Now walk along the teacher’s trajectory, so $dx_t/dt=V$. As you move, the noisy latent changes, the sine and cosine change, and the student’s velocity prediction changes. The product rule gives

$$
\begin{aligned}
\frac{d\hat x_0}{dt}
&=-s\,x_t+c\,V-c\,F-s\,\frac{dF}{dt}\\
&=\underbrace{c(V-F)}_{\text{student–teacher velocity gap}}
-\underbrace{s\left(x_t+\frac{dF}{dt}\right)}_{\text{change in the student's velocity along the path}}.
\end{aligned}
$$

The first term asks “Does the student match the teacher’s velocity here?” The second asks “Does the student’s velocity change in the way needed to keep its clean prediction fixed?” The student can match the teacher at this point and still have a consistency error. For example, if $V=F$, $x_t=1$, and $dF/dt=0$ in one component, the first term vanishes but the clean prediction still drifts at rate $-\sin t$.

#### How that maps to the code

At full warmup, the code weights the derivative by c. The JVP already returns `t_F_theta =cs dF/dt`, so the raw correction is

$$
g_{\rm raw}
=c\,\frac{d\hat x_0}{dt}
=-c^2(F-V)-cs\,x_t-\underbrace{cs\,\frac{dF}{dt}}_{\texttt{t\_F\_theta}}.
$$

That’s lines 590–592 with `warmup_ratio = 1`. Line 611 then divides each video’s correction by $\|g_{\rm raw}\|_2+0.1$$. This preserves the direction and bounds the size of the correction. During warmup, the code ramps the explicit cs $x_t$ term and changes the weight on the velocity gap. `t_F_theta` enters with coefficient -1 throughout. Correction in code · Normalization

**Why add g to the velocity target?** If the clean prediction drifts down as time increases, the current clean prediction is too low relative to the one just before it. Then g is negative, so the loss pushes F down. Because the reconstruction subtracts sF, lowering F raises the clean prediction and counteracts the drift. The correction is expressed in velocity units because F is the output the loss can directly train.
> Ideally g goes to zero as the student learns consistency.