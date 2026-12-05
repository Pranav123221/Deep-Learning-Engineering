Gradient Descent in Neural Networks: Technical Reference
Gradient descent is a first-order iterative optimization algorithm used to minimize a differentiable objective (loss) function 
𝐿
(
𝜃
)
L(θ) with respect to a neural network's parameter vector 
​
 L(θ)—toward a local minimum, saddle point, or flat basin with low generalization error.

 <img width="560" height="420" alt="image" src="https://github.com/user-attachments/assets/e547b653-294e-442c-a897-db2cb5681d40" />


# Gradient Descent in Neural Networks: Technical Reference

**Gradient descent** is a first-order iterative optimization algorithm used to minimize a differentiable objective (loss) function `L(θ)` with respect to a neural network's parameter vector `θ ∈ ℝ^d`. Because neural network loss landscapes are high-dimensional and generally non-convex, gradient descent moves parameters in the direction of steepest local descent—given by the negative gradient `-∇_θ L(θ)`—toward a local minimum, saddle point, or flat basin with low generalization error.

---

## 1. Mathematical Formulation & Taylor Expansion

Consider a dataset `D = {(x_i, y_i)}` for `i = 1 ... N`, and an empirical risk objective:

    L(θ) = (1 / N) * ∑_{i=1}^{N} ℓ(f_θ(x_i), y_i) + Ω(θ)

where:
* `f_θ(x_i)` is the network forward pass parameterized by `θ`.
* `ℓ(·, ·)` is a per-sample loss (such as cross-entropy or mean squared error).
* `Ω(θ)` is an optional regularization term (such as `(λ / 2) * ||θ||_2^2` for weight decay).

Using a first-order Taylor expansion around current parameters `θ_t` for a small step `Δθ`:

    L(θ_t + Δθ) ≈ L(θ_t) + ∇_θ L(θ_t)^T · Δθ

By the Cauchy–Schwarz inequality, for a fixed step norm `||Δθ||_2 = η`, the dot product `∇_θ L(θ_t)^T · Δθ` is minimized when `Δθ` points opposite to the gradient:

    Δθ_t    = -η_t * ∇_θ L(θ_t)
    θ_{t+1} = θ_t - η_t * ∇_θ L(θ_t)

where `η_t > 0` is the **learning rate** (step size).

---

## 2. Backpropagation & Reverse-Mode Automatic Differentiation

Computing `∇_θ L(θ)` directly by finite differences requires `O(d)` forward evaluations—prohibitive when `d` reaches millions or billions. Neural networks compute exact gradients in a single backward sweep using **reverse-mode automatic differentiation**, commonly called **backpropagation**.

### Layerwise Chain Rule
For a feedforward layer `l ∈ {1, ..., L}`:

    z^(l) = W^(l) · a^(l-1) + b^(l)
    a^(l) = σ^(l)(z^(l))

Define the upstream error signal (sensitivity) at layer `l` as `δ^(l) = ∂L / ∂z^(l)`. Starting from the output layer `L`:

    δ^(L) = ∇_{a^(L)} L ⊙ σ'^(L)(z^(L))

where `⊙` denotes element-wise (Hadamard) multiplication. Propagating backward from layer `l` to `l - 1`:

    δ^(l-1) = ( (W^(l))^T · δ^(l) ) ⊙ σ'^(l-1)(z^(l-1))

### Parameter Gradients
Once `δ^(l)` is known, parameter gradients follow immediately:

    ∂L / ∂W^(l) = δ^(l) · (a^(l-1))^T
    ∂L / ∂b^(l) = δ^(l)

In modern frameworks (such as PyTorch or JAX), computation graphs dynamically or trace-compile primitive operations and apply vector-Jacobian products (VJPs) across arbitrary directed acyclic graphs, including residual skip connections, attention heads, and normalization layers.

---

## 3. Sampling Regimes: Batch, Stochastic, and Mini-Batch

| Regime | Batch Size `B` | Gradient Estimate `g_t` | Variance & Compute Trade-offs |
| :--- | :--- | :--- | :--- |
| **Batch (Full-Batch) GD** | `B = N` | `(1 / N) * ∑_{i=1}^{N} ∇_θ ℓ_i(θ_t)` | Zero sampling noise; deterministic trajectory; high memory cost and slow per-step updates on large datasets. |
| **Stochastic GD (SGD)** | `B = 1` | `∇_θ ℓ_{i_t}(θ_t)` (`i_t` sampled uniformly) | High gradient variance; noisy steps can escape sharp minima/saddle points; poor GPU vectorization utilization. |
| **Mini-Batch SGD** | `1 < B << N` | `(1 / B) * ∑_{i ∈ B_t} ∇_θ ℓ_i(θ_t)` | Variance scales as `O(1 / B)`; saturates tensor/SIMD hardware parallelism; standard practice in deep learning. |

Assuming unbiased sampling without replacement or with independent draws, `E[g_t] = ∇_θ L(θ_t)`. Mini-batch noise acts as implicit regularization during early and middle training phases.

---

## 4. Momentum & Adaptive First/Second-Moment Optimizers

Vanilla mini-batch SGD struggles in **ill-conditioned** loss landscapes—valleys that are steep along one curvature direction and shallow along another—causing zig-zagging oscillations across walls and slow progress along the floor.

### Classical & Nesterov Momentum
Momentum accumulates an exponentially decaying moving average (velocity `v_t`) of past gradients to damp oscillations and accelerate consistent directions:

    v_t     = β * v_{t-1} + g_t
    θ_{t+1} = θ_t - η_t * v_t

**Nesterov Accelerated Gradient (NAG)** evaluates the gradient at a look-ahead position `θ_t + β * v_{t-1}` rather than `θ_t`, giving a corrective response before overshooting steep curvature:

    v_t     = β * v_{t-1} + ∇_θ L(θ_t + β * v_{t-1})
    θ_{t+1} = θ_t - η_t * v_t

### Adaptive Learning Rate Methods
Adaptive methods scale per-parameter step sizes using historical squared gradients:

* **AdaGrad:** Accumulates squared gradients over all time (`G_t = G_{t-1} + g_t ⊙ g_t`), shrinking effective step sizes monotonically; often decays too aggressively for deep neural networks.
* **RMSProp:** Replaces cumulative sum with an exponential moving average (`v_t = ρ * v_{t-1} + (1 - ρ) * (g_t ⊙ g_t)`), preventing premature step-size collapse on non-stationary objectives.
* **Adam:** Combines first-moment momentum (`m_t`) and second-moment variance estimate (`v_t`) with bias correction for early steps (`t = 1, 2, ...`):

    m_t = β_1 * m_{t-1} + (1 - β_1) * g_t
    v_t = β_2 * v_{t-1} + (1 - β_2) * (g_t ⊙ g_t)

    m_hat = m_t / (1 - β_1^t)
    v_hat = v_t / (1 - β_2^t)

    θ_{t+1} = θ_t - η_t * ( m_hat / (√v_hat + ε) )

* **AdamW:** Decouples weight decay from the gradient-based adaptive update so regularization shrinks weights directly rather than being scaled down by `√v_hat`:

    θ_{t+1} = θ_t - η_t * ( m_hat / (√v_hat + ε) + λ * θ_t )

---

## 5. Learning Rate Schedules, Convergence & Pathologies

### Learning Rate Schedules
Constant learning rates rarely achieve both fast initial progress and fine convergence:
* **Linear Warmup:** Gradually ramps `η_t` from near zero over the first `T_warm` steps so large initial gradients or unstable statistics (for example, in normalization layers or Transformers) do not destabilize early weights.
* **Cosine Annealing:** Smoothly decays `η_t` following a half-cosine curve from `η_max` toward `η_min`, often paired with warmup.
* **Step / Exponential Decay:** Multiplies `η_t` by a decay factor at fixed epochs or intervals.

### Convex vs. Non-Convex Convergence
* **Smooth Convex Objectives:** For `L`-Lipschitz gradients (`||∇L(x) - ∇L(y)|| <= L * ||x - y||`) and step size `0 < η < 2 / L`, gradient descent converges to the global minimum at rate `O(1 / T)`, and `O(1 / T^2)` with Nesterov acceleration.
* **Non-Convex Neural Networks:** Rather than converging to a unique global optimum, optimization typically finds stationary points (`||∇_θ L(θ)|| ≈ 0`). In high dimensions, most critical points with mixed-sign Hessian eigenvalues are **saddle points** rather than bad local minima; gradient noise helps escape saddle manifolds along negative-curvature directions.

### Common Training Pathologies & Mitigations

| Pathology | Symptom / Mechanism | Standard Mitigation |
| :--- | :--- | :--- |
| **Exploding Gradients** | Repeated multiplication of Jacobians with spectral norm > 1 across deep layers or long sequences causes `g_t` and loss to blow up (`NaN`). | **Gradient clipping** (clip by global L2 norm `τ`: if `||g_t||_2 > τ`, set `g_t ← g_t * (τ / ||g_t||_2)`), lower learning rate, proper weight initialization. |
| **Vanishing Gradients** | Repeated multiplication of derivatives < 1 (such as saturated sigmoid/tanh or deep unscaled chains) shrinks early-layer gradients toward zero. | Use ReLU/GELU/SiLU activations, residual skip connections, LayerNorm/BatchNorm/RMSNorm, and variance-preserving initialization (He/Xavier). |
| **Oscillation / Divergence** | Learning rate `η_t` exceeds stability bound relative to local curvature (largest Hessian eigenvalue `λ_max`). | Reduce learning rate, add warmup or momentum, normalize inputs and activations. |
| **Generalization Gap** | Adaptive optimizers with unregularized step sizes can converge quickly on training loss but overfit or land in sharper minima than well-tuned SGD + momentum. | Use AdamW with tuned weight decay, data augmentation, dropout, label smoothing, or compare SGD with momentum on vision/CNN benchmarks. |

---

## 6. Minimal PyTorch Reference Implementation

    import torch
    import torch.nn as nn

    # Synthetic regression dataset
    torch.manual_seed(42)
    x = torch.randn(512, 16)
    true_w = torch.randn(16, 1)
    y = x @ true_w + 0.1 * torch.randn(512, 1)

    model = nn.Sequential(
        nn.Linear(16, 64),
        nn.GELU(),
        nn.Linear(64, 1),
    )
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)

    batch_size = 64
    max_grad_norm = 1.0

    for epoch in range(20):
        perm = torch.randperm(x.size(0))
        for start in range(0, x.size(0), batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = x[idx], y[idx]

            optimizer.zero_grad(set_to_none=True)  # Clear stale gradients
            pred = model(xb)                       # Forward pass
            loss = criterion(pred, yb)             # Compute scalar loss
            loss.backward()                        # Reverse-mode AD backward pass

            nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=max_grad_norm
            )                                      # Prevent explosion
            optimizer.step()                       # Parameter update
