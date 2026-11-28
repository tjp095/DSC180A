
## The network and its layer names(for later reference)

![The 3-head network and the names of its layers](info-transform-results/figures/network_layers.png)



---

## 1. How do we quantify information lost at each layer?

The general structure:

1. **Train a model to predict a property of the image from one layer.** The model is a small classifier, a *decoder*. It takes in a layer's activations and predicts the digit, the parity, or the rotation angle (in 16 sectors of 22.5°).
2. **Measure how much uncertainty it removes.** On held-out images, check how much probability the decoder gives the correct answer, and convert that into bits of uncertainty left (graph below). The information the layer holds is the uncertainty before looking minus the uncertainty left.
3. **Run that model on every layer we want to analyze.** The information lost at a step is the information in the earlier layer minus the information in the later one.

### From probability to bits

A bit is one fair yes/no question. Before looking at anything, the digit is one of 10 options, which is 3.32 bits of uncertainty. Parity is 1 bit and the rotation sector is 4 bits. For each held-out image, if the decoder puts probability *p* on the correct answer, the uncertainty left is −log₂ *p* bits:


| Probability on the correct answer | Uncertainty left |
|---|---:|
| 100% (certain and right) | 0 bits |
| 90% | 0.15 bits |
| 50% (a coin flip) | 1 bit |
| 10% (a blind guess among 10 digits) | 3.32 bits |

Averaged over the 6,000 test images, the digit decoder on S2 has 0.40 bits left. So S2 holds at least 3.32 − 0.40 = 2.92 bits about the digit.

The value is "at least" because a better decoder could only lower the leftover uncertainty. A decoder can miss information that is there, but it can't find information that isn't. In symbols: I(Y; T) ≥ H(Y) − (cross-entropy of the decoder on held-out data).

The estimator was checked on inputs with known answers:
- Features that encode the digit exactly give 3.31–3.32 bits about the digit and 1.00 bit about parity.
- Pure noise gives about 0 bits.
- Refitting a decoder with a different random seed moves its estimate by about 0.03 bits on raw pixels and 0.007 bits at S2.

### Two decoders

- **Linear decoder** (softmax regression) can only draw straight boundaries. It measures *usable* information: how easy the information is to read. This can go up with depth.
- **MLP decoder** (two hidden layers of 256 units, early stopping on held-out glyphs) can draw curved boundaries. It approximates the true (Shannon) information.

If the linear number goes up across a step, the step made information easier to read. If the MLP number goes down, information was actually lost.

### The rule the results must obey: the data processing inequality

Each layer is computed only from the layer before it (stimulus → image → S0 → S1 → S2 → head → output). So a later layer cannot hold more information about the stimulus than an earlier one:

> I(Y; next layer) ≤ I(Y; this layer)

The information lost at a step is therefore never negative.

**Why we measure information about the digit, parity and rotation, not about the whole image.** For a deterministic network on continuous inputs, the information a layer holds about the image itself is infinite (or, on a finite sample, maxed out at log₂ N) at almost every layer, so it can't show any loss. Information about specific stimulus properties can.

**Why some raw estimates rise anyway.** Raw estimates go up in 15 of the 45 step × variable cases. The biggest is digit at Input → S0, where the MLP estimate goes from 2.14 to 2.80 bits. A rise is impossible for the true value, so it shows the decoder's limit: an MLP trained on 11,000 images can't extract all the digit information from 784 raw pixels.

**The fix: a DPI-tightened bound.** The fix uses the inequality itself. Every downstream layer is computed from this layer, so whatever a downstream decoder finds is also a lower bound for this layer. Each layer's **DPI-tightened** value is the best estimate (from either decoder) at that layer or anywhere downstream. The losses below are differences of these tightened values, so they are never negative.

### Results
The y axis here is simply:information=uncertainty before looking-uncertainty left after looking. Essentially, higher bits=more information preserved, and vice versa
Information along each path, from the pixels to each head's output:

![Information along each path](info-transform-results/figures/information_paths.png)

**Information per layer**, in bits (DPI-tightened). The maxima are 3.32 for digit, 1.00 for parity and 4.00 for rotation. The last column is the linear decoder's digit estimate (usable information).

| Layer | Digit | Parity | Rotation | Digit, linear decoder |
|---|---:|---:|---:|---:|
| Input | 3.00 | 0.85 | 2.64 | 1.15 |
| S0 | 3.00 | 0.85 | 2.53 | 2.19 |
| S1 | 3.00 | 0.85 | 2.47 | 2.62 |
| S2 | 3.00 | 0.85 | 2.42 | 2.89 |
| D0 | 3.00 | 0.85 | 2.24 | 2.95 |
| D1 | 3.00 | 0.85 | 2.00 | 2.98 |
| D2 | 3.00 | 0.85 | 1.61 | 2.99 |
| D-out | 3.00 | 0.85 | 0.70 | 3.00 |
| P0 | 2.92 | 0.85 | 2.22 | 2.87 |
| P1 | 2.88 | 0.85 | 1.98 | 2.83 |
| P2 | 2.82 | 0.85 | 1.63 | 2.77 |
| P-out | 1.13 | 0.85 | 0.16 | 1.02 |
| R0 | 2.18 | 0.52 | 2.34 | 1.00 |
| R1 | 1.79 | 0.34 | 2.33 | 0.46 |
| R2 | 1.71 | 0.34 | 2.33 | 0.69 |
| R-out | 0.04 | 0.00 | 2.19 | 0.01 |

**Information lost at each step**, in bits (DPI-consistent). The last column lists where the raw MLP estimate rose significantly, meaning the step made that information easier to decode.

| Step | Digit lost | Parity lost | Rotation lost | Raw MLP estimate rose? |
|---|---:|---:|---:|---|
| Input → S0 | 0.00 | 0.00 | 0.11 | digit, parity |
| S0 → S1 | 0.00 | 0.00 | 0.06 | digit, parity |
| S1 → S2 | 0.00 | 0.00 | 0.05 | digit |
| S2 → D0 | 0.00 | 0.00 | 0.18 | digit, parity |
| D0 → D1 | 0.00 | 0.00 | 0.24 | digit, parity |
| D1 → D2 | 0.00 | 0.00 | 0.39 | digit, parity |
| D2 → D-out | 0.00 | 0.00 | 0.91 | no |
| S2 → P0 | 0.08 | 0.00 | 0.20 | parity |
| P0 → P1 | 0.04 | 0.00 | 0.25 | parity |
| P1 → P2 | 0.06 | 0.00 | 0.34 | no |
| P2 → P-out | 1.69 | 0.00 | 1.47 | no |
| S2 → R0 | 0.82 | 0.34 | 0.09 | no |
| R0 → R1 | 0.39 | 0.17 | 0.01 | no |
| R1 → R2 | 0.08 | 0.00 | 0.00 | parity, rotation |
| R2 → R-out | 1.67 | 0.34 | 0.14 | no |

What the numbers say:

- **The shared trunk loses almost nothing.** Digit and parity are fully kept. Only 0.22 bits of rotation detail are lost (2.64 → 2.42). The trunk's job is making information readable: linear digit information rises from 1.15 to 2.89 bits.
- **Each head discards what its task doesn't need.** The digit head keeps all 3.00 bits of digit information and sheds 1.73 of the 2.42 bits of rotation information (71%). The rotation head keeps 2.19 of the 2.42 bits of rotation information (90%) and sheds almost all digit information (3.00 → 0.04 bits). Its first step, S2 → R0, loses 0.82 bits of digit information: the largest loss at any step before the readouts.
- **The readouts lose the most.** Squeezing 32 units into 10, 2 or 1 numbers drops 0.91 bits of rotation (D2 → D-out), 1.69 bits of digit (P2 → P-out) and 1.67 bits of digit (R2 → R-out).
- **Why digit tops out at 3.00 bits.** The plateau is 3.00 of a possible 3.32 bits because some rotated digits stay ambiguous. The network's most common errors are 7→2, 9↔4 and 3→2/5.

The three focus steps in detail:

![Information before and after the three focus steps](info-transform-results/figures/information_focus_pairs.png)

How to read this figure:
- Grey bars are the earlier layer and blue bars the later one.
- Light bars come from the linear decoder and dark bars from the MLP.
- Whiskers are 95% intervals (bootstrap over held-out glyphs).
- Black ticks are the DPI-tightened bounds, and the dotted lines are the maximum possible.

---

## 2. Information loss as geometric and topological change

The second way of quantifying loss looks at shape instead of bits. Each layer is a cloud of points: one point per image, one coordinate per unit. For every step we compare the cloud before and after.

| Measure | What it asks |
|---|---|
| k-NN overlap | Of each image's 10 nearest neighbours, what share are still neighbours after the step? |
| Linear CKA | How similar is the overall geometry? (Same formula as `deep-25-layer-comparison.ipynb`.) |
| Linear recoverability | What share of the earlier layer's variance can a linear map rebuild from the later layer? |
| Participation ratio (PR) | How many directions does the cloud spread along? |
| TwoNN dimension | What is the cloud's intrinsic dimension, estimated from nearest-neighbour distances? Works on curved shapes. |
| Other-digit neighbours | What share of each image's neighbours are a different digit? |
| I_σ | How many images stay distinguishable if every point is blurred by noise of size σ (in bits)? Each layer gets its own noise, so the data processing inequality does not apply to it; it is a geometric measure only. |

**Topology: what happens to the rotation circle.** Each orbit starts as a closed loop, and two measures track it:
- **Loop score** (persistent homology). Grow a disk around every point of the orbit: a hole that appears and survives a long time is a real loop. The score is the longest hole lifetime divided by the orbit's size. A clean circle scores 0.78 and a random blob 0.05; anything above 0.3 counts as a loop. "Loops kept" is the share of the 200 orbits above 0.3.
- **Tear ratio.** The largest step between neighbouring angles, divided by the typical step. It is about 1 for a smooth loop and large when the loop is cut open.

All of these were checked on shapes with known answers:

| Shape | Loop score | Tear ratio |
|---|---:|---:|
| Circle | 0.78 | 1.0 |
| 300° arc | 0.33 | 7.7 |
| Line | 0 | 35 |
| Random blob | 0.04 | 1.3 |

TwoNN and PR recover the true dimension of synthetic Gaussians.

### Results

![Rotation orbits through the focus layers](info-transform-results/figures/orbits_focus_layers.png)

How to read this figure:
- **Top row:** three 2s (blue) and three 7s (red) traced around their orbits, drawn with PCA. Dot colour is the angle.
- **Middle row:** persistent-homology bars for one orbit. A long black bar means it is still a loop.
- **Bottom row:** step size around the orbit. A peak means the orbit is stretched or torn there.

**Per layer**

| Layer | Units | PR | TwoNN | Other-digit neighbours | Loops kept | Tear ratio | Largest jump within 30° of 180° | I_σ (σ = 0.5), bits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Input | 784 | 41.0 | 15.7 | 46% | 72% | 1.0 | 1% | 5.32 |
| S0 | 64 | 20.7 | 9.6 | 32% | 97% | 1.3 | 34% | 4.98 |
| S1 | 64 | 17.1 | 9.0 | 26% | 96% | 1.4 | 41% | 4.82 |
| S2 | 64 | 12.5 | 8.4 | 22% | 81% | 1.7 | 52% | 4.59 |
| D0 | 32 | 10.4 | 7.6 | 15% | 18% | 1.7 | 36% | 4.35 |
| D1 | 32 | 8.2 | 7.7 | 13% | 0% | 1.8 | 25% | 4.10 |
| D2 | 32 | 9.5 | 7.6 | 12% | 0% | 1.9 | 22% | 4.12 |
| D-out | 10 | 4.7 | 6.6 | 12% | 0% | 2.0 | 20% | 3.57 |
| P0 | 32 | 9.6 | 7.9 | 17% | 8% | 1.7 | 26% | 4.24 |
| P1 | 32 | 6.8 | 7.7 | 17% | 0% | 1.8 | 23% | 3.88 |
| P2 | 32 | 5.8 | 7.5 | 21% | 0% | 2.0 | 22% | 3.73 |
| P-out | 2 | 1.0 | 2.0 | 73% | 0% | 3.8 | 16% | 1.64 |
| R0 | 32 | 2.0 | 6.1 | 81% | 0% | 4.0 | 67% | 2.42 |
| R1 | 32 | 1.7 | 5.4 | 84% | 0% | 5.2 | 75% | 2.21 |
| R2 | 32 | 4.0 | 6.0 | 77% | 0% | 5.0 | 79% | 3.03 |
| R-out | 1 | 1.0 | 1.0 | 89% | 0% | 35.1 | 81% | 1.67 |

**Per step**

| Step | k-NN overlap | CKA | Linear recoverability | Change in PR | Change in loops kept |
|---|---:|---:|---:|---:|---:|
| Input → S0 | 0.47 | 0.75 | 0.56 | −20.3 | +25 pts |
| S0 → S1 | 0.61 | 0.84 | 0.80 | −3.5 | −1 pt |
| S1 → S2 | 0.64 | 0.88 | 0.83 | −4.6 | −15 pts |
| S2 → D0 | 0.50 | 0.61 | 0.72 | −2.1 | −63 pts |
| D0 → D1 | 0.51 | 0.85 | 0.81 | −2.2 | −18 pts |
| D1 → D2 | 0.51 | 0.86 | 0.87 | +1.3 | 0 |
| D2 → D-out | 0.60 | 0.87 | 0.88 | −4.8 | 0 |
| S2 → P0 | 0.45 | 0.52 | 0.67 | −2.9 | −73 pts |
| P0 → P1 | 0.51 | 0.84 | 0.81 | −2.8 | −8 pts |
| P1 → P2 | 0.52 | 0.88 | 0.87 | −1.0 | 0 |
| P2 → P-out | 0.05 | 0.84 | 0.39 | −4.8 | 0 |
| S2 → R0 | 0.11 | 0.72 | 0.61 | −10.5 | −81 pts |
| R0 → R1 | 0.59 | 0.96 | 1.00 | −0.2 | 0 |
| R1 → R2 | 0.36 | 0.85 | 0.99 | +2.3 | 0 |
| R2 → R-out | 0.05 | 0.72 | 0.36 | −3.0 | 0 |

What the numbers say:

- **The trunk keeps the rotation circle and makes it cleaner.**
  - In raw pixels, a rotated thin stroke stops overlapping itself after a few degrees, so pixel orbits are crumpled loops: 72% pass the threshold. In S0, 97% are clean loops.
  - Dimensionality halves at the first step (PR 41 → 21) and keeps shrinking through the trunk, to 12.5 at S2.
- **The digit head collapses the circle.**
  - Loops kept fall from 81% at S2 to 18% at D0 and 0% at D1. The tear ratio stays low (1.7–1.9), so the loop isn't cut: the whole loop shrinks into a small, noisy blob inside its digit's cluster.
  - Neighbourhoods become digit-pure: other-digit neighbours fall from 22% to 12%.
- **The rotation head cuts the circle open at 180°.**
  - S2 → R0 is the largest geometric change in the network. Only 11% of neighbourhoods survive, and dimensionality drops to about 2 (PR 12.5 → 2.0). 81% of each image's neighbours become other digits, because images now group by angle instead of by digit.
  - No orbit stays a loop, and the tear ratio jumps to 4–5. For 67–79% of orbits in R0–R2, the largest jump lies within 30° of 180°, against 17% by chance.
  - The cut is forced by the output. The rotation output is one number, and a circle cannot be laid onto a line continuously and one-to-one. The output runs from about −180° to +180°, and its tear ratio is 35.
- **Fewer stimuli stay distinguishable as you go deeper.** I_σ falls along the trunk (5.32 → 4.59 bits at σ = 0.5) and drops sharply into the rotation head (2.42 bits at R0): a 2-dimensional code can hold fewer distinguishable images at a fixed resolution. The curves below keep the same order at every σ.

  ![Resolution-limited information for the focus layers](info-transform-results/figures/resolution_information.png)

  I_σ is not protected by the data processing inequality. It even rises at R1 → R2 (+0.82 bits), so it is reported only as a geometric measure.

### Do the two ways agree?

![Geometric change vs information loss](info-transform-results/figures/agreement_scatter.png)

Only partly: Spearman ρ = 0.44 across the 15 steps. They agree on the biggest events (S2 → R0 and the parity and rotation readouts). They disagree in two informative ways:

- **Geometry can change without information loss.** R1 → R2 rearranges 64% of neighbourhoods. Yet it is almost perfectly reversible (98.6% of variance linearly recoverable) and loses no rotation or parity information.
- **Information can be lost without visible geometric change.** R0 → R1 is nearly an isometry (CKA 0.96, 99.6% recoverable), yet it erases 0.39 bits of digit information. In R0 the digit lives in directions holding 1.4% of the variance, which variance-weighted geometric measures barely register.

---

## 3. What each layer does

To describe each step as a function, the notebook asks three questions.

1. **How simple is the step?**
   - Fit a rigid map (rotation or reflection plus a uniform scale) and a linear (affine) map from the earlier layer to the later one, and score the variance each explains on held-out images.
   - The real step is linear + BatchNorm + ReLU, so whatever the linear map can't explain comes from the ReLU.
   - The output steps are exactly linear, so their linear R² must be 1.00. This checks the fitting code.
2. **How many linear pieces does it use?** ReLU makes each step piecewise linear. The share of distinct on/off unit patterns across the 6,000 test images counts how many pieces the data actually visit.
3. **What does it stretch and what does it squash?** On the balanced orbit set, each layer's variance splits exactly into five parts:
   - **digit:** differences between the average 0, 1, …, 9;
   - **angle:** a rotation code shared by all digits;
   - **digit × angle:** a rotation code that differs by digit;
   - **style:** handwriting, i.e. which glyph it is, the same at every angle;
   - **residual:** everything else, such as pixel overlap specific to one image at one angle.

### Results

![Variance shares and how simple each focus step is](info-transform-results/figures/variance_and_simplicity.png)

**Share of each layer's variance**

| Layer | Digit | Angle | Digit × angle | Style | Residual |
|---|---:|---:|---:|---:|---:|
| Input | 7% | 8% | 15% | 9% | 62% |
| S0 | 8% | 20% | 19% | 7% | 46% |
| S1 | 11% | 26% | 19% | 7% | 37% |
| S2 | 15% | 30% | 18% | 8% | 30% |
| D0 | 42% | 12% | 12% | 14% | 20% |
| D1 | 56% | 3% | 6% | 19% | 15% |
| D2 | 61% | 1% | 3% | 22% | 13% |
| D-out | 70% | 0% | 1% | 19% | 9% |
| P0 | 46% | 9% | 12% | 14% | 20% |
| P1 | 56% | 4% | 9% | 14% | 18% |
| P2 | 55% | 2% | 7% | 17% | 19% |
| P-out | 81% | 0% | 1% | 13% | 5% |
| R0 | 1% | 66% | 5% | 5% | 24% |
| R1 | 1% | 66% | 5% | 4% | 24% |
| R2 | 1% | 62% | 5% | 2% | 30% |
| R-out | 1% | 60% | 6% | 1% | 31% |

**How simple each step is**

| Step | Rigid R² | Linear R² | Distinct ReLU patterns |
|---|---:|---:|---:|
| Input → S0 | 0.58 | 0.77 | 100% |
| S0 → S1 | 0.71 | 0.84 | 100% |
| S1 → S2 | 0.75 | 0.87 | 99% |
| S2 → D0 | 0.64 | 0.90 | 86% |
| D0 → D1 | 0.72 | 0.89 | 72% |
| D1 → D2 | 0.79 | 0.93 | 72% |
| D2 → D-out | 0.89 | 1.00 | — |
| S2 → P0 | 0.57 | 0.88 | 86% |
| P0 → P1 | 0.72 | 0.87 | 79% |
| P1 → P2 | 0.78 | 0.91 | 85% |
| P2 → P-out | 0.56 | 1.00 | — |
| S2 → R0 | 0.43 | 0.96 | 7% |
| R0 → R1 | 0.94 | 0.99 | 5% |
| R1 → R2 | 0.72 | 0.97 | 29% |
| R2 → R-out | 0.58 | 1.00 | — |

### The three focus steps

**Input → S0: nonlinear feature extraction.**
- It is the most nonlinear step in the network: a linear map explains 77% of S0 and a rigid map 58%. Almost every image falls in its own linear piece (99.8% distinct ReLU patterns).
- The angle share of variance rises 2.7× (8% → 20%). The image-specific residual falls from 62% to 46%, and handwriting style from 9% to 7%.
- In words: each S0 unit is a weighted sum of pixels (a template) followed by a threshold. Together they discard exact pixel detail and re-express the image so that rotation is a smooth circle and the digit is linearly readable (+1.03 bits of linear digit information). The step reformats information; it doesn't create any.

**S2 → D0: an anisotropic projection that starts to forget rotation.**
- A linear map explains 90% of the step but a rigid one only 64%: it is mostly linear, but stretches different directions by very different amounts.
- The digit share nearly triples (15% → 42%), and angle-related variance is squashed (angle 30% → 12%, digit × angle 18% → 12%). Style roughly doubles its share (8% → 14%), because rotation is being removed while handwriting is not.
- In words: stretch the directions that separate digits and compress the rotation circle. The later digit-head steps keep doing this (the angle share shrinks ×0.25, then ×0.18). This is the start of a *quotient map*, which sends a glyph and all its rotated copies to the same point. That is why the rotation loop collapses.

**S2 → R0: a low-rank projection onto an angle plane that forgets the digit and cuts the circle.**
- It is highly linear (linear R² 0.96) but the least rigid of all 15 steps (0.43). The data use only 7% distinct ReLU patterns, so on this data it is close to one linear projection that keeps about two directions (PR 12.5 → 2.0).
- The digit share falls from 15% to 1.4%, the digit-specific angle code from 18% to 4.5%, and the shared, digit-invariant angle code rises from 30% to 66%.
- In words: project onto the plane that encodes angle the same way for every digit, discarding which digit it is (0.82 bits), and open the rotation circle at 180°. The next steps then lay it out as one number: R0 → R1 is a near-isometry, R1 → R2 a mild unbending, and R2 → R-out a linear readout.

### Each step in words

| Step | What the step does | Key evidence |
|---|---|---|
| Input → S0 | Nonlinear feature extraction: thresholded templates replace raw pixels, rotation becomes a smooth circle, and the digit becomes linearly readable | linear R² 0.77 (the most nonlinear step); angle share 8% → 20%; linear digit information 1.15 → 2.19 bits; rotation loss 0.11 bits |
| S0 → S1 | Near-rigid recoding; mild suppression of image-specific detail | rigid R² 0.71, linear 0.84; residual share 46% → 37% |
| S1 → S2 | Same as S0 → S1, more linear; orbits start to stretch near 180° | rigid 0.75, linear 0.87; largest orbit step near 180° for 52% of orbits |
| S2 → D0 | Anisotropic projection onto digit directions; the rotation circle starts to collapse | digit share 15% → 42%, angle 30% → 12%; loops 81% → 18%; rotation loss 0.18 bits |
| D0 → D1 | Further contraction of rotation | angle share 12% → 3%; loops 18% → 0%; rotation loss 0.24 bits |
| D1 → D2 | Further contraction of rotation; digit clusters tighten | angle share 3% → 1%; other-digit neighbours 13% → 12%; rotation loss 0.39 bits |
| D2 → D-out | Linear readout onto 10 digit logits | linear R² 1.00; PR 9.5 → 4.7; rotation loss 0.91 bits |
| S2 → P0 | Like S2 → D0: projection onto digit directions and collapse of rotation | digit share 15% → 46%; loops 81% → 8%; rotation loss 0.20 bits |
| P0 → P1 | Contraction of rotation; digits of the same parity start to merge | digit loss 0.04 bits while parity is kept; rotation loss 0.25 bits |
| P1 → P2 | Continues the same | digit loss 0.06 bits; rotation loss 0.34 bits |
| P2 → P-out | Linear readout onto 2 parity logits; merges digits of the same parity | k-NN overlap 0.05; digit loss 1.69 bits; parity kept (0.85 bits) |
| S2 → R0 | Low-rank linear projection onto a digit-invariant "angle plane"; cuts the rotation circle at 180° | linear 0.96 vs rigid 0.43; 7% distinct ReLU patterns; PR 12.5 → 2.0; angle share 30% → 66%; digit loss 0.82 bits |
| R0 → R1 | Near-isometry (a change of coordinates) that erases the leftover low-variance digit information | rigid 0.94, linear 0.99, recoverability 0.996; digit loss 0.39 bits |
| R1 → R2 | Re-embeds the arc in more dimensions ("unbending"); rotation fully kept | PR 1.7 → 4.0; k-NN overlap 0.36 but recoverability 0.99; rotation loss 0 |
| R2 → R-out | Linear projection of the arc onto one number from about −180° to +180° | linear R² 1.00; tear ratio 35; digit loss 1.67 bits; 2.19 bits of rotation kept |

In the parity head, parity information stays constant while digit information falls. Since I(T; digit) = I(T; parity) + I(T; digit | parity), the digit information lost there is information about *which* odd or even digit it is.

**In one sentence per part:** the trunk tidies up, the digit head forgets rotation, and the rotation head forgets the digit and cuts the circle open. Information is lost mostly where a head throws away what its task doesn't need.

---

## Limitations

- **One checkpoint and one data split.** The intervals cover resampling of held-out glyphs only, not retraining the network or the decoders. Differences below about 0.03 bits should not be interpreted.
- **All information values are lower bounds** from decoders. Rotation is measured in 16 sectors, so finer angular detail isn't counted.
- **I_σ depends on σ** and is not a Shannon quantity of the network; it is used only as a geometric measure.
- **TwoNN and k-NN overlap depend on sample size and k.** The orbit analysis uses 200 glyphs on a 10° grid.
- **Linear recoverability only tests linear undoing.** A nonlinear decoder might recover more.

## Possible extensions

- Rerun with `MODEL_PATH` pointing at the λ = 1 and λ = 5 checkpoints to test whether the orthogonality penalty changes where information is lost.
- A repeated-stimulus version of the information analysis (stimulus-identity information under trial-to-trial noise) maps directly onto the Allen Neuropixels data, which has repeated trials.

## Files

| File | Contents |
|---|---|
| `layer-information-and-transformations.ipynb` | All code and outputs |
| `info-transform-results/mi_per_layer.csv` | Information estimates per layer, variable and decoder, with 95% intervals |
| `info-transform-results/mi_per_pair.csv` | Information change and DPI-consistent loss per step |
| `info-transform-results/geometry_per_layer.csv` | Geometric and topological measures per layer |
| `info-transform-results/geometry_per_pair.csv` | Geometric change per step |
| `info-transform-results/variance_components_per_layer.csv` | Variance shares per layer |
| `info-transform-results/function_per_pair.csv` | Rigid and linear fits, ReLU patterns and variance-share changes per step |
| `info-transform-results/figures/` | The figures in this README. Six are the notebook's own figures, saved from its outputs. `probability_to_bits.png` and `information_paths.png` were drawn separately from the saved CSVs, and `network_layers.png` separately by hand; the notebook doesn't make them. |
