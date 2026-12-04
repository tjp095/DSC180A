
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

**Why we measure information about the digit, parity and rotation, not about the whole image.** For a deterministic network on continuous inputs, the information a layer holds about the entire image itself is unique at almost every layer, so it can't show any loss. Eg. asking a layer 'which exact photo was this?' will give you the correct answer almost always. Information about specific stimulus properties can deviate from the truth and therefore 'lose information'.

**Why some raw estimates rise anyway.** Raw estimates go up in 15 of the 45 step × variable cases. A rise is impossible for the true value(according to the DPI), and this is because our MLP works like this: given activations of a specific layer, what is the probability of a correct answer? There is no inherent restriction that that probability must be lower than the previous layer. There's rule on this, so sometimes more 'readable' layers give higher probability predictions, not following DPI.

**The fix: measure loss as growing uncertainty (nested conditional entropy).** The information lost at a step is how much the uncertainty about Y grows from one layer to the next:

> information lost = H(Y | next layer) − H(Y | this layer)

H(Y | layer) is the conditional entropy: the uncertainty about Y that is left after looking at the layer, measured as the decoder's held-out cross-entropy in bits. The estimate is built backwards, from the outputs to the pixels. Each layer's decoder can choose from:
- its own linear and MLP decoders;
- "run the rest of the network, then use a later layer's decoder" (always a valid way to read this layer, because the later layer is computed from it);
- any mix of these (weights on a 0.1 grid).

The choice is made on validation images, never on the test images. Because each layer's options include everything its later layers can do, a layer can never come out more uncertain than the layer after it, so the information cannot rise downstream. This follows from how the decoders are defined; nothing is corrected afterwards.

Checked on the data: on the validation images the information rises in 0 of 45 cases. On the test images it rises in 6 cases, by at most 0.004 bits, far below the 0.007–0.03 bits that refitting a decoder moves an estimate, so those are noise and show as 0.00 below.

**Why not plain entropy?** Rounding every layer's activations inside the network and counting how many images share each code also never rises: it's a theorem, because each rounded layer is an exact function of the one before. But with 64 numbers per layer almost every image gets its own code. So every hidden layer looks like it knows everything (3.32 bits of digit, 4.00 bits of rotation), and loss only shows at the outputs. Coarser rounding doesn't help; it just breaks the network (digit accuracy falls to 75%, then 44%). That's why the uncertainty is measured with decoders.

### Results
The y axis here is simply:information=uncertainty before looking-uncertainty left after looking. Essentially, higher bits=more information preserved, and vice versa
Information along each path, from the pixels to each head's output:

![Information along each path](info-transform-results/figures/information_paths.png)

**Information per layer**, in bits (nested estimate). The maxima are 3.32 for digit, 1.00 for parity and 4.00 for rotation. The last column is the linear decoder's digit estimate (usable information).

| Layer | Digit | Parity | Rotation | Digit, linear decoder |
|---|---:|---:|---:|---:|
| Input | 3.00 | 0.85 | 2.79 | 1.15 |
| S0 | 3.00 | 0.85 | 2.57 | 2.19 |
| S1 | 3.00 | 0.85 | 2.49 | 2.62 |
| S2 | 3.00 | 0.85 | 2.44 | 2.89 |
| D0 | 3.00 | 0.85 | 2.25 | 2.95 |
| D1 | 3.00 | 0.85 | 2.01 | 2.98 |
| D2 | 3.00 | 0.85 | 1.61 | 2.99 |
| D-out | 3.00 | 0.85 | 0.72 | 3.00 |
| P0 | 2.93 | 0.85 | 2.23 | 2.87 |
| P1 | 2.88 | 0.85 | 1.99 | 2.83 |
| P2 | 2.82 | 0.85 | 1.63 | 2.77 |
| P-out | 1.13 | 0.85 | 0.16 | 1.02 |
| R0 | 2.19 | 0.52 | 2.36 | 1.00 |
| R1 | 1.86 | 0.35 | 2.34 | 0.46 |
| R2 | 1.71 | 0.35 | 2.34 | 0.69 |
| R-out | 0.04 | 0.00 | 2.19 | 0.01 |

**Information lost at each step**, in bits (nested estimate):

![Information lost at each step](info-transform-results/figures/steps_information_lost.png)

What the numbers say:

- **The shared trunk loses almost nothing.** Digit and parity are fully kept. Only 0.35 bits of rotation detail are lost (2.79 → 2.44). The trunk's job is making information readable: linear digit information rises from 1.15 to 2.89 bits.
- **Each head discards what its task doesn't need.** The digit head keeps all 3.00 bits of digit information and sheds 1.73 of the 2.44 bits of rotation information (71%). The rotation head keeps 2.19 of the 2.44 bits of rotation information (90%) and sheds almost all digit information (3.00 → 0.04 bits). Its first step, S2 → R0, loses 0.81 bits of digit information: the largest loss at any step before the readouts.
- **The readouts lose the most.** Squeezing 32 units into 10, 2 or 1 numbers drops 0.89 bits of rotation (D2 → D-out), 1.69 bits of digit (P2 → P-out) and 1.67 bits of digit (R2 → R-out).
- **Why digit tops out at 3.00 bits.** The plateau is 3.00 of a possible 3.32 bits because some rotated digits stay ambiguous. The network's most common errors are 7→2, 9↔4 and 3→2/5.

The three focus steps in detail:



---

## 2. Information loss as geometric and topological change

The second way of measuring loss looks at shape instead of bits. For each layer, we record what every unit outputs for every image. A layer with 64 units gives 64 numbers per image, which we treat as that image's position in a 64-dimensional space (like an (x, y) position, but with 64 coordinates). Doing this for all 6,000 test images gives each layer a cloud of 6,000 points. A step that only moves, turns or stretches the cloud keeps every image distinguishable. A step that squashes different images onto the same spot loses information.

Four tools, all from class:

| Tool | What it asks | Used on |
|---|---|---|
| PCA | How many directions does the cloud really use? We count the principal components needed to explain 90% of the variance. PCA also draws the cloud in 2-D. | Each layer |
| CKA | How similar is the overall shape before and after the step? 1 means the same shape up to rotation and scale. (Same formula as `deep-25-layer-comparison.ipynb`.) | Each step |
| Procrustes similarity | Can one rotation plus one uniform scale turn the earlier cloud into the later one? 1 means exactly. (Same formula as `rotated-MNIST-VAE.ipynb`.) | Each step |
| VAE | Squeeze the layer into 2 numbers. How much of the layer can be rebuilt from them, and what does the 2-D map look like? (The `ActivationVAE` class and training settings of `rotated-MNIST-VAE-constraints.ipynb`, with a latent of 2.) | Each layer |

CKA and Procrustes ask nearly the same question. CKA is dominated by the cloud's biggest directions, while Procrustes weighs every direction more evenly.

**Topology: what happens to the rotation "necklace".** Take one handwritten digit and rotate it 0°, 10°, …, 350°. Because 350° is next to 0°, the 36 images form a closed loop, like a necklace. A layer can do one of three things to it:
- keep it as a loop;
- crush it into a blob, so the angle can no longer be read;
- cut it open into a line, so 359° and 1° end up far apart.

We judge this from PCA and VAE pictures of the orbits, not from a number. Two things to keep in mind when reading them:
- PCA is a projection, so it can only shrink distances. A gap you see in a PCA picture is at least as big in the full layer.
- A VAE map keeps which images are grouped together, but not distances. It can make a gap look closed.

The tools were checked on point clouds with known answers:

| Test cloud | CKA | Procrustes |
|---|---:|---:|
| Rotated, scaled and shifted copy | 1.00 | 1.00 |
| One axis stretched 5x | 0.44 | 0.75 |
| Unrelated noise | 0.01 | 0.08 |

PCA finds 2, 5, 8 directions for clouds that are really 2, 5, 8-dimensional inside a 64-D space.

### Results

![Rotation orbits through the focus layers](info-transform-results/figures/orbits_focus_layers.png)

How to read this figure:
- **Top row (PCA)** and **bottom row (2-D VAE):** three 2s (blue) and three 7s (red), each traced around its necklace.
- Dot colour is the rotation angle.

![Each focus layer squeezed into 2 numbers by its VAE](info-transform-results/figures/vae_maps_focus_layers.png)

How to read this figure:
- Each dot is one held-out image, placed by that layer's 2-D VAE.
- **Top row:** coloured by digit. **Bottom row:** coloured by angle.

**Per layer**

| Layer | Units | PCA dims for 90% | Variance in top 2 PCs | 2-D VAE rebuilds |
|---|---:|---:|---:|---:|
| Input | 784 | 129 | 14% | 8% |
| S0 | 64 | 33 | 20% | 35% |
| S1 | 64 | 30 | 25% | 42% |
| S2 | 64 | 26 | 34% | 50% |
| D0 | 32 | 16 | 35% | 55% |
| D1 | 32 | 14 | 41% | 66% |
| D2 | 32 | 11 | 33% | 70% |
| D-out | 10 | 6 | 55% | 71% |
| P0 | 32 | 16 | 37% | 57% |
| P1 | 32 | 15 | 47% | 66% |
| P2 | 32 | 13 | 51% | 69% |
| P-out | 2 | 1 | 100% | — |
| R0 | 32 | 3 | 87% | 98% |
| R1 | 32 | 2 | 93% | 97% |
| R2 | 32 | 5 | 63% | 91% |
| R-out | 1 | 1 | 100% | — |

Notice the step from S2 to R0. The number of directions drops from 26 to 3, and the share of variance in the top 2 PCs jumps from 34% to 87%. That big change in dimensionality is why S2 → R0 is a focus step. Input → S0 stands out the same way: 129 → 33 directions, the biggest drop in the network. S2 → D0 changes less here (26 → 16 directions); it stands out in the per-step diagram below instead, as one of the biggest changes in CKA.

**Per step**

![How much the shape changes at each step](info-transform-results/figures/steps_geometry.png)

What the results say:

- **The trunk keeps the necklace and simplifies the cloud.**
  - The necklaces are still loops in S0 and S2, in both PCA and the VAE.
  - Input → S0 is the biggest reshaping in the trunk (CKA 0.75, Procrustes 0.69). The number of directions used drops from 129 to 33. S0 → S1 → S2 change much less (CKA 0.84 and 0.88) and go down to 26 directions.
  - Squeezed into 2 numbers, the trunk layers are organised by angle. In the VAE maps the angle colours run smoothly around a circle, while the digits are mixed. The digit is still fully there (3.00 bits, Part 1), but it needs more than 2 numbers to show.
  - A 2-D VAE rebuilds only 8% of the pixels but 50% of S2: each trunk step makes the cloud easier to squeeze.
- **The digit head crushes the necklace and sorts by digit.**
  - In D0 the 2s and 7s sit in separate blobs, and each necklace is crumpled inside its blob. The VAE map of D0 shows clear digit clusters, and the angle colours no longer form one smooth circle.
  - S2 → D0 is one of the biggest shape changes (CKA 0.61; only S2 → P0 is bigger, 0.52). The number of directions keeps falling along the head: 26 at S2, 16 at D0, 6 at D-out.
- **The rotation head flattens everything onto an angle plane and stretches the necklace open at 180°.**
  - S2 → R0 cuts the number of directions from 26 to 3. R0 and R1 are almost flat 2-D sheets: their top 2 PCs hold 87% and 93% of the variance, and a 2-D VAE rebuilds 98% and 97% of them.
  - The 2s and 7s land on top of each other, so the main directions no longer separate digits. The angle colours still run in order.
  - In the PCA picture, R0 is a V-shaped arc with 0° at the tip and both ends near 180°, far apart. Because PCA can only shrink distances, this gap at 180° is real. The VAE map still shows the angles in order around a ring, because the VAE doesn't keep distances.
  - The full cut comes at the output, which is a single number from about −180° to +180°.

### Do the two ways agree?

![Geometric change vs information loss](info-transform-results/figures/agreement_scatter.png)

Mostly not. Both agree on the biggest events: the three steps with the lowest Procrustes similarity (P2 → P-out, R2 → R-out and S2 → R0) are also the three steps that lose the most information. Beyond those, the rankings don't match: Spearman ρ = 0.16 for 1 − Procrustes and 0.05 for 1 − CKA. They disagree in two ways:

- **The shape can change a lot without losing information.** S2 → P0 is the biggest change in CKA (0.52) but loses only 0.28 bits in total. Input → S0 reshapes the cloud a lot (Procrustes 0.69) but loses only 0.22 bits. These steps rearrange information more than they throw it away.
- **Information can be lost without changing the shape.** R0 → R1 is the most similar step of all (CKA 0.96, Procrustes 0.97), yet it erases 0.33 bits of digit information. The notebook's last cell shows why. R0's top 2 PCs hold 87% of its variance, but a digit decoder on them is at chance (12%). On the other PCs (13% of the variance) it reaches 55%. The leftover digit information sits in small directions, which CKA and Procrustes barely weigh.

---

## 3. What each layer does

To describe each step as a function, we combine three things:

1. **How simple is the step?**
   - Fit the best rigid map (Procrustes: one rotation or reflection plus one uniform scale) and the best linear map from the earlier layer to the later one. Score each on held-out images (R²).
   - The real step is linear + BatchNorm + ReLU, so whatever the linear map can't explain comes from the ReLU.
   - The output steps are exactly linear, so their linear R² must be 1.00. This checks the fitting code.
2. **What does it keep and what does it drop?** The information losses from Part 1.
3. **How does the shape change?** PCA, CKA, Procrustes and the pictures from Part 2.

How to read the fits:
- High linear R² but low rigid R²: linear, but stretches some directions much more than others.
- Both high: close to a rigid change of coordinates.
- Low linear R²: the ReLU matters, so the step is nonlinear.

### Results

![How simple each step is](info-transform-results/figures/steps_simplicity.png)

<details>
<summary>Show as a table</summary>

| Step | Rigid R² | Linear R² |
|---|---:|---:|
| Input → S0 | 0.58 | 0.77 |
| S0 → S1 | 0.71 | 0.84 |
| S1 → S2 | 0.75 | 0.87 |
| S2 → D0 | 0.64 | 0.90 |
| D0 → D1 | 0.72 | 0.89 |
| D1 → D2 | 0.79 | 0.93 |
| D2 → D-out | 0.89 | 1.00 |
| S2 → P0 | 0.57 | 0.88 |
| P0 → P1 | 0.72 | 0.87 |
| P1 → P2 | 0.78 | 0.91 |
| P2 → P-out | 0.56 | 1.00 |
| S2 → R0 | 0.43 | 0.96 |
| R0 → R1 | 0.94 | 0.99 |
| R1 → R2 | 0.72 | 0.97 |
| R2 → R-out | 0.58 | 1.00 |

</details>

### The three focus steps

**Input → S0: nonlinear feature extraction.**
- It is the most nonlinear step in the network: a linear map explains 77% of S0 and a rigid map 58%.
- The number of directions drops from 129 to 33, but almost nothing is lost: 0.22 bits of rotation, with digit and parity kept. Linear digit information rises from 1.15 to 2.19 bits.
- In words: each S0 unit is a weighted sum of pixels (a template) followed by a threshold. Together they throw away pixel-level detail and re-express the image so that the digit is easier to read and the rotation necklace is a smooth loop. The step reformats information; it doesn't create any.

**S2 → D0: an uneven projection that starts to forget rotation.**
- A linear map explains 90% of the step but a rigid one only 64%: it is mostly linear, but stretches some directions much more than others.
- It is one of the biggest shape changes (CKA 0.61) and cuts the directions from 26 to 16.
- It keeps all digit and parity information and drops 0.19 bits of rotation. The later digit-head steps drop 0.24, 0.41 and 0.89 bits more.
- In words: stretch the directions that separate digits and squash the rotation necklace. This is the start of a *quotient map*, which sends a glyph and all its rotated copies to the same point. That is why the necklaces end up crumpled inside digit blobs.

**S2 → R0: a flattening projection onto an angle plane that forgets the digit.**
- It is highly linear (linear R² 0.96) but the least rigid of all 15 steps (0.43). It is close to one linear projection that keeps about 3 directions.
- It drops 0.81 bits of digit and 0.33 bits of parity information but only 0.08 bits of rotation.
- In words: project onto a plane where the angle is laid out the same way for every digit, so a 2 and a 7 at the same angle land in the same place, and stretch the necklace open at 180°. The next steps turn the plane into one number:
  - R0 → R1 is nearly rigid (rigid R² 0.94).
  - R1 → R2 spreads the arc into more directions (2 → 5).
  - R2 → R-out is a linear readout.
  
Note: S2 → P0 is a mostly linear, very uneven stretch that pulls the digits apart, squashes rotation, and drops a third of S2's directions while losing very little.
### Each step in words

| Step | What the step does | Key evidence |
|---|---|---|
| Input → S0 | Nonlinear feature extraction: thresholded templates replace raw pixels and the digit becomes easier to read | linear R² 0.77 (the most nonlinear step); dims 129 → 33; linear digit information 1.15 → 2.19 bits; rotation loss 0.22 bits |
| S0 → S1 | Near-rigid recoding | rigid R² 0.71, linear 0.84; CKA 0.84; dims 33 → 30; rotation loss 0.07 bits |
| S1 → S2 | Same as S0 → S1, slightly more linear | rigid R² 0.75, linear 0.87; CKA 0.88; dims 30 → 26; rotation loss 0.05 bits |
| S2 → D0 | Uneven projection onto digit directions; the rotation necklace starts to collapse | rigid R² 0.64, linear 0.90; CKA 0.61; dims 26 → 16; rotation loss 0.19 bits |
| D0 → D1 | Further squashing of rotation | rigid R² 0.72, linear 0.89; dims 16 → 14; rotation loss 0.24 bits |
| D1 → D2 | Further squashing of rotation | rigid R² 0.79, linear 0.93; dims 14 → 11; rotation loss 0.41 bits |
| D2 → D-out | Linear readout onto 10 digit scores | linear R² 1.00; dims 11 → 6; rotation loss 0.89 bits |
| S2 → P0 | Like S2 → D0: projection onto digit directions and collapse of rotation | rigid R² 0.57, linear 0.88; CKA 0.52 (the biggest CKA change); dims 26 → 16; rotation loss 0.21 bits |
| P0 → P1 | Squashes rotation; digits of the same parity start to merge | digit loss 0.05 bits while parity is kept; rotation loss 0.25 bits |
| P1 → P2 | Continues the same | digit loss 0.07 bits; rotation loss 0.35 bits |
| P2 → P-out | Linear readout onto 2 parity scores; merges digits of the same parity | linear R² 1.00; Procrustes 0.60; digit loss 1.69 bits; parity kept |
| S2 → R0 | Low-rank linear projection onto an angle plane shared by all digits; stretches the necklace open at 180° | linear R² 0.96 vs rigid 0.43; dims 26 → 3; digit loss 0.81 bits |
| R0 → R1 | Near-rigid change of coordinates that erases the leftover digit information | rigid R² 0.94, linear 0.99; CKA 0.96; digit loss 0.33 bits |
| R1 → R2 | Spreads the arc back into more directions; rotation fully kept | dims 2 → 5; linear R² 0.97; rotation loss 0.00 bits |
| R2 → R-out | Linear projection of the arc onto one number from about −180° to +180° | linear R² 1.00; digit loss 1.67 bits; 2.19 bits of rotation kept |

In the parity head, parity information stays constant while digit information falls. Since I(T; digit) = I(T; parity) + I(T; digit | parity), the digit information lost there is information about *which* odd or even digit it is.

**In one sentence per part:** the trunk tidies up, the digit head forgets rotation, and the rotation head forgets the digit and stretches the circle open. Information is lost mostly where a head throws away what its task doesn't need.

---

## Files

| File | Contents |
|---|---|
| `layer-information-and-transformations.ipynb` | All code and outputs |
| `info-transform-results/mi_per_layer.csv` | Information estimates per layer, variable and decoder, with 95% intervals |
| `info-transform-results/mi_nested_per_layer.csv` | Nested conditional-entropy estimate per layer and variable, with 95% intervals and the decoder mix chosen |
| `info-transform-results/mi_per_pair.csv` | Information change and nested-estimate loss per step |
| `info-transform-results/geometry_per_layer.csv` | PCA dimensions, top-2 PC share and 2-D VAE fit per layer |
| `info-transform-results/geometry_per_pair.csv` | CKA, Procrustes similarity and change in PCA dimensions per step |
| `info-transform-results/function_per_pair.csv` | Rigid (Procrustes) and linear fits per step |
| `info-transform-results/figures/` | The figures in this README. The three in Part 2 are saved by the notebook. `probability_to_bits.png`, `information_paths.png` and the three `steps_*.png` diagrams were drawn separately from the saved CSVs, and `network_layers.png` by hand. |

---

## 4. Relating population representations to tuning

The cells reuse Lyn's `tuning_stats` function, copied unchanged, so "tuning" means exactly what it means in her Tasks 1–3. They also use your notebook's held-out images. I measure how strongly a unit is tuned as **η²**: the share of the unit's variance that its tuning curve explains. It's calculated from Lyn's ANOVA F, and unlike F it can be compared between digit and angle.

**1. Tuning catalogue (cell 25).** A unit counts as tuned if η² ≥ 0.3.

| Layer | Digit-tuned units | Angle-tuned units | Population info (bits) |
|---|---|---|---|
| S2 | 8 of 64 | 29 of 64 | 3.00 digit, 2.44 rotation |
| D2 | 32 of 32 | 0 | 3.00 digit, 1.61 rotation |
| R0 | 0 | 32 of 32 | 2.19 digit, 2.36 rotation |

No unit anywhere is tuned to both. The mismatches are the interesting part. S2 holds the full 3.00 bits of digit information even though only 8 units are visibly digit-tuned. R0 still holds 2.19 bits of digit information with zero digit-tuned units. So some information never shows up in single-unit tuning curves.

![Each unit's digit and angle tuning in the focus layers](info-transform-results/figures/tuning_units_focus_layers.png)

**2. Tuning explains about 75–80% of the population's shape (cell 27).** I replaced every unit's response with its tuning-curve value and compared that "tuning-only" population with the real one using CKA:

| Layer | Digit + angle tuning | Driven by |
|---|---|---|
| Input | 0.46 | — |
| S2 | 0.76 | angle (0.65 vs 0.28 for digit) |
| D and P heads | 0.75–0.83 | digit |
| R head | ~0.77 | angle |

The rest (about 20–25%) is handwriting style, which neither tuning curve describes. This matches the VAE maps from Part 2: the trunk is organised by angle, the digit head clusters by digit, and the rotation head is organised by angle.

![How much of each layer's population geometry its tuning curves reproduce](info-transform-results/figures/tuning_explains_population.png)

**3. Single units explain the necklace shapes (cell 28).** This is the strongest link:
- **S2 is a ring.** Its PC1 and PC2 follow angle like sine and cosine, and its units' preferred angles are spread around the whole circle.
- **D0 crushes the loop.** Its top PCs follow the digit and are flat across angle, and only 5 of its 32 units are still angle-tuned.
- **R0 is cut at 180°.** Its units split into two groups, preferring about 130° and about 250°, on either side of 180°. For 25 of its 32 units (78%) the tuning curve changes most steeply within 30° of 180°, against 21% expected by chance. In R1 it's 91%. So the population's cut at 180° is built from single units whose responses jump at 180°.

![Tuning curves of the top PCs and the units' preferred angles in S2, D0 and R0](info-transform-results/figures/tuning_pca_axes.png)

**4. Distributed versus concentrated (cell 29).** This counts how many of the most-tuned units a decoder needs to reach 90% of the information:
- **Digit:** D2 needs 8 units, but S2 needs 32. In the trunk the digit is spread across many weakly tuned units; in the digit head it's carried by dedicated digit units.
- **Rotation:** R0 needs 8 units and S2 needs 16, so rotation is fairly compact in both.

![Information decoded from the k most-tuned units](info-transform-results/figures/tuning_topk_decoding.png)

**Overall:** the population's shape follows its units' tuning. When most units are tuned to something, the population's main axes and shape are organised by it. Information that tuning curves don't show, like the digit in the trunk or the leftover digit in R0, is spread thinly across many units and small directions. That fits the R0 finding from Part 2.
