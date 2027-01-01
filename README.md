# Gliders on Curved Surfaces

How does a Lenia glider move when the space it lives in is curved?

A point moving freely on a curved surface follows a geodesic. A glider is not a point: it has a size and a shape, so different parts of its body sit on differently curved ground. This project sends a single glider over a smooth bump and measures how far its path departs from the geodesic, and how that departure depends on the glider's size relative to the bump.

<img src="results/step2/over_the_bump_plain_grid.gif" width="49%" alt="Plain kernel: the glider follows the dashed geodesic over the bump"> <img src="results/step2/over_the_bump_normalised_grid.gif" width="49%" alt="Kernel normalised at each point: the glider swerves over the top, away from the dashed geodesic">

**Status: steps 1 and 2 are done.** For one glider size (`R / sigma = 1/4`), the glider follows the geodesic to within about one degree, and the small remainder is systematic. Dividing the kernel by its local mass, so that it adds up to one everywhere, changes the picture completely: the glider then turns up to 66 degrees more than the geodesic.

## Setup

- **Model:** Asymptotic Lenia, a single scalar field with an isotropic kernel and no clipping. The first test glider is the known one studied by Kojima et al. (2025).
- **Surface:** the bell-shaped bump used by Horibe et al. (2019), `z = h * exp(-r^2 / sigma^2)`. At `h = 0` it is a flat plane, so every run has a flat control.
- **Baseline:** the geodesic with the same starting point and direction.
- **Varied:** bump steepness `h / sigma`, offset of the incoming path `b / sigma`, and relative size `R / sigma`, where `R` is the kernel radius.
- **Measured:** deflection angle, speed along the surface, and whether the glider survives.

## Roadmap

- [x] **1. Flat plane.** Reproduce the glider, run it in 6–8 directions, and measure how much the grid alone bends its path.
- [x] **2. One bump.** Scan the offset at fixed steepness and plot the glider's deflection against the geodesic's. Run with and without pointwise kernel normalisation.
- [ ] **3. Size.** Keep the steepness fixed, rescale the bump, and measure how the departure from the geodesic changes with `R / sigma`.
- [ ] **4. Explanation.** Look for a reduced equation of motion (position and heading) that reproduces the measurements.

Possible later directions, depending on the results: several gliders over one bump, closed surfaces such as the torus and the sphere, and fields with an internal direction.

If the glider turns out to follow the geodesic within the error measured in step 1, that will be reported as the result.

## Step 1: flat plane

On a flat plane the glider should never turn, so any change of heading is numerical error. Nine launch directions, about 60 R of travel each:

![Glider, heading drift on the grid, and response to a kick](results/step1/flat_plane.png)

Worst change of heading, in degrees:

| Kernel sampling | R = 18 px | R = 36 px | R = 72 px |
|---|---|---|---|
| One sample per pixel | 11.0 | 3.1 | 0.60 |
| Pixel average | 2.2 | 0.19 | 0.032 |
| Pixel average, blur undone | 0.74 | 0.12 | 0.029 |

- **The drift comes from how the kernel is sampled.** With an exactly isotropic kernel it falls below 0.0001 degrees. That kernel only works on a flat periodic plane. Averaging over pixels also blurs the kernel slightly, and on a slope the blur is stronger, which bends the path on its own. The curved runs therefore use pixel averages with the blur undone (last row).
- **Time step, integration scheme and box size hardly matter for the heading.** Halving the time step, switching from Euler to RK4, or enlarging the box by half changes the 0.19-degree drift by at most 0.02 degrees. The speed does depend on the time step: RK4 gives a value 1.3% lower than Euler at `dt = 0.1`.
- **The glider has no preferred heading.** After a one-sided kick it turns by a fixed angle within about 2 R and then goes straight.

The glider moves at 3.38 pixels per time unit at R = 36, in agreement with the value of about 3.4 given by Kojima et al. Their paper prints the target function as `2 exp(...) - 1`; their notebook uses `exp(...)`, and so does this code.

## Step 2: one bump

The glider starts on flat ground and crosses a bump of height `h = sigma / 2` or `h = sigma`, with its path offset by `b` from the line through the top. Its turn is compared with the turn of a geodesic launched from the same place. The kernel is used in two versions:

- **Plain:** the same kernel everywhere, as a function of distance along the surface. Near the top there is less surface within reach, so the kernel adds up to slightly less than one (1.9% less at `h = sigma`).
- **Normalised at each point:** the same, divided by what it adds up to at that point.

![Both versions crossing the same bump](results/step2/side_by_side.gif)

![Paths, turn angles, and departures from the geodesic](results/step2/one_bump.png)

**The plain kernel almost follows the geodesic.** At `h = sigma` the geodesic turns by up to 38 degrees, and the glider departs from it by about 1 degree at most. At `h = sigma / 2` the largest departure is 0.34 degrees.

**The small departure follows a simple rule.** To lowest order, a mirror-symmetric body of size `R` can only steer in proportion to the sideways gradient of the Gaussian curvature `K`, at a rate `c R^2 dK/dn`. Fitting the single number `c` to the lower bump (`c = -0.058`, misfit 0.012 degrees rms) predicts the departures on the higher bump to 0.08 degrees rms; without this term the misfit there is 0.5 degrees. The negative sign means that the glider turns a little less towards the top than a point would. The rule is not exact: close to the top it predicts too much (1.17 degrees against 0.88 measured on the finest grid at `h = sigma`, `b = 0.2 sigma`). That the effect grows as `R^2` is an assumption here, because only one size has been scanned; step 3 tests it.

**The coefficient can be computed from the flat glider, without fitting.** First-order perturbation theory around the glider on a plane gives `c = -0.065`, close to the fitted `-0.058`. It is small because two larger effects nearly cancel: on the more curved side there is less surface (`-0.41`), but distances are also shorter (`+0.34`). For the normalised kernel the same calculation gives `+3.08`; the fit to the lower bump gives `+2.7`, and `+2.9` when the glider is half as large relative to the bump. See `experiments/steering_coefficient.py`.

**Normalising at each point acts like a lens.** The division multiplies the glider's input by a gain that peaks at the top. At `h = sigma` the glider turns by up to 103 degrees where the geodesic turns by 37. Applying the same gain on a completely flat plane (dotted lines) gives nearly the same extra turn: within 1 degree out of 17 at `h = sigma / 2`, and within 9 degrees out of 66 at `h = sigma`. Most of this departure therefore comes from the choice of kernel, not from the glider's response to curved space.

**The speed barely changes with the plain kernel.** It drops by 0.65% at the top of the higher bump. With the normalised kernel it rises by 4% on the way up and falls by 2% on the way down. Every glider survived the crossing.

![Speed along the surface](results/step2/speed.png)

**How far to trust the numbers.** With the plain kernel, every check moved the turn angle by about 0.1 degrees or less: finer grids (`R` = 54 and 72 pixels, at up to four offsets), half the time step, and three other approach directions relative to the grid (at `b` = 0.3 and 0.9 `sigma`). The largest departure settles as the grid is refined: 1.15, 1.08, 1.01 and 0.99 degrees at `R` = 27, 36, 54 and 72 pixels (`h = sigma`, `b = 0.3 sigma`). The coarsest grid (`R` = 27) differs from `R` = 36 by up to 0.25 degrees. Departures below 0.1 degrees are therefore not distinguishable from zero. With the normalised kernel the turn is uncertain by up to about 1 degree, against departures of tens of degrees. All of this is for one glider and one relative size.

## Running it

```bash
pip install -r requirements.txt
python3 -m unittest discover tests
python3 experiments/step1_flat_plane.py
python3 experiments/plot_step1.py
python3 experiments/step2_one_bump.py scan
python3 experiments/step2_one_bump.py checks
python3 experiments/step2_one_bump.py finest
python3 experiments/gain_step2.py
python3 experiments/speed_step2.py
python3 experiments/steering_coefficient.py
python3 experiments/plot_step2.py
python3 experiments/animate_step2.py
```

The curved simulator has a small C core that is compiled on first use, so a C compiler is needed. Everything runs on a laptop CPU; on an 8-core M1 Pro the scan takes about 10 minutes, the checks about 12 minutes, the finest grids about 25 minutes, and the latter need about 6 GB of memory.

## Related work

- K. Horibe, K. Hironaka, K. Matsushita, K. Fujimoto. *Curved surface geometry-induced topological change of an excitable planar wave.* Chaos 29, 093120 (2019). [arXiv:1905.02927](https://arxiv.org/abs/1905.02927)
- R. Martin, D. J. Chappell, N. Chuzhanova, J. J. Crofts. *A numerical simulation of neural fields on curved geometries.* Journal of Computational Neuroscience 45, 133–145 (2018). [PMC6208890](https://pmc.ncbi.nlm.nih.gov/articles/PMC6208890/)
- S. B. Shaw, Z. P. Kilpatrick, D. Avitabile. *Radial Basis Function Techniques for Neural Field Models on Surfaces.* (2025). [arXiv:2504.13379](https://arxiv.org/abs/2504.13379)
- H. Kojima, I. Yevenko, T. Ikegami. *The Glider Equation for Asymptotic Lenia.* (2025). [arXiv:2508.04167](https://arxiv.org/abs/2508.04167)
- H. Kojima, T. Ikegami. *Implementation of Lenia as a Reaction-Diffusion System.* ALIFE 2023. [arXiv:2305.13784](https://arxiv.org/abs/2305.13784)

## License

MIT
