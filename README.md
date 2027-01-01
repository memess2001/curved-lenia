# Gliders on Curved Surfaces

How does a Lenia glider move when the space it lives in is curved?

A point moving freely on a curved surface follows a geodesic. A glider is not a point: it has a size and a shape, so different parts of its body sit on differently curved ground. This project sends a single glider over a smooth bump and measures how far its path departs from the geodesic, and how that departure depends on the glider's size relative to the bump.

**Status: just started. There are no results yet.**

## Setup

- **Model:** Asymptotic Lenia, a single scalar field with an isotropic kernel and no clipping. The first test glider is the known one studied by Kojima et al. (2025).
- **Surface:** the bell-shaped bump used by Horibe et al. (2019), `z = h * exp(-r^2 / sigma^2)`. At `h = 0` it is a flat plane, so every run has a flat control.
- **Baseline:** the geodesic with the same starting point and direction.
- **Varied:** bump steepness `h / sigma`, offset of the incoming path `b / sigma`, and relative size `R / sigma`, where `R` is the kernel radius.
- **Measured:** deflection angle, speed along the surface, and whether the glider survives.

## Roadmap

- [ ] **1. Flat plane.** Reproduce the glider, run it in 6–8 directions, and measure how much the grid alone bends its path.
- [ ] **2. One bump.** Scan the offset at fixed steepness and plot the glider's deflection against the geodesic's. Run with and without pointwise kernel normalisation.
- [ ] **3. Size.** Keep the steepness fixed, rescale the bump, and measure how the departure from the geodesic changes with `R / sigma`.
- [ ] **4. Explanation.** Look for a reduced equation of motion (position and heading) that reproduces the measurements.

Possible later directions, depending on the results: several gliders over one bump, closed surfaces such as the torus and the sphere, and fields with an internal direction.

If the glider turns out to follow the geodesic within the error measured in step 1, that will be reported as the result.

## Related work

- K. Horibe, K. Hironaka, K. Matsushita, K. Fujimoto. *Curved surface geometry-induced topological change of an excitable planar wave.* Chaos 29, 093120 (2019). [arXiv:1905.02927](https://arxiv.org/abs/1905.02927)
- R. Martin, D. J. Chappell, N. Chuzhanova, J. J. Crofts. *A numerical simulation of neural fields on curved geometries.* Journal of Computational Neuroscience 45, 133–145 (2018). [PMC6208890](https://pmc.ncbi.nlm.nih.gov/articles/PMC6208890/)
- S. B. Shaw, Z. P. Kilpatrick, D. Avitabile. *Radial Basis Function Techniques for Neural Field Models on Surfaces.* (2025). [arXiv:2504.13379](https://arxiv.org/abs/2504.13379)
- H. Kojima, I. Yevenko, T. Ikegami. *The Glider Equation for Asymptotic Lenia.* (2025). [arXiv:2508.04167](https://arxiv.org/abs/2508.04167)
- H. Kojima, T. Ikegami. *Implementation of Lenia as a Reaction-Diffusion System.* ALIFE 2023. [arXiv:2305.13784](https://arxiv.org/abs/2305.13784)

## License

MIT
