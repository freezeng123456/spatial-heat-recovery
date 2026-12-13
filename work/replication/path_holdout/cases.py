"""Physical conductivities sampled on interior faces and shared residuals at cell centres.

Each conductivity is fixed on [0,1].  The nonnegative integer seed chooses only
the residuals. Reusing it on finer grids resamples the same three functions.
"""
import numpy as np


def fields(seed, n):
    """Return a list of {name, edges, residual, note} for an n-cell Neumann path."""
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("n must be an integer >= 2")
    x = np.arange(1, n, dtype=float) / n
    z = (np.arange(n, dtype=float) + 0.5) / n
    rng = np.random.Generator(np.random.PCG64(seed))
    phase = rng.uniform(0, 2 * np.pi, 6)
    a, b, c = rng.uniform(0.72, 1.28, 3)

    def case(name, k, r, note):
        r = r - np.mean(r)
        return dict(name=name, edges=k.tolist(), residual=(r / np.linalg.norm(r)).tolist(),
                    note=note)

    # Right-continuous layers, with a thin resistive band across the sensor edge.
    cuts = [0.073, 0.229, 0.267, 0.433, 0.621, 0.681, 0.831]
    levels = np.array([1.11, 2.96, 0.31, 2.42, 1.27, 0.36, 2.85, 0.77])
    layered = levels[np.searchsorted(cuts, x, side="right")]
    r1 = (a * (z < 0.229) - b * (z >= 0.681)
          + 0.23 * np.cos(2 * np.pi * z + phase[0]) - 0.4 * z)

    # Fixed physical frequencies, with the short wavelength changing along the path.
    waves = (np.sin(2 * np.pi * (3.7 * x + 15.3 * x**2) + 0.41)
             + 0.49 * np.cos(2 * np.pi * 7.35 * x - 0.25)
             + 0.31 * np.sin(2 * np.pi * 47.2 * x))
    graded = 1.65 + 1.34 * np.tanh(2.1 * waves)
    r2 = (np.cos(np.pi * z) + 0.36 * np.sin(2 * np.pi * 9 * z + phase[1])
          + 0.22 * np.cos(2 * np.pi * 26 * z + phase[2])
          + 0.10 * np.sin(2 * np.pi * 37 * z + phase[3]))

    smooth = 1.63 + 0.78 * np.cos(np.pi * x + 0.32) + 0.43 * np.sin(2 * np.pi * x - 0.68)
    r3 = (c * np.cos(np.pi * z) + 0.27 * np.sin(2 * np.pi * z + phase[4])
          + 0.15 * np.cos(4 * np.pi * z + phase[5]))

    return [
        case("layered", layered, r1, "Right-continuous jumps with two resistive bands. The residual has two steps."),
        case("graded", graded, r2, "Chirped high-contrast layers. The residual combines long and short wavelengths."),
        case("smooth", smooth, r3, "Analytic low-frequency control. The residual is smooth."),
    ]
