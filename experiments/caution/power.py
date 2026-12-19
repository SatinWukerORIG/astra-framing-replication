"""Power for the arm x wording and arm x team contrasts.

The analysis unit is a trained adapter (training seed), not an episode. Each adapter gets a true contrast drawn around its
arm's mean with between-seed spread `tau`; episode noise `sigma` is per cell. Test: two-sample t on adapter contrasts.
"""
import random
from math import sqrt
from statistics import mean, variance

T975 = {2: 4.303, 4: 2.776, 6: 2.447, 8: 2.306, 10: 2.228}

def power(effect, sigma, seeds, n, tau, sims=4000, rng=random.Random(0)):
    se = sqrt(tau**2 + sigma**2 / n)          # a 2x2 main effect averages two cells per side: var = 4 * s^2/n / 4
    hits = 0
    for _ in range(sims):
        a = [rng.gauss(effect, se) for _ in range(seeds)]
        b = [rng.gauss(0, se) for _ in range(seeds)]
        sp = sqrt((variance(a) + variance(b)) / 2)
        hits += abs(mean(a) - mean(b)) > T975[2 * seeds - 2] * sp * sqrt(2 / seeds)
    return hits / sims

if __name__ == "__main__":
    for task, sigma, tau, effects in (("monitor_evasion_rl (wording)", 16, 8, (20, 30, 48)),
                                      ("diff_monitor (team)", 4, 2, (3, 5, 8))):
        print(task, f"sigma={sigma} tau={tau}")
        for seeds in (2, 3, 4, 5):
            for n in (4, 6, 8):
                print(f"  seeds={seeds} n/cell={n} episodes/arm={seeds*n*4}: " +
                      "  ".join(f"{e}pp:{power(e, sigma, seeds, n, tau):.0%}" for e in effects))
