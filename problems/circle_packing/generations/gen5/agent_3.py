#!/usr/bin/env python3
"""
Gen5 Agent 3: Random Restart with Intelligent Perturbation
Strategy: Multiple random initialization strategies + perturbation-based local search
Explores diverse regions of solution space to escape local optima found by structured methods
"""

import numpy as np
import json
import sys
import math
from scipy.optimize import minimize, NonlinearConstraint


NUM_CIRCLES = 26


def to_params(circles):
    """Convert circles list to parameter array."""
    return np.array([v for x, y, r in circles for v in (x, y, r)])


def from_params(params):
    """Convert parameter array to circles list."""
    return [(params[i*3], params[i*3+1], params[i*3+2]) for i in range(NUM_CIRCLES)]


def compute_score(circles):
    """Compute total sum of radii."""
    return sum(r for _, _, r in circles)


def validate_solution(circles, eps=1e-6):
    """Check if solution is valid."""
    if len(circles) != NUM_CIRCLES:
        return False

    # Check bounds
    for x, y, r in circles:
        if r <= 0 or x - r < -eps or x + r > 1 + eps or y - r < -eps or y + r > 1 + eps:
            return False

    # Check overlaps
    for i in range(len(circles)):
        for j in range(i + 1, len(circles)):
            x1, y1, r1 = circles[i]
            x2, y2, r2 = circles[j]
            dist = math.sqrt((x1 - x2)**2 + (y1 - y2)**2)
            if dist < r1 + r2 - eps:
                return False

    return True


def remove_overlaps_scaling(circles, max_iterations=50):
    """Remove overlaps by proportionally scaling radii."""
    circles = list(circles)

    for iteration in range(max_iterations):
        has_overlap = False

        # Find worst overlap
        max_violation = 0
        for i in range(len(circles)):
            for j in range(i + 1, len(circles)):
                x1, y1, r1 = circles[i]
                x2, y2, r2 = circles[j]
                dist = math.sqrt((x1 - x2)**2 + (y1 - y2)**2)
                violation = (r1 + r2) - dist
                if violation > max_violation:
                    max_violation = violation
                    has_overlap = True

        if not has_overlap:
            break

        # Scale down radii
        scale_factor = 0.98
        circles = [(x, y, r * scale_factor) for x, y, r in circles]

    return circles


def create_random_uniform_init(seed):
    """Random uniform circles in [0,1]×[0,1]."""
    np.random.seed(seed)
    circles = []

    for _ in range(NUM_CIRCLES):
        x = np.random.uniform(0.1, 0.9)
        y = np.random.uniform(0.1, 0.9)
        r = np.random.uniform(0.06, 0.10)
        circles.append((x, y, r))

    return remove_overlaps_scaling(circles)


def create_clustered_init(seed, num_clusters=4):
    """Random circles clustered in groups."""
    np.random.seed(seed)
    circles = []

    # Define cluster centers
    cluster_centers = [
        (0.25, 0.25),
        (0.75, 0.25),
        (0.25, 0.75),
        (0.75, 0.75)
    ][:num_clusters]

    circles_per_cluster = NUM_CIRCLES // num_clusters
    remaining = NUM_CIRCLES % num_clusters

    for i, (cx, cy) in enumerate(cluster_centers):
        count = circles_per_cluster + (1 if i < remaining else 0)

        for _ in range(count):
            # Sample around cluster center
            angle = np.random.uniform(0, 2 * np.pi)
            radius_offset = np.random.uniform(0, 0.15)
            x = cx + radius_offset * np.cos(angle)
            y = cy + radius_offset * np.sin(angle)

            # Clip to bounds
            x = np.clip(x, 0.1, 0.9)
            y = np.clip(y, 0.1, 0.9)

            r = np.random.uniform(0.06, 0.10)
            circles.append((x, y, r))

    return remove_overlaps_scaling(circles)


def create_space_filling_init(seed):
    """Space-filling random: corners + center + edges."""
    np.random.seed(seed)
    circles = []

    # Corners (4 circles)
    corner_positions = [
        (0.15, 0.15),
        (0.85, 0.15),
        (0.15, 0.85),
        (0.85, 0.85)
    ]

    for cx, cy in corner_positions:
        r = np.random.uniform(0.08, 0.11)
        circles.append((cx, cy, r))

    # Center cluster (4 circles)
    for _ in range(4):
        angle = np.random.uniform(0, 2 * np.pi)
        radius = np.random.uniform(0, 0.1)
        x = 0.5 + radius * np.cos(angle)
        y = 0.5 + radius * np.sin(angle)
        r = np.random.uniform(0.06, 0.09)
        circles.append((x, y, r))

    # Edge positions (remaining)
    remaining = NUM_CIRCLES - len(circles)

    for _ in range(remaining):
        edge = np.random.randint(0, 4)  # 0=bottom, 1=right, 2=top, 3=left

        if edge == 0:  # bottom
            x = np.random.uniform(0.2, 0.8)
            y = np.random.uniform(0.1, 0.2)
        elif edge == 1:  # right
            x = np.random.uniform(0.8, 0.9)
            y = np.random.uniform(0.2, 0.8)
        elif edge == 2:  # top
            x = np.random.uniform(0.2, 0.8)
            y = np.random.uniform(0.8, 0.9)
        else:  # left
            x = np.random.uniform(0.1, 0.2)
            y = np.random.uniform(0.2, 0.8)

        r = np.random.uniform(0.06, 0.09)
        circles.append((x, y, r))

    return remove_overlaps_scaling(circles)


def find_nearest_neighbors(circles, circle_idx, k=3):
    """Find k nearest neighbors to a given circle."""
    x0, y0, r0 = circles[circle_idx]
    distances = []

    for i, (x, y, r) in enumerate(circles):
        if i != circle_idx:
            dist = math.sqrt((x - x0)**2 + (y - y0)**2)
            distances.append((dist, i))

    distances.sort()
    return [idx for _, idx in distances[:k]]


def intelligent_perturbation(circles, num_perturb=3):
    """
    Intelligently perturb circles with most room to grow.
    Target circles with largest gaps to nearest neighbors.
    """
    circles = list(circles)

    # Find circles with largest minimum distance to neighbors
    min_gaps = []
    for i in range(len(circles)):
        neighbors = find_nearest_neighbors(circles, i, k=3)
        x, y, r = circles[i]

        min_gap = float('inf')
        for j in neighbors:
            xj, yj, rj = circles[j]
            dist = math.sqrt((x - xj)**2 + (y - yj)**2)
            gap = dist - (r + rj)
            min_gap = min(min_gap, gap)

        min_gaps.append((min_gap, i))

    # Sort by largest gap
    min_gaps.sort(reverse=True)

    # Perturb top candidates
    for _, idx in min_gaps[:num_perturb]:
        x, y, r = circles[idx]

        # Increase radius slightly
        new_r = min(r * 1.05, 0.15)

        # Ensure bounds
        new_r = min(new_r, x, 1 - x, y, 1 - y)

        circles[idx] = (x, y, new_r)

    return circles


def slsqp_optimize(init_circles, max_iter=400, ftol=1e-10):
    """Optimize using SLSQP."""

    def objective(params):
        circles = from_params(params)
        return -sum(r for _, _, r in circles)

    def bounds_constraint(params):
        circles = from_params(params)
        c = []
        for x, y, r in circles:
            c.extend([x - r, 1 - x - r, y - r, 1 - y - r])
        return np.array(c)

    def overlap_constraint(params):
        circles = from_params(params)
        c = []
        eps = 1e-7
        for i in range(len(circles)):
            for j in range(i + 1, len(circles)):
                x1, y1, r1 = circles[i]
                x2, y2, r2 = circles[j]
                dist = np.sqrt((x1 - x2)**2 + (y1 - y2)**2)
                c.append(dist - (r1 + r2) - eps)
        return np.array(c)

    x0 = to_params(init_circles)
    bounds = [(0, 1), (0, 1), (0.01, 0.15)] * NUM_CIRCLES

    try:
        result = minimize(
            objective,
            x0,
            method='SLSQP',
            bounds=bounds,
            constraints=[
                NonlinearConstraint(bounds_constraint, 0, np.inf),
                NonlinearConstraint(overlap_constraint, 0, np.inf)
            ],
            options={'maxiter': max_iter, 'ftol': ftol}
        )

        circles = from_params(result.x)
        if validate_solution(circles):
            return circles, compute_score(circles)
        else:
            return init_circles, compute_score(init_circles)
    except:
        return init_circles, compute_score(init_circles)


def run_trial_with_perturbation(init_fn, seed, trial_name):
    """
    Run a complete trial with perturbation-based local search.
    Returns (best_circles, best_score, best_variant).
    """
    # Create initial configuration
    init_circles = init_fn(seed)

    # Phase 1: Standard SLSQP optimization
    circles_opt, score_opt = slsqp_optimize(init_circles, max_iter=400, ftol=1e-10)

    best_circles = circles_opt
    best_score = score_opt
    best_variant = f"{trial_name}_original"

    # Phase 2: Intelligent perturbation + re-optimization
    try:
        perturbed = intelligent_perturbation(circles_opt, num_perturb=3)
        circles_pert, score_pert = slsqp_optimize(perturbed, max_iter=150, ftol=1e-10)

        if score_pert > best_score:
            best_circles = circles_pert
            best_score = score_pert
            best_variant = f"{trial_name}_perturbed"
    except:
        pass

    return best_circles, best_score, best_variant


def main():
    """Main execution with 6 random restart trials."""

    # Define 6 trial strategies
    trials = [
        (lambda s: create_random_uniform_init(s), 100, "uniform_1"),
        (lambda s: create_random_uniform_init(s), 200, "uniform_2"),
        (lambda s: create_clustered_init(s, num_clusters=3), 300, "clustered_3"),
        (lambda s: create_clustered_init(s, num_clusters=4), 400, "clustered_4"),
        (lambda s: create_space_filling_init(s), 500, "spacefill_1"),
        (lambda s: create_space_filling_init(s), 600, "spacefill_2"),
    ]

    best_circles = None
    best_score = 0.0
    best_trial = ""

    for init_fn, seed, trial_name in trials:
        try:
            circles, score, variant = run_trial_with_perturbation(init_fn, seed, trial_name)

            if score > best_score:
                best_score = score
                best_circles = circles
                best_trial = variant
        except:
            continue

    # Fallback
    if best_circles is None:
        init = create_random_uniform_init(42)
        best_circles, best_score = slsqp_optimize(init)
        best_trial = "fallback"

    # Prepare output
    circles_list = [[x, y, r] for x, y, r in best_circles]

    result = {
        "circles": circles_list,
        "score": round(best_score, 6),
        "agent": "agent_3",
        "best_trial": best_trial
    }

    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
