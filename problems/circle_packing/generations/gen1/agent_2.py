#!/usr/bin/env python3
"""
Agent 2: Grid-Based Initialization + Local Search + SLSQP Refinement
Strategy:
1. Initialize 26 circles on a structured 6x5 grid (skip 4 positions)
2. Add small random perturbations for exploration
3. Greedily expand radii while maintaining constraints
4. Local search: iteratively move circles and expand radii
5. Final SLSQP refinement for gradient optimization
"""

import json
import math
import random
import numpy as np
from scipy.optimize import minimize, NonlinearConstraint

random.seed(42)
np.random.seed(42)

NUM_CIRCLES = 26


def distance(x1, y1, x2, y2):
    """Calculate Euclidean distance between two points."""
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def is_valid_circle(x, y, r, circles, idx=None, eps=1e-6):
    """Check if a circle is valid (within bounds and no overlaps)."""
    # Boundary check
    if r <= 0 or x - r < -eps or x + r > 1 + eps or y - r < -eps or y + r > 1 + eps:
        return False

    # Overlap check
    for i, (cx, cy, cr) in enumerate(circles):
        if idx is not None and i == idx:
            continue
        dist = distance(x, y, cx, cy)
        if dist < r + cr - eps:
            return False

    return True


def initialize_grid():
    """Initialize circles on a 6x5 grid with small radii."""
    circles = []

    # Create 6x5 grid = 30 positions, we'll skip 4
    rows, cols = 5, 6
    margin = 0.08

    # Calculate spacing
    x_spacing = (1 - 2 * margin) / (cols - 1)
    y_spacing = (1 - 2 * margin) / (rows - 1)

    # Generate all grid positions
    positions = []
    for i in range(rows):
        for j in range(cols):
            x = margin + j * x_spacing
            y = margin + i * y_spacing
            positions.append((x, y))

    # Skip 4 positions (corners to allow larger circles in center)
    skip_indices = {0, cols-1, len(positions)-cols, len(positions)-1}

    # Initialize circles with small radii
    initial_radius = 0.04
    for i, (x, y) in enumerate(positions):
        if i not in skip_indices and len(circles) < NUM_CIRCLES:
            # Add small random perturbation
            x_pert = x + random.uniform(-0.01, 0.01)
            y_pert = y + random.uniform(-0.01, 0.01)

            # Clamp to valid range
            x_pert = max(initial_radius, min(1 - initial_radius, x_pert))
            y_pert = max(initial_radius, min(1 - initial_radius, y_pert))

            circles.append([x_pert, y_pert, initial_radius])

    return circles


def expand_radii_greedy(circles, expansion_rate=0.001, max_iterations=500):
    """Greedily expand radii while maintaining validity."""
    improved = True
    iteration = 0

    while improved and iteration < max_iterations:
        improved = False
        iteration += 1

        for i in range(len(circles)):
            x, y, r = circles[i]
            new_r = r + expansion_rate

            if is_valid_circle(x, y, new_r, circles, idx=i):
                circles[i][2] = new_r
                improved = True

    return circles


def local_search(circles, iterations=100):
    """Perform local search to improve packing."""
    for _ in range(iterations):
        # Randomly select a circle
        i = random.randint(0, len(circles) - 1)
        x, y, r = circles[i]

        # Try small moves in random directions
        best_score = sum(c[2] for c in circles)
        best_config = [x, y, r]

        for _ in range(10):
            # Random move
            dx = random.uniform(-0.02, 0.02)
            dy = random.uniform(-0.02, 0.02)
            new_x = x + dx
            new_y = y + dy

            # Try to expand after moving
            test_r = r
            if is_valid_circle(new_x, new_y, test_r, circles, idx=i):
                # Try expanding
                for expansion in range(50):
                    test_r_exp = test_r + 0.001
                    if is_valid_circle(new_x, new_y, test_r_exp, circles, idx=i):
                        test_r = test_r_exp
                    else:
                        break

                # Check if this is better
                temp_circles = [c[:] for c in circles]
                temp_circles[i] = [new_x, new_y, test_r]
                temp_score = sum(c[2] for c in temp_circles)

                if temp_score > best_score:
                    best_score = temp_score
                    best_config = [new_x, new_y, test_r]

        # Apply best found configuration
        circles[i] = best_config

    return circles


def to_params(circles):
    """Convert circles list to flat parameter array."""
    return np.array([v for x, y, r in circles for v in (x, y, r)])


def from_params(params):
    """Convert flat parameter array to circles list."""
    return [(params[i*3], params[i*3+1], params[i*3+2]) for i in range(NUM_CIRCLES)]


def bounds_constraint(params):
    """Constraint function for boundary conditions."""
    circles = from_params(params)
    c = []
    for x, y, r in circles:
        c.extend([x - r, 1 - x - r, y - r, 1 - y - r])
    return np.array(c)


def overlap_constraint(params):
    """Constraint function for non-overlapping circles."""
    circles = from_params(params)
    c = []
    eps = 1e-7
    for i in range(len(circles)):
        for j in range(i + 1, len(circles)):
            x1, y1, r1 = circles[i]
            x2, y2, r2 = circles[j]
            dist = math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
            c.append(dist - (r1 + r2) - eps)
    return np.array(c)


def objective(params):
    """Objective function: minimize negative sum of radii."""
    return -sum(r for _, _, r in from_params(params))


def slsqp_refine(circles, maxiter=300):
    """Refine solution using SLSQP gradient optimization."""
    try:
        result = minimize(
            objective,
            to_params(circles),
            method='SLSQP',
            bounds=[(0, 1), (0, 1), (0.01, 0.15)] * NUM_CIRCLES,
            constraints=[
                NonlinearConstraint(bounds_constraint, 0, np.inf),
                NonlinearConstraint(overlap_constraint, 0, np.inf)
            ],
            options={'maxiter': maxiter, 'ftol': 1e-9}
        )

        if result.success or result.status == 0:
            refined_circles = [[c[0], c[1], c[2]] for c in from_params(result.x)]
            return refined_circles
        else:
            return circles
    except Exception:
        return circles


def main():
    # Step 1: Initialize on grid
    circles = initialize_grid()

    # Step 2: Greedy radius expansion
    circles = expand_radii_greedy(circles, expansion_rate=0.001, max_iterations=500)

    # Step 3: Local search
    circles = local_search(circles, iterations=100)

    # Step 4: Another round of greedy expansion
    circles = expand_radii_greedy(circles, expansion_rate=0.0005, max_iterations=300)

    # Step 5: SLSQP refinement
    circles = slsqp_refine(circles, maxiter=300)

    # Calculate final score
    total_score = sum(c[2] for c in circles)

    # Output JSON
    result = {
        "agent": "agent_2",
        "circles": circles,
        "num_circles": len(circles),
        "score": round(total_score, 6)
    }

    print(json.dumps(result))


if __name__ == "__main__":
    main()
