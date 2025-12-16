#!/usr/bin/env python3
"""
Agent 2 Gen2: Hybrid Grid+Layers Multi-Start Approach
Strategy: Combine Agent 2's grid initialization with Agent 3's layering concepts,
using multi-start optimization with diverse hybrid patterns.

Key innovations:
1. Grid-to-Layers: Start with grid, apply layer-based adjustments
2. Layers-to-Grid: Start with layers, refine to grid-like regularity
3. Diagonal Grid: Grid with diagonal emphasis
4. Multi-phase optimization: Greedy expansion + Local search + SLSQP
5. Vary SLSQP iterations (250-350) across attempts
"""

import json
import math
import random
import numpy as np
from scipy.optimize import minimize, NonlinearConstraint

random.seed(123)
np.random.seed(123)

NUM_CIRCLES = 26


def distance(x1, y1, x2, y2):
    """Calculate Euclidean distance between two points."""
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def is_valid_circle(x, y, r, circles, idx=None, eps=1e-6):
    """Check if a circle is valid (within bounds and no overlaps)."""
    if r <= 0 or x - r < -eps or x + r > 1 + eps or y - r < -eps or y + r > 1 + eps:
        return False

    for i, (cx, cy, cr) in enumerate(circles):
        if idx is not None and i == idx:
            continue
        dist = distance(x, y, cx, cy)
        if dist < r + cr - eps:
            return False

    return True


def grid_to_layers_init():
    """
    Start with grid, then apply layer-based radius variation.
    Larger radii in center layers, smaller at edges.
    """
    circles = []

    # 6x5 grid, skip 4 corners
    rows, cols = 5, 6
    margin = 0.08
    x_spacing = (1 - 2 * margin) / (cols - 1)
    y_spacing = (1 - 2 * margin) / (rows - 1)

    positions = []
    for i in range(rows):
        for j in range(cols):
            x = margin + j * x_spacing
            y = margin + i * y_spacing
            positions.append((x, y, i))  # Include row index

    # Skip corners
    skip_indices = {0, cols-1, len(positions)-cols, len(positions)-1}

    for idx, (x, y, row) in enumerate(positions):
        if idx not in skip_indices and len(circles) < NUM_CIRCLES:
            # Layer-based radius: larger in middle rows
            if row in [2]:  # Center row
                base_r = 0.075
            elif row in [1, 3]:  # Mid rows
                base_r = 0.070
            else:  # Edge rows
                base_r = 0.065

            # Small perturbation
            x_pert = x + random.uniform(-0.008, 0.008)
            y_pert = y + random.uniform(-0.008, 0.008)
            x_pert = max(base_r, min(1 - base_r, x_pert))
            y_pert = max(base_r, min(1 - base_r, y_pert))

            circles.append([x_pert, y_pert, base_r])

    return circles


def layers_to_grid_init():
    """
    Start with horizontal layers, but arrange with grid-like regularity.
    """
    circles = []

    # Layer configs with grid-like spacing
    layer_config = [
        (4, 0.09, 0.080),   # Bottom: 4 circles
        (5, 0.25, 0.078),   # Layer 2: 5 circles
        (6, 0.41, 0.074),   # Layer 3: 6 circles (center)
        (5, 0.57, 0.078),   # Layer 4: 5 circles
        (4, 0.73, 0.080),   # Layer 5: 4 circles
        (2, 0.89, 0.075),   # Top: 2 circles
    ]

    for num_in_layer, y_center, base_r in layer_config:
        spacing = 1.0 / (num_in_layer + 1)
        for i in range(num_in_layer):
            x = spacing * (i + 1)
            # Alternate radius slightly for better packing
            r = base_r * (1.0 - 0.02 * (i % 2))
            circles.append([x, y_center, r])

    return circles


def diagonal_grid_init():
    """
    Grid with diagonal emphasis: larger circles along main diagonal.
    """
    circles = []

    rows, cols = 5, 6
    margin = 0.08
    x_spacing = (1 - 2 * margin) / (cols - 1)
    y_spacing = (1 - 2 * margin) / (rows - 1)

    positions = []
    for i in range(rows):
        for j in range(cols):
            x = margin + j * x_spacing
            y = margin + i * y_spacing
            # Distance from main diagonal (normalized)
            diag_dist = abs(x - y) / 1.414
            positions.append((x, y, diag_dist))

    skip_indices = {0, cols-1, len(positions)-cols, len(positions)-1}

    for idx, (x, y, diag_dist) in enumerate(positions):
        if idx not in skip_indices and len(circles) < NUM_CIRCLES:
            # Larger radius near diagonal
            if diag_dist < 0.15:
                base_r = 0.075
            elif diag_dist < 0.30:
                base_r = 0.070
            else:
                base_r = 0.065

            x_pert = x + random.uniform(-0.008, 0.008)
            y_pert = y + random.uniform(-0.008, 0.008)
            x_pert = max(base_r, min(1 - base_r, x_pert))
            y_pert = max(base_r, min(1 - base_r, y_pert))

            circles.append([x_pert, y_pert, base_r])

    return circles


def dense_center_grid_init():
    """
    Grid with higher density in center, lower at edges.
    """
    circles = []

    # Variable density rows
    row_config = [
        (4, 0.08, 0.072),   # Bottom
        (5, 0.24, 0.075),   # Low-mid
        (6, 0.40, 0.076),   # Center-low
        (6, 0.56, 0.076),   # Center-high
        (4, 0.72, 0.072),   # High-mid
        (1, 0.90, 0.070),   # Top
    ]

    for num_in_row, y_pos, base_r in row_config:
        spacing = 1.0 / (num_in_row + 1)
        for i in range(num_in_row):
            x = spacing * (i + 1)
            circles.append([x, y_pos, base_r])

    return circles


def expand_radii_greedy(circles, expansion_rate=0.001, max_iterations=400):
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


def local_search(circles, iterations=80):
    """Perform local search to improve packing."""
    for _ in range(iterations):
        i = random.randint(0, len(circles) - 1)
        x, y, r = circles[i]

        best_score = sum(c[2] for c in circles)
        best_config = [x, y, r]

        # Try moves
        for _ in range(12):
            dx = random.uniform(-0.025, 0.025)
            dy = random.uniform(-0.025, 0.025)
            new_x = x + dx
            new_y = y + dy

            test_r = r
            if is_valid_circle(new_x, new_y, test_r, circles, idx=i):
                # Try expanding
                for _ in range(60):
                    test_r_exp = test_r + 0.001
                    if is_valid_circle(new_x, new_y, test_r_exp, circles, idx=i):
                        test_r = test_r_exp
                    else:
                        break

                temp_circles = [c[:] for c in circles]
                temp_circles[i] = [new_x, new_y, test_r]
                temp_score = sum(c[2] for c in temp_circles)

                if temp_score > best_score:
                    best_score = temp_score
                    best_config = [new_x, new_y, test_r]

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


def validate_solution(circles, eps=1e-6):
    """Validate that solution meets all constraints."""
    if len(circles) != 26:
        return False

    # Boundary check
    for x, y, r in circles:
        if r <= 0 or x-r < -eps or x+r > 1+eps or y-r < -eps or y+r > 1+eps:
            return False

    # Overlap check
    for i in range(len(circles)):
        for j in range(i+1, len(circles)):
            x1, y1, r1 = circles[i]
            x2, y2, r2 = circles[j]
            dist = math.sqrt((x1-x2)**2 + (y1-y2)**2)
            if dist < r1 + r2 - eps:
                return False

    return True


def main():
    """Multi-start hybrid approach: test multiple initialization strategies."""

    # Define initializers with varying SLSQP iterations
    strategies = [
        ("grid_to_layers", grid_to_layers_init, 300),
        ("layers_to_grid", layers_to_grid_init, 320),
        ("diagonal_grid", diagonal_grid_init, 280),
        ("dense_center", dense_center_grid_init, 350),
    ]

    best_circles = None
    best_score = 0
    best_method = None

    for name, init_func, slsqp_iters in strategies:
        try:
            # Step 1: Initialize
            circles = init_func()

            # Step 2: Greedy expansion
            circles = expand_radii_greedy(circles, expansion_rate=0.001, max_iterations=400)

            # Step 3: Local search
            circles = local_search(circles, iterations=80)

            # Step 4: Another round of expansion
            circles = expand_radii_greedy(circles, expansion_rate=0.0005, max_iterations=250)

            # Step 5: SLSQP refinement with varying iterations
            circles = slsqp_refine(circles, maxiter=slsqp_iters)

            # Validate and score
            if validate_solution(circles):
                score = sum(c[2] for c in circles)

                if score > best_score:
                    best_score = score
                    best_circles = circles
                    best_method = f"{name}_slsqp{slsqp_iters}"
        except Exception as e:
            # Continue with other strategies if one fails
            continue

    # Fallback if nothing worked
    if best_circles is None:
        best_circles = grid_to_layers_init()
        best_score = sum(c[2] for c in best_circles)
        best_method = "fallback"

    # Output JSON
    result = {
        "agent": "agent_2",
        "circles": best_circles,
        "num_circles": len(best_circles),
        "score": round(best_score, 6),
        "method": best_method
    }

    print(json.dumps(result))


if __name__ == "__main__":
    main()
