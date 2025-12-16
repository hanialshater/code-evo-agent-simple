#!/usr/bin/env python3
"""
Gen2 Agent 1: Advanced Multi-Start Layering Strategy
Building on Gen1's diagonal layering success with 8 diverse initialization patterns.
Target: Beat 99.42% from Gen1 Agent 3
"""

import json
import numpy as np
from scipy.optimize import minimize, NonlinearConstraint
import time

NUM_CIRCLES = 26
AGENT_NAME = "agent_1"


def to_params(circles):
    """Convert circles list to flat parameter array."""
    return np.array([v for x, y, r in circles for v in (x, y, r)])


def from_params(params):
    """Convert flat parameter array to circles list."""
    return [(params[i*3], params[i*3+1], params[i*3+2]) for i in range(NUM_CIRCLES)]


def bounds_constraint(params):
    """Boundary constraints: circles must stay inside [0,1]×[0,1]."""
    circles = from_params(params)
    c = []
    for x, y, r in circles:
        c.extend([x-r, 1-x-r, y-r, 1-y-r])
    return np.array(c)


def overlap_constraint(params):
    """Non-overlap constraints: distance >= r1 + r2 for all pairs."""
    circles = from_params(params)
    c = []
    eps = 1e-7
    for i in range(len(circles)):
        for j in range(i+1, len(circles)):
            x1, y1, r1 = circles[i]
            x2, y2, r2 = circles[j]
            dist = np.sqrt((x1-x2)**2 + (y1-y2)**2)
            c.append(dist - (r1+r2) - eps)
    return np.array(c)


def objective(params):
    """Objective: maximize sum of radii (minimize negative sum)."""
    return -sum(r for _, _, r in from_params(params))


def remove_overlaps(circles, max_iterations=150):
    """Remove overlaps by shrinking radii and adjusting positions smartly."""
    circles = [list(c) for c in circles]

    for iteration in range(max_iterations):
        overlap_found = False
        max_overlap = 0

        # Check and fix overlaps
        for i in range(len(circles)):
            for j in range(i+1, len(circles)):
                x1, y1, r1 = circles[i]
                x2, y2, r2 = circles[j]
                dist = np.sqrt((x1-x2)**2 + (y1-y2)**2)
                min_dist = r1 + r2

                if dist < min_dist:
                    overlap = min_dist - dist
                    overlap_found = True
                    max_overlap = max(max_overlap, overlap)

                    # Adaptive shrinking based on overlap severity
                    if overlap > 0.01:
                        shrink = 0.96  # Aggressive shrink for large overlaps
                    else:
                        shrink = 0.98  # Gentle shrink for small overlaps

                    circles[i][2] *= shrink
                    circles[j][2] *= shrink

        # Enforce boundary constraints
        for i in range(len(circles)):
            x, y, r = circles[i]
            max_r = min(x, 1-x, y, 1-y)
            if r > max_r:
                circles[i][2] = max_r * 0.99
            circles[i][2] = max(circles[i][2], 0.01)

        # Early exit if converged
        if not overlap_found or max_overlap < 1e-6:
            break

    return [tuple(c) for c in circles]


def slsqp_refine(init_circles, maxiter=300):
    """Refine solution using SLSQP optimization with tight convergence."""
    try:
        result = minimize(
            objective,
            to_params(init_circles),
            method='SLSQP',
            bounds=[(0, 1), (0, 1), (0.01, 0.15)] * NUM_CIRCLES,
            constraints=[
                NonlinearConstraint(bounds_constraint, 0, np.inf),
                NonlinearConstraint(overlap_constraint, 0, np.inf)
            ],
            options={'maxiter': maxiter, 'ftol': 1e-10, 'eps': 1e-8}
        )

        if result.success or result.status == 0:
            return from_params(result.x), -result.fun
        else:
            # Return init if optimization failed
            return init_circles, sum(r for _, _, r in init_circles)
    except:
        return init_circles, sum(r for _, _, r in init_circles)


def diagonal_layering():
    """Enhanced diagonal layering pattern (Gen1 winner improved)."""
    circles = []

    # Main diagonal layers with optimized spacing
    layers = [
        (0.08, 1),   # Corner
        (0.17, 3),   # Near corner
        (0.30, 4),   # Mid-inner
        (0.45, 4),   # Mid-outer
        (0.60, 3),   # Outer
        (0.75, 2),   # Far outer
    ]

    for offset, count in layers:
        for i in range(count):
            if len(circles) >= NUM_CIRCLES:
                break
            t = (i + 0.5) / count
            x = offset + t * (1 - 2*offset)
            y = offset + t * (1 - 2*offset)
            # Vary radius slightly based on position
            r = 0.065 if offset < 0.4 else 0.055
            circles.append((x, y, r))

    # Fill remaining with strategic placement
    while len(circles) < NUM_CIRCLES:
        if len(circles) == NUM_CIRCLES - 1:
            circles.append((0.5, 0.5, 0.04))
        else:
            # Add near edges
            pos = len(circles) % 4
            if pos == 0:
                circles.append((0.15, 0.5, 0.04))
            elif pos == 1:
                circles.append((0.85, 0.5, 0.04))
            elif pos == 2:
                circles.append((0.5, 0.15, 0.04))
            else:
                circles.append((0.5, 0.85, 0.04))

    return circles[:NUM_CIRCLES]


def horizontal_layering():
    """Horizontal layering pattern."""
    circles = []
    n_rows = 6

    for row in range(n_rows):
        y = (row + 0.5) / n_rows
        n_in_row = 4 + (row % 2)

        for i in range(n_in_row):
            if len(circles) >= NUM_CIRCLES:
                break
            x = (i + 0.5) / n_in_row
            r = 0.06
            circles.append((x, y, r))

    while len(circles) < NUM_CIRCLES:
        circles.append((0.5, 0.5, 0.03))

    return circles[:NUM_CIRCLES]


def vertical_layering():
    """Vertical layering pattern."""
    circles = []
    n_cols = 6

    for col in range(n_cols):
        x = (col + 0.5) / n_cols
        n_in_col = 4 + (col % 2)

        for i in range(n_in_col):
            if len(circles) >= NUM_CIRCLES:
                break
            y = (i + 0.5) / n_in_col
            r = 0.06
            circles.append((x, y, r))

    while len(circles) < NUM_CIRCLES:
        circles.append((0.5, 0.5, 0.03))

    return circles[:NUM_CIRCLES]


def hexagonal_inspired():
    """Enhanced hexagonal-inspired packing pattern."""
    circles = []

    # Hexagonal close-packing with optimal spacing
    # sqrt(3)/2 ≈ 0.866 is the optimal row spacing for hexagonal packing
    rows = [
        (0.10, 5, 0.00),   # Bottom row, no offset
        (0.24, 4, 0.10),   # Second row, offset
        (0.38, 5, 0.00),   # Third row
        (0.52, 4, 0.10),   # Fourth row, offset
        (0.66, 5, 0.00),   # Fifth row
        (0.80, 4, 0.10),   # Top row, offset
    ]

    for y, n_in_row, x_offset in rows:
        for i in range(n_in_row):
            if len(circles) >= NUM_CIRCLES:
                break
            if n_in_row == 4:
                x = x_offset + 0.15 + i * 0.20
            else:
                x = x_offset + 0.10 + i * 0.20
            r = 0.065
            circles.append((x, y, r))

    # Fill remaining
    while len(circles) < NUM_CIRCLES:
        circles.append((0.5, 0.5, 0.03))

    return circles[:NUM_CIRCLES]


def corner_emphasis():
    """Corner-emphasis pattern with radial expansion."""
    circles = []

    # Place larger circles in corners
    corners = [(0.15, 0.15), (0.85, 0.15), (0.15, 0.85), (0.85, 0.85)]
    for x, y in corners:
        circles.append((x, y, 0.08))

    # Center circle
    circles.append((0.5, 0.5, 0.08))

    # Fill remaining with grid
    grid_size = 5
    for i in range(grid_size):
        for j in range(grid_size):
            if len(circles) >= NUM_CIRCLES:
                break
            if (i, j) in [(0, 0), (4, 0), (0, 4), (4, 4), (2, 2)]:
                continue
            x = (i + 0.5) / grid_size
            y = (j + 0.5) / grid_size
            r = 0.05
            circles.append((x, y, r))

    while len(circles) < NUM_CIRCLES:
        circles.append((0.3, 0.3, 0.03))

    return circles[:NUM_CIRCLES]


def spiral_pattern():
    """Spiral pattern from center."""
    circles = []

    for i in range(NUM_CIRCLES):
        angle = i * 2.4  # Golden angle approximation
        radius = 0.3 * np.sqrt(i / NUM_CIRCLES)
        x = 0.5 + radius * np.cos(angle)
        y = 0.5 + radius * np.sin(angle)
        x = max(0.1, min(0.9, x))
        y = max(0.1, min(0.9, y))
        r = 0.06
        circles.append((x, y, r))

    return circles


def dense_grid():
    """Dense grid pattern."""
    circles = []
    grid_size = 6

    for i in range(grid_size):
        for j in range(grid_size):
            if len(circles) >= NUM_CIRCLES:
                break
            x = (i + 0.5) / grid_size
            y = (j + 0.5) / grid_size
            r = 0.065
            circles.append((x, y, r))

    while len(circles) < NUM_CIRCLES:
        circles.append((0.5, 0.5, 0.03))

    return circles[:NUM_CIRCLES]


def optimized_custom():
    """Custom optimized pattern - anti-diagonal layering."""
    circles = []

    # Anti-diagonal layers (top-left to bottom-right)
    n_diagonals = 8
    for diag in range(n_diagonals):
        offset = diag / n_diagonals
        n_circles_in_diag = max(1, 4 - abs(diag - 3))

        for i in range(n_circles_in_diag):
            if len(circles) >= NUM_CIRCLES:
                break
            t = (i + 0.5) / max(n_circles_in_diag, 1)
            x = offset + t * (1 - 2*offset)
            y = (1 - offset) - t * (1 - 2*offset)
            r = 0.06
            circles.append((x, y, r))

    while len(circles) < NUM_CIRCLES:
        circles.append((0.5, 0.5, 0.03))

    return circles[:NUM_CIRCLES]


def main():
    start_time = time.time()

    # Test 8 diverse initialization patterns
    # Focus more iterations on proven patterns (diagonal, hexagonal)
    patterns = [
        ("diagonal", diagonal_layering, 350),
        ("hexagonal", hexagonal_inspired, 340),
        ("corner_emphasis", corner_emphasis, 330),
        ("anti_diagonal", optimized_custom, 330),
        ("horizontal", horizontal_layering, 320),
        ("vertical", vertical_layering, 320),
        ("dense_grid", dense_grid, 310),
        ("spiral", spiral_pattern, 300),
    ]

    best_solution = None
    best_score = 0

    for name, pattern_func, maxiter in patterns:
        # Initialize
        init_circles = pattern_func()

        # Remove overlaps
        init_circles = remove_overlaps(init_circles)

        # SLSQP refinement
        refined_circles, score = slsqp_refine(init_circles, maxiter=maxiter)

        # Track best
        if score > best_score:
            best_score = score
            best_solution = refined_circles

        # Time check - leave time for final polish
        if time.time() - start_time > 12:
            break

    # Multiple polish passes on winner (if time permits)
    if time.time() - start_time < 13.5 and best_solution:
        # First polish pass
        polished, polish_score = slsqp_refine(best_solution, maxiter=250)
        if polish_score > best_score:
            best_solution = polished
            best_score = polish_score

        # Second polish pass if time remains
        if time.time() - start_time < 14:
            polished2, polish_score2 = slsqp_refine(best_solution, maxiter=150)
            if polish_score2 > best_score:
                best_solution = polished2
                best_score = polish_score2

    # Format output
    result = {
        "agent": AGENT_NAME,
        "circles": [[x, y, r] for x, y, r in best_solution],
        "num_circles": NUM_CIRCLES,
        "score": round(best_score, 6)
    }

    print(json.dumps(result))


if __name__ == "__main__":
    main()
