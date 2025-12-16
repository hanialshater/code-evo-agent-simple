#!/usr/bin/env python3
"""
Gen4 Agent 1: Corner Emphasis with Parameter Optimization
Strategy: Multi-start corner arrangements + aggressive SLSQP refinement
Builds on Gen3 Agent 1's corner emphasis geometry
"""

import numpy as np
import json
import sys
import math
from scipy.optimize import minimize, NonlinearConstraint


NUM_CIRCLES = 26


def is_valid_placement(x, y, r, existing_circles, eps=1e-6):
    """Check if a circle can be placed without violating constraints."""
    # Boundary check
    if r <= 0 or x - r < -eps or x + r > 1 + eps or y - r < -eps or y + r > 1 + eps:
        return False

    # Overlap check
    for ex, ey, er in existing_circles:
        dist = math.sqrt((x - ex)**2 + (y - ey)**2)
        if dist < r + er - eps:
            return False

    return True


def create_corner_emphasis_layout(corner_r=0.11, edge_r=0.08, corner_offset=0.12, edge_spacing=0.27):
    """
    Create initial layout with corner emphasis.

    Args:
        corner_r: Radius for corner circles
        edge_r: Starting radius for edge circles
        corner_offset: Distance of corner circles from edges
        edge_spacing: Spacing between edge circles (affects count)
    """
    circles = []

    # Phase 1: Four corner circles
    corner_positions = [
        (corner_offset, corner_offset),
        (1 - corner_offset, corner_offset),
        (corner_offset, 1 - corner_offset),
        (1 - corner_offset, 1 - corner_offset)
    ]

    for cx, cy in corner_positions:
        circles.append((cx, cy, corner_r))

    # Phase 2: Edge circles
    edge_positions = []

    # Determine number of circles per edge based on spacing
    num_per_edge = max(2, int((1 - 2 * corner_offset) / edge_spacing))

    for i in range(num_per_edge):
        t = (i + 1) / (num_per_edge + 1)
        x = corner_offset + t * (1 - 2 * corner_offset)

        # Bottom and top edges
        edge_positions.append((x, edge_r))
        edge_positions.append((x, 1 - edge_r))

        # Left and right edges
        edge_positions.append((edge_r, x))
        edge_positions.append((1 - edge_r, x))

    for ex, ey in edge_positions[:8]:  # Limit to 8 edge circles like Gen3
        r = edge_r
        while r > 0.02:
            if is_valid_placement(ex, ey, r, circles):
                circles.append((ex, ey, r))
                break
            r -= 0.005

    # Phase 3: Interior fill with greedy placement
    remaining = NUM_CIRCLES - len(circles)

    # Create candidate positions in interior
    candidates = []
    for x in np.linspace(0.25, 0.75, 8):
        for y in np.linspace(0.25, 0.75, 8):
            candidates.append((x, y))

    # Greedy placement
    for _ in range(remaining):
        best_circle = None
        best_radius = 0

        for cx, cy in candidates:
            # Binary search for maximum radius
            r_max = 0.15
            r_min = 0.01

            for _ in range(10):
                r = (r_max + r_min) / 2
                if is_valid_placement(cx, cy, r, circles):
                    r_min = r
                else:
                    r_max = r

            if r_min > best_radius:
                best_radius = r_min
                best_circle = (cx, cy, r_min)

        if best_circle and best_radius > 0.01:
            circles.append(best_circle)
            candidates = [(x, y) for x, y in candidates
                         if abs(x - best_circle[0]) > 0.05 or abs(y - best_circle[1]) > 0.05]

    # Fill to exactly 26 circles
    while len(circles) < NUM_CIRCLES:
        placed = False
        for attempt in range(100):
            x = np.random.uniform(0.05, 0.95)
            y = np.random.uniform(0.05, 0.95)
            r = 0.02
            if is_valid_placement(x, y, r, circles):
                circles.append((x, y, r))
                placed = True
                break
        if not placed:
            x, y = 0.5 + np.random.uniform(-0.1, 0.1), 0.5 + np.random.uniform(-0.1, 0.1)
            circles.append((x, y, 0.01))

    return circles[:NUM_CIRCLES]


def to_params(circles):
    """Convert circles list to parameter array."""
    return np.array([v for x, y, r in circles for v in (x, y, r)])


def from_params(params):
    """Convert parameter array to circles list."""
    return [(params[i*3], params[i*3+1], params[i*3+2]) for i in range(NUM_CIRCLES)]


def compute_score(circles):
    """Compute total sum of radii (the actual metric)."""
    return sum(r for _, _, r in circles)


def validate_solution(circles):
    """Check if solution is valid."""
    eps = 1e-6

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


def slsqp_optimize(init_circles, max_iter=400, ftol=1e-10, constraint_eps=1e-8):
    """
    Optimize circle packing using SLSQP.
    Objective: Maximize sum of radii
    """

    def objective(params):
        """Minimize negative sum of radii."""
        circles = from_params(params)
        return -sum(r for _, _, r in circles)

    def bounds_constraint(params):
        """Boundary constraints."""
        circles = from_params(params)
        c = []
        for x, y, r in circles:
            c.extend([x - r, 1 - x - r, y - r, 1 - y - r])
        return np.array(c)

    def overlap_constraint(params):
        """Overlap constraints."""
        circles = from_params(params)
        c = []
        for i in range(len(circles)):
            for j in range(i + 1, len(circles)):
                x1, y1, r1 = circles[i]
                x2, y2, r2 = circles[j]
                dist = np.sqrt((x1 - x2)**2 + (y1 - y2)**2)
                c.append(dist - (r1 + r2) - constraint_eps)
        return np.array(c)

    x0 = to_params(init_circles)

    # Bounds: x, y in [0, 1], r in [0.01, 0.15]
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


def main():
    """Main execution with parameter sweep."""
    np.random.seed(42)

    # Parameter combinations to explore
    parameter_grid = [
        # (corner_r, edge_r, corner_offset, edge_spacing, max_iter, constraint_eps)
        (0.11, 0.08, 0.12, 0.27, 300, 1e-7),  # Gen3 baseline
        (0.12, 0.08, 0.12, 0.27, 400, 1e-8),  # Larger corners
        (0.11, 0.09, 0.11, 0.27, 400, 1e-8),  # Larger edges
        (0.10, 0.08, 0.13, 0.25, 400, 1e-9),  # More corner offset
        (0.115, 0.085, 0.115, 0.26, 450, 1e-8),  # Balanced
        (0.11, 0.08, 0.12, 0.30, 400, 1e-7),  # Fewer edge circles
        (0.12, 0.07, 0.12, 0.25, 450, 1e-9),  # Aggressive corners
    ]

    best_circles = None
    best_score = 0.0

    for corner_r, edge_r, corner_off, edge_sp, max_it, eps in parameter_grid:
        try:
            # Create initial layout
            init = create_corner_emphasis_layout(
                corner_r=corner_r,
                edge_r=edge_r,
                corner_offset=corner_off,
                edge_spacing=edge_sp
            )

            # Optimize with SLSQP
            circles, score = slsqp_optimize(
                init,
                max_iter=max_it,
                ftol=1e-10,
                constraint_eps=eps
            )

            # Update best
            if score > best_score:
                best_score = score
                best_circles = circles

        except Exception:
            continue

    # Fallback
    if best_circles is None:
        init = create_corner_emphasis_layout()
        best_circles, best_score = slsqp_optimize(init)

    # Prepare output
    circles_list = [[x, y, r] for x, y, r in best_circles]

    result = {
        "circles": circles_list,
        "score": round(best_score, 6),
        "agent": "agent_1"
    }

    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
