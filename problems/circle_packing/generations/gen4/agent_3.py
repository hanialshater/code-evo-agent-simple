#!/usr/bin/env python3
"""
Gen4 Agent 3: Hybrid Corner-Diagonal Fusion
Strategy: Combine corner emphasis geometry with diagonal layering for synergistic optimization.
"""

import json
import numpy as np
from scipy.optimize import minimize, NonlinearConstraint
import math

NUM_CIRCLES = 26


def to_params(circles):
    """Convert circles list to flat parameter array."""
    return np.array([v for x, y, r in circles for v in (x, y, r)])


def from_params(params):
    """Convert flat parameter array to circles list."""
    return [(params[i*3], params[i*3+1], params[i*3+2]) for i in range(NUM_CIRCLES)]


def bounds_constraint(params):
    """Constraint function ensuring circles stay within [0,1]×[0,1]."""
    circles = from_params(params)
    c = []
    for x, y, r in circles:
        c.extend([x-r, 1-x-r, y-r, 1-y-r])
    return np.array(c)


def overlap_constraint(params):
    """Constraint function ensuring no circles overlap."""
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
    """Objective function: maximize sum of radii (minimize negative sum)."""
    return -sum(r for _, _, r in from_params(params))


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


def pattern_a_corner_diagonal_fusion():
    """
    Pattern A: Large corners + diagonal interior fill
    Combines corner emphasis with diagonal layering in interior
    """
    circles = []

    # Phase 1: Large corner circles (4 circles) - more aggressive sizing
    corner_positions = [
        (0.112, 0.112, 0.112),   # bottom-left
        (0.888, 0.112, 0.112),   # bottom-right
        (0.112, 0.888, 0.112),   # top-left
        (0.888, 0.888, 0.112)    # top-right
    ]
    circles.extend(corner_positions)

    # Phase 2: Diagonal interior fill (22 circles)
    # Create diagonal bands from bottom-left to top-right
    diagonal_config = [
        (3, 0.22, 0.085),   # Near bottom-left
        (4, 0.33, 0.081),   # Layer 2
        (4, 0.44, 0.079),   # Center layer 1
        (4, 0.50, 0.078),   # Center middle
        (4, 0.56, 0.079),   # Center layer 2
        (4, 0.67, 0.081),   # Layer 4
        (3, 0.78, 0.085),   # Near top-right
    ]

    for num_in_band, diag_dist, base_r in diagonal_config:
        for i in range(num_in_band):
            t = (i + 1) / (num_in_band + 1)

            if diag_dist < 0.5:
                x = diag_dist * (0.65 + 0.35 * t)
                y = diag_dist * (0.35 + 0.65 * t)
            else:
                x = 1.0 - (1.0 - diag_dist) * (0.65 - 0.35 * t)
                y = 1.0 - (1.0 - diag_dist) * (0.35 + 0.65 * t)

            r = base_r * (1.0 - 0.02 * (i % 2))

            # Greedy adjustment: find max valid radius
            for _ in range(5):
                if is_valid_placement(x, y, r, circles):
                    break
                r *= 0.95

            if r > 0.01:
                circles.append((x, y, r))

    # Ensure exactly 26 circles
    while len(circles) < NUM_CIRCLES:
        # Add small filler circles
        x, y = 0.5 + np.random.uniform(-0.15, 0.15), 0.5 + np.random.uniform(-0.15, 0.15)
        r = 0.03
        for _ in range(20):
            if is_valid_placement(x, y, r, circles):
                circles.append((x, y, r))
                break
            r *= 0.9

    return circles[:NUM_CIRCLES]


def pattern_b_corner_edge_diagonal():
    """
    Pattern B: Corner emphasis with diagonal layering on edges
    Places corners, then uses diagonal patterns along edges
    """
    circles = []

    # Phase 1: Corner circles (4 large circles)
    corner_positions = [
        (0.120, 0.120, 0.112),
        (0.880, 0.120, 0.112),
        (0.120, 0.880, 0.112),
        (0.880, 0.880, 0.112)
    ]
    circles.extend(corner_positions)

    # Phase 2: Edge diagonal patterns (12 circles)
    # Bottom edge diagonal
    for i, x in enumerate([0.28, 0.42, 0.58, 0.72]):
        r = 0.082 - 0.003 * abs(2 - i)
        y = 0.085
        if is_valid_placement(x, y, r, circles):
            circles.append((x, y, r))

    # Top edge diagonal
    for i, x in enumerate([0.28, 0.42, 0.58, 0.72]):
        r = 0.082 - 0.003 * abs(2 - i)
        y = 0.915
        if is_valid_placement(x, y, r, circles):
            circles.append((x, y, r))

    # Left edge
    for i, y in enumerate([0.35, 0.65]):
        r = 0.078
        x = 0.085
        if is_valid_placement(x, y, r, circles):
            circles.append((x, y, r))

    # Right edge
    for i, y in enumerate([0.35, 0.65]):
        r = 0.078
        x = 0.915
        if is_valid_placement(x, y, r, circles):
            circles.append((x, y, r))

    # Phase 3: Interior grid with diagonal emphasis (remaining circles)
    interior_positions = [
        (0.30, 0.30), (0.50, 0.30), (0.70, 0.30),
        (0.30, 0.50), (0.50, 0.50), (0.70, 0.50),
        (0.30, 0.70), (0.50, 0.70), (0.70, 0.70),
    ]

    for x, y in interior_positions:
        if len(circles) >= NUM_CIRCLES:
            break
        # Binary search for max radius
        r_max, r_min = 0.12, 0.01
        for _ in range(15):
            r = (r_max + r_min) / 2
            if is_valid_placement(x, y, r, circles):
                r_min = r
            else:
                r_max = r

        if r_min > 0.01:
            circles.append((x, y, r_min))

    # Fill remaining
    while len(circles) < NUM_CIRCLES:
        x, y = np.random.uniform(0.2, 0.8), np.random.uniform(0.2, 0.8)
        r = 0.025
        for _ in range(10):
            if is_valid_placement(x, y, r, circles):
                circles.append((x, y, r))
                break
            r *= 0.9

    return circles[:NUM_CIRCLES]


def pattern_c_diagonal_corner_boost():
    """
    Pattern C: Diagonal progression with corner boost
    Primary diagonal structure with enhanced corner regions
    """
    circles = []

    # Phase 1: Diagonal backbone with corner boost (22 circles)
    diagonal_layers = [
        # (num_circles, diagonal_distance, base_radius, corner_boost)
        (3, 0.14, 0.090, True),    # Near corner, boosted
        (4, 0.27, 0.082, False),   # Layer 2
        (5, 0.40, 0.078, False),   # Center layer 1
        (5, 0.53, 0.078, False),   # Center layer 2
        (4, 0.67, 0.082, False),   # Layer 4
        (3, 0.86, 0.090, True),    # Near opposite corner, boosted
    ]

    for num_in_layer, diag_dist, base_r, is_corner in diagonal_layers:
        for i in range(num_in_layer):
            t = (i + 1) / (num_in_layer + 1)

            # Adjust position based on diagonal distance
            if diag_dist < 0.5:
                x = diag_dist * (0.70 + 0.30 * t)
                y = diag_dist * (0.30 + 0.70 * t)
            else:
                x = 1.0 - (1.0 - diag_dist) * (0.70 - 0.30 * t)
                y = 1.0 - (1.0 - diag_dist) * (0.30 + 0.70 * t)

            # Corner boost: larger radii near corners
            r = base_r * (1.05 if is_corner else 1.0)
            r *= (1.0 - 0.015 * (i % 3))

            # Greedy refinement
            for _ in range(8):
                if is_valid_placement(x, y, r, circles):
                    break
                r *= 0.96

            if r > 0.01:
                circles.append((x, y, r))

    # Phase 2: Fill gaps (4 circles)
    gap_positions = [(0.25, 0.75), (0.75, 0.25), (0.40, 0.60), (0.60, 0.40)]
    for x, y in gap_positions:
        if len(circles) >= NUM_CIRCLES:
            break
        r_max, r_min = 0.10, 0.01
        for _ in range(12):
            r = (r_max + r_min) / 2
            if is_valid_placement(x, y, r, circles):
                r_min = r
            else:
                r_max = r
        if r_min > 0.01:
            circles.append((x, y, r_min))

    # Emergency fill
    while len(circles) < NUM_CIRCLES:
        x, y = np.random.uniform(0.15, 0.85), np.random.uniform(0.15, 0.85)
        r = 0.02
        for _ in range(10):
            if is_valid_placement(x, y, r, circles):
                circles.append((x, y, r))
                break
            r *= 0.9

    return circles[:NUM_CIRCLES]


def pattern_d_symmetric_corner_adaptive():
    """
    Pattern D: Symmetric corner placement with adaptive fill
    Maximizes corner utilization with adaptive interior filling
    Enhanced to match Gen3 Agent 1 corner strategy
    """
    circles = []

    # Phase 1: Enhanced corner regions (4 main corners)
    # Start with large corner circles (matching Gen3 Agent 1 strategy)
    main_corners = [
        (0.12, 0.12, 0.11),
        (0.88, 0.12, 0.11),
        (0.12, 0.88, 0.11),
        (0.88, 0.88, 0.11)
    ]
    circles.extend(main_corners)

    # Phase 2: Edge circles (8 medium circles, avoiding diagonals like Gen3 Agent 1)
    edge_positions = [
        # Bottom edge
        (0.35, 0.08), (0.65, 0.08),
        # Top edge
        (0.35, 0.92), (0.65, 0.92),
        # Left edge
        (0.08, 0.35), (0.08, 0.65),
        # Right edge
        (0.92, 0.35), (0.92, 0.65),
    ]

    for ex, ey in edge_positions:
        # Find maximum radius that fits
        r = 0.08
        while r > 0.02:
            if is_valid_placement(ex, ey, r, circles):
                circles.append((ex, ey, r))
                break
            r -= 0.005

    # Phase 3: Interior fill with greedy placement (like Gen3 Agent 1)
    # Target remaining circles to reach 26
    remaining = NUM_CIRCLES - len(circles)

    # Create a grid of candidate positions in interior
    candidates = []
    for x in np.linspace(0.25, 0.75, 8):
        for y in np.linspace(0.25, 0.75, 8):
            candidates.append((x, y))

    # Greedy placement: find best position for each remaining circle
    for _ in range(remaining):
        best_circle = None
        best_radius = 0

        for cx, cy in candidates:
            # Binary search for maximum radius
            r_max = 0.15
            r_min = 0.01

            for _ in range(10):  # Binary search iterations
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
            # Remove this candidate and nearby ones
            candidates = [(x, y) for x, y in candidates
                         if abs(x - best_circle[0]) > 0.05 or abs(y - best_circle[1]) > 0.05]

    # Final emergency fill
    while len(circles) < NUM_CIRCLES:
        x, y = np.random.uniform(0.1, 0.9), np.random.uniform(0.1, 0.9)
        r = 0.015
        for _ in range(8):
            if is_valid_placement(x, y, r, circles):
                circles.append((x, y, r))
                break
            r *= 0.92

    return circles[:NUM_CIRCLES]


def refine_with_slsqp(init_circles, maxiter=400):
    """Refine solution using SLSQP gradient optimization with aggressive settings."""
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
            options={'maxiter': maxiter, 'ftol': 1e-10}
        )
        return from_params(result.x), result.success
    except:
        return init_circles, False


def validate_solution(circles, eps=1e-6):
    """Validate that solution meets all constraints."""
    if len(circles) != NUM_CIRCLES:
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
            dist = np.sqrt((x1-x2)**2 + (y1-y2)**2)
            if dist < r1 + r2 - eps:
                return False

    return True


def main():
    """Multi-start hybrid optimization with 4 fusion patterns."""

    # Test all 4 hybrid fusion patterns
    patterns = [
        ("pattern_a", pattern_a_corner_diagonal_fusion),
        ("pattern_b", pattern_b_corner_edge_diagonal),
        ("pattern_c", pattern_c_diagonal_corner_boost),
        ("pattern_d", pattern_d_symmetric_corner_adaptive),
    ]

    best_circles = None
    best_score = 0
    best_pattern = None

    for pattern_name, init_func in patterns:
        try:
            # Generate initial configuration
            init_circles = init_func()

            # Validate initialization
            if not validate_solution(init_circles):
                continue

            # Refine with SLSQP (aggressive iterations)
            refined_circles, success = refine_with_slsqp(init_circles, maxiter=400)

            # Validate and score
            if validate_solution(refined_circles):
                score = sum(r for _, _, r in refined_circles)

                if score > best_score:
                    best_score = score
                    best_circles = refined_circles
                    best_pattern = pattern_name
        except Exception:
            # Continue with other patterns if one fails
            continue

    # Fallback: if no pattern succeeded, use pattern A
    if best_circles is None:
        init_circles = pattern_a_corner_diagonal_fusion()
        best_circles = init_circles
        best_score = sum(r for _, _, r in best_circles)
        best_pattern = "pattern_a_fallback"

    # Output JSON
    output = {
        "agent": "agent_3",
        "circles": [[x, y, r] for x, y, r in best_circles],
        "num_circles": NUM_CIRCLES,
        "score": round(best_score, 6)
    }

    print(json.dumps(output))


if __name__ == "__main__":
    main()
