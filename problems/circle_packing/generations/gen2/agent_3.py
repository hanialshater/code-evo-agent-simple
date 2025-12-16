#!/usr/bin/env python3
"""
Gen2 Agent 3: Parameter Sweep of Winning Diagonal Layering Strategy
Strategy: Fine-tune the diagonal layering approach from Gen1 by:
1. Testing variations of diagonal patterns (angles, spacings, radii)
2. Sweeping SLSQP parameters (maxiter, ftol, constraint epsilon)
3. Multi-start with different diagonal configurations
"""

import json
import sys
import numpy as np
from scipy.optimize import minimize, NonlinearConstraint


def to_params(circles):
    """Convert circles list to flat parameter array."""
    return np.array([v for x, y, r in circles for v in (x, y, r)])


def from_params(params):
    """Convert flat parameter array to circles list."""
    return [(params[i*3], params[i*3+1], params[i*3+2]) for i in range(26)]


def bounds_constraint(params, eps=1e-7):
    """Constraint function ensuring circles stay within [0,1]×[0,1]."""
    circles = from_params(params)
    c = []
    for x, y, r in circles:
        c.extend([x-r-eps, 1-x-r-eps, y-r-eps, 1-y-r-eps])
    return np.array(c)


def overlap_constraint(params, eps=1e-7):
    """Constraint function ensuring no circles overlap."""
    circles = from_params(params)
    c = []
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


def diagonal_init_v1(angle_offset=0.0, radius_scale=1.0):
    """
    Original diagonal layering from Gen1 Agent 3.

    Args:
        angle_offset: Rotation offset for diagonal (radians)
        radius_scale: Multiplier for all radii
    """
    circles = []

    # Original configuration from Gen1
    layer_config = [
        (3, 0.12, 0.085),
        (4, 0.25, 0.080),
        (5, 0.38, 0.078),
        (5, 0.51, 0.078),
        (5, 0.64, 0.075),
        (4, 0.80, 0.070),
    ]

    for num_in_layer, diag_dist, base_r in layer_config:
        for i in range(num_in_layer):
            t = (i + 1) / (num_in_layer + 1)

            if diag_dist < 0.5:
                x = diag_dist * (0.7 + 0.3 * t)
                y = diag_dist * (0.3 + 0.7 * t)
            else:
                x = 1.0 - (1.0 - diag_dist) * (0.7 - 0.3 * t)
                y = 1.0 - (1.0 - diag_dist) * (0.3 + 0.7 * t)

            # Apply rotation if angle_offset is non-zero
            if angle_offset != 0:
                cx, cy = 0.5, 0.5
                x_rot = cx + (x - cx) * np.cos(angle_offset) - (y - cy) * np.sin(angle_offset)
                y_rot = cy + (x - cx) * np.sin(angle_offset) + (y - cy) * np.cos(angle_offset)
                x, y = x_rot, y_rot

            r = base_r * (1.0 - 0.03 * (i % 3)) * radius_scale
            circles.append((x, y, r))

    return circles


def diagonal_init_v2():
    """
    Diagonal with tighter spacing and optimized radii distribution.
    """
    circles = []

    layer_config = [
        (3, 0.11, 0.087),   # Tighter near corner, slightly larger radii
        (4, 0.24, 0.082),
        (5, 0.37, 0.080),   # Optimized center layers
        (5, 0.50, 0.080),
        (5, 0.63, 0.078),
        (4, 0.78, 0.073),
    ]

    for num_in_layer, diag_dist, base_r in layer_config:
        for i in range(num_in_layer):
            t = (i + 1) / (num_in_layer + 1)

            if diag_dist < 0.5:
                x = diag_dist * (0.7 + 0.3 * t)
                y = diag_dist * (0.3 + 0.7 * t)
            else:
                x = 1.0 - (1.0 - diag_dist) * (0.7 - 0.3 * t)
                y = 1.0 - (1.0 - diag_dist) * (0.3 + 0.7 * t)

            r = base_r * (1.0 - 0.02 * (i % 3))  # Less variation
            circles.append((x, y, r))

    return circles


def diagonal_init_v3():
    """
    Diagonal with adaptive radius assignment based on available space.
    """
    circles = []

    layer_config = [
        (3, 0.12, 0.088),   # Slightly larger near corners
        (4, 0.25, 0.083),
        (5, 0.38, 0.079),
        (5, 0.50, 0.079),   # Center layers identical
        (5, 0.62, 0.077),
        (4, 0.78, 0.072),
    ]

    for num_in_layer, diag_dist, base_r in layer_config:
        for i in range(num_in_layer):
            t = (i + 1) / (num_in_layer + 1)

            if diag_dist < 0.5:
                # Slightly different distribution
                x = diag_dist * (0.65 + 0.35 * t)
                y = diag_dist * (0.35 + 0.65 * t)
            else:
                x = 1.0 - (1.0 - diag_dist) * (0.65 - 0.35 * t)
                y = 1.0 - (1.0 - diag_dist) * (0.35 + 0.65 * t)

            # Adaptive radius - larger in center positions
            r_mult = 1.0 + 0.02 * np.sin(np.pi * t)
            r = base_r * r_mult
            circles.append((x, y, r))

    return circles


def diagonal_init_v4():
    """
    Diagonal with crossing pattern (two diagonals).
    """
    circles = []

    # Main diagonal (13 circles)
    main_config = [
        (2, 0.12, 0.084),
        (2, 0.25, 0.080),
        (3, 0.38, 0.078),
        (3, 0.62, 0.078),
        (2, 0.75, 0.075),
        (1, 0.88, 0.070),
    ]

    for num_in_layer, diag_dist, base_r in main_config:
        for i in range(num_in_layer):
            t = (i + 1) / (num_in_layer + 1)

            if diag_dist < 0.5:
                x = diag_dist * (0.7 + 0.3 * t)
                y = diag_dist * (0.3 + 0.7 * t)
            else:
                x = 1.0 - (1.0 - diag_dist) * (0.7 - 0.3 * t)
                y = 1.0 - (1.0 - diag_dist) * (0.3 + 0.7 * t)

            r = base_r
            circles.append((x, y, r))

    # Anti-diagonal (13 circles)
    anti_config = [
        (2, 0.12, 0.082),
        (2, 0.25, 0.078),
        (3, 0.38, 0.076),
        (3, 0.62, 0.076),
        (2, 0.75, 0.073),
        (1, 0.88, 0.068),
    ]

    for num_in_layer, diag_dist, base_r in anti_config:
        for i in range(num_in_layer):
            t = (i + 1) / (num_in_layer + 1)

            # Anti-diagonal: top-left to bottom-right
            if diag_dist < 0.5:
                x = diag_dist * (0.3 + 0.7 * t)
                y = 1.0 - diag_dist * (0.3 + 0.7 * t)
            else:
                x = 1.0 - (1.0 - diag_dist) * (0.7 - 0.3 * t)
                y = (1.0 - diag_dist) * (0.7 - 0.3 * t)

            r = base_r
            circles.append((x, y, r))

    return circles


def refine_with_slsqp(init_circles, maxiter=300, ftol=1e-9, constraint_eps=1e-7):
    """
    Refine solution using SLSQP gradient optimization.

    Args:
        init_circles: Initial circle configuration
        maxiter: Maximum iterations
        ftol: Function tolerance
        constraint_eps: Epsilon for constraints
    """
    # Create constraints with specified epsilon
    bounds_constr = lambda params: bounds_constraint(params, constraint_eps)
    overlap_constr = lambda params: overlap_constraint(params, constraint_eps)

    result = minimize(
        objective,
        to_params(init_circles),
        method='SLSQP',
        bounds=[(0, 1), (0, 1), (0.01, 0.15)] * 26,
        constraints=[
            NonlinearConstraint(bounds_constr, 0, np.inf),
            NonlinearConstraint(overlap_constr, 0, np.inf)
        ],
        options={'maxiter': maxiter, 'ftol': ftol}
    )

    return from_params(result.x), result.success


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
            dist = np.sqrt((x1-x2)**2 + (y1-y2)**2)
            if dist < r1 + r2 - eps:
                return False

    return True


def main():
    """
    Parameter sweep strategy:
    1. Test multiple diagonal pattern variations
    2. Test multiple SLSQP parameter configurations
    3. Select best performing combination
    """

    best_circles = None
    best_score = 0
    best_config = None

    # Pattern variations to test
    patterns = [
        ("diagonal_v1", lambda: diagonal_init_v1()),
        ("diagonal_v1_scaled", lambda: diagonal_init_v1(radius_scale=1.01)),
        ("diagonal_v2", diagonal_init_v2),
        ("diagonal_v3", diagonal_init_v3),
        ("diagonal_v4", diagonal_init_v4),
    ]

    # SLSQP parameter configurations
    slsqp_configs = [
        # (maxiter, ftol, constraint_eps)
        (300, 1e-9, 1e-7),    # Original Gen1 config
        (350, 1e-9, 1e-7),    # More iterations
        (400, 1e-9, 1e-7),    # Even more iterations
        (300, 1e-10, 1e-7),   # Tighter tolerance
        (350, 1e-10, 1e-7),   # Combined: more iter + tight tol
        (300, 1e-9, 1e-8),    # Tighter constraints
        (350, 1e-10, 1e-8),   # All tight
        (300, 1e-8, 1e-7),    # Looser tolerance (faster)
    ]

    # Test combinations
    for pattern_name, pattern_func in patterns:
        for maxiter, ftol, constraint_eps in slsqp_configs:
            try:
                # Generate initial configuration
                init_circles = pattern_func()

                # Refine with SLSQP
                refined_circles, success = refine_with_slsqp(
                    init_circles,
                    maxiter=maxiter,
                    ftol=ftol,
                    constraint_eps=constraint_eps
                )

                # Validate and score
                if validate_solution(refined_circles):
                    score = sum(r for _, _, r in refined_circles)

                    if score > best_score:
                        best_score = score
                        best_circles = refined_circles
                        best_config = {
                            "pattern": pattern_name,
                            "maxiter": maxiter,
                            "ftol": ftol,
                            "constraint_eps": constraint_eps
                        }
            except Exception:
                # If optimization fails, continue with next config
                continue

    # Fallback: if no method succeeded, use original diagonal
    if best_circles is None:
        best_circles = diagonal_init_v1()
        best_score = sum(r for _, _, r in best_circles)
        best_config = {"pattern": "diagonal_v1_fallback"}

    # Output JSON
    output = {
        "agent": "agent_3",
        "circles": [[x, y, r] for x, y, r in best_circles],
        "num_circles": 26,
        "score": round(best_score, 6),
        "config": best_config
    }

    print(json.dumps(output))


if __name__ == "__main__":
    main()
