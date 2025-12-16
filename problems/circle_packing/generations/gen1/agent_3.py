#!/usr/bin/env python3
"""
Agent 3: Layered Hierarchical Initialization with SLSQP Refinement
Strategy: Divide space into horizontal layers with decreasing radius sizes,
optimally arrange circles within each layer, then refine with gradient optimization.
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


def layered_horizontal_init(num_layers=5):
    """
    Initialize circles in horizontal layers with decreasing radii.

    Strategy:
    - Divide unit square into horizontal layers
    - Place larger circles in bottom layers, smaller in top layers
    - Within each layer, space circles evenly with optimal packing
    """
    circles = []
    total = 26

    # Configuration: [num_circles_in_layer, y_position, base_radius]
    # Bottom layer has largest circles, top layer has smallest
    layer_config = [
        (4, 0.10, 0.09),   # Bottom layer: 4 larger circles
        (5, 0.26, 0.08),   # Layer 2: 5 medium-large circles
        (5, 0.42, 0.075),  # Layer 3: 5 medium circles
        (6, 0.58, 0.07),   # Layer 4: 6 medium-small circles
        (6, 0.82, 0.065),  # Top layer: 6 smaller circles
    ]

    for num_in_layer, y_center, base_r in layer_config:
        # Calculate optimal spacing to fit num_in_layer circles
        # Each circle needs 2*r width, plus spacing
        spacing = 1.0 / (num_in_layer + 1)

        for i in range(num_in_layer):
            x = spacing * (i + 1)
            # Add slight variation to avoid perfect symmetry
            r = base_r * (1.0 - 0.05 * (i % 2))
            circles.append((x, y_center, r))

    # Should have 26 circles
    assert len(circles) == 26, f"Expected 26 circles, got {len(circles)}"

    return circles


def layered_diagonal_init():
    """
    Initialize circles in diagonal layers from corner to corner.

    Strategy:
    - Create diagonal bands across the square
    - Larger circles in center bands, smaller near edges
    - Optimal spacing within each band
    """
    circles = []

    # Diagonal layers: bottom-left to top-right
    # Each layer is defined by circles at similar distance from bottom-left corner
    layer_config = [
        # (num_circles, diagonal_distance, base_radius)
        (3, 0.12, 0.085),   # Near corner
        (4, 0.25, 0.080),   # Layer 2
        (5, 0.38, 0.078),   # Layer 3 (center)
        (5, 0.51, 0.078),   # Layer 4 (center)
        (5, 0.64, 0.075),   # Layer 5
        (4, 0.80, 0.070),   # Near opposite corner
    ]

    for num_in_layer, diag_dist, base_r in layer_config:
        for i in range(num_in_layer):
            # Position along the diagonal band
            t = (i + 1) / (num_in_layer + 1)

            # Place circles along line perpendicular to main diagonal
            # at distance diag_dist from origin
            if diag_dist < 0.5:
                # Bottom-left region
                x = diag_dist * (0.7 + 0.3 * t)
                y = diag_dist * (0.3 + 0.7 * t)
            else:
                # Top-right region
                x = 1.0 - (1.0 - diag_dist) * (0.7 - 0.3 * t)
                y = 1.0 - (1.0 - diag_dist) * (0.3 + 0.7 * t)

            r = base_r * (1.0 - 0.03 * (i % 3))
            circles.append((x, y, r))

    assert len(circles) == 26, f"Expected 26 circles, got {len(circles)}"

    return circles


def layered_grid_init():
    """
    Initialize circles in a quasi-grid with variable layer densities.

    Strategy:
    - Create grid-like structure but with varying numbers per row
    - Center rows have more circles (higher density)
    - Edge rows have fewer circles (lower density)
    """
    circles = []

    # Row configuration: (num_circles, y_position, base_radius)
    row_config = [
        (4, 0.08, 0.075),   # Bottom row
        (5, 0.23, 0.073),   # Row 2
        (6, 0.38, 0.070),   # Row 3
        (5, 0.53, 0.073),   # Row 4
        (4, 0.68, 0.075),   # Row 5
        (2, 0.88, 0.080),   # Top row
    ]

    for num_in_row, y_pos, base_r in row_config:
        spacing = 1.0 / (num_in_row + 1)
        for i in range(num_in_row):
            x = spacing * (i + 1)
            r = base_r
            circles.append((x, y_pos, r))

    assert len(circles) == 26, f"Expected 26 circles, got {len(circles)}"

    return circles


def layered_concentric_init():
    """
    Initialize circles in concentric rectangular layers from outside to inside.

    Strategy:
    - Outer layer has many circles around the perimeter
    - Inner layers have progressively fewer circles
    - Radii increase toward center
    """
    circles = []

    # Outer perimeter: place circles around the edge
    perimeter_circles = [
        # Bottom edge
        (0.10, 0.065, 0.065),
        (0.30, 0.065, 0.065),
        (0.50, 0.065, 0.065),
        (0.70, 0.065, 0.065),
        (0.90, 0.065, 0.065),
        # Top edge
        (0.10, 0.935, 0.065),
        (0.30, 0.935, 0.065),
        (0.50, 0.935, 0.065),
        (0.70, 0.935, 0.065),
        (0.90, 0.935, 0.065),
        # Left edge (middle positions)
        (0.065, 0.33, 0.065),
        (0.065, 0.50, 0.065),
        (0.065, 0.67, 0.065),
        # Right edge (middle positions)
        (0.935, 0.33, 0.065),
        (0.935, 0.50, 0.065),
        (0.935, 0.67, 0.065),
    ]
    circles.extend(perimeter_circles)

    # Inner layer: medium circles
    inner_layer1 = [
        (0.25, 0.25, 0.072),
        (0.50, 0.25, 0.072),
        (0.75, 0.25, 0.072),
        (0.25, 0.50, 0.072),
        (0.75, 0.50, 0.072),
        (0.25, 0.75, 0.072),
        (0.50, 0.75, 0.072),
        (0.75, 0.75, 0.072),
    ]
    circles.extend(inner_layer1)

    # Center circles: largest
    center_circles = [
        (0.42, 0.50, 0.075),
        (0.58, 0.50, 0.075),
    ]
    circles.extend(center_circles)

    assert len(circles) == 26, f"Expected 26 circles, got {len(circles)}"

    return circles


def refine_with_slsqp(init_circles, maxiter=300):
    """Refine solution using SLSQP gradient optimization."""
    result = minimize(
        objective,
        to_params(init_circles),
        method='SLSQP',
        bounds=[(0, 1), (0, 1), (0.01, 0.15)] * 26,
        constraints=[
            NonlinearConstraint(bounds_constraint, 0, np.inf),
            NonlinearConstraint(overlap_constraint, 0, np.inf)
        ],
        options={'maxiter': maxiter, 'ftol': 1e-9}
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
    """Multi-start layered approach: test multiple layer configurations."""

    # Test multiple layer configurations
    initializers = [
        ("horizontal", layered_horizontal_init),
        ("diagonal", layered_diagonal_init),
        ("grid", layered_grid_init),
        ("concentric", layered_concentric_init),
    ]

    best_circles = None
    best_score = 0
    best_method = None

    for name, init_func in initializers:
        try:
            # Generate initial configuration
            if name == "horizontal":
                init_circles = init_func(num_layers=5)
            else:
                init_circles = init_func()

            # Refine with SLSQP
            refined_circles, success = refine_with_slsqp(init_circles, maxiter=300)

            # Validate and score
            if validate_solution(refined_circles):
                score = sum(r for _, _, r in refined_circles)

                if score > best_score:
                    best_score = score
                    best_circles = refined_circles
                    best_method = name
        except Exception as e:
            # If one method fails, continue with others
            continue

    # Fallback: if no method succeeded, use a simple horizontal init
    if best_circles is None:
        best_circles = layered_horizontal_init()
        best_score = sum(r for _, _, r in best_circles)
        best_method = "horizontal_fallback"

    # Output JSON
    output = {
        "agent": "agent_3",
        "circles": [[x, y, r] for x, y, r in best_circles],
        "num_circles": 26,
        "score": round(best_score, 6),
        "method": best_method
    }

    print(json.dumps(output))


if __name__ == "__main__":
    main()
