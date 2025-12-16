#!/usr/bin/env python3
"""Agent 4: Geometric/Radial Pattern with Multi-Start SLSQP Optimization

Strategy: Multiple geometric patterns (radial rings, corner emphasis, spiral)
with SLSQP refinement to find the best local optimum.
"""

import json
import numpy as np
from scipy.optimize import minimize, NonlinearConstraint
import math


def radial_rings_pattern():
    """Place circles in concentric rings from center."""
    circles = []
    center = 0.5

    # Center circle (largest)
    circles.append((center, center, 0.12))

    # Ring 1: 6 circles around center
    r1 = 0.25
    for i in range(6):
        angle = 2 * math.pi * i / 6
        x = center + r1 * math.cos(angle)
        y = center + r1 * math.sin(angle)
        circles.append((x, y, 0.08))

    # Ring 2: 12 circles
    r2 = 0.38
    for i in range(12):
        angle = 2 * math.pi * i / 12
        x = center + r2 * math.cos(angle)
        y = center + r2 * math.sin(angle)
        circles.append((x, y, 0.055))

    # Corner circles (7 more to reach 26)
    corners = [
        (0.08, 0.08, 0.07),
        (0.92, 0.08, 0.07),
        (0.08, 0.92, 0.07),
        (0.92, 0.92, 0.07),
        (0.5, 0.08, 0.06),
        (0.5, 0.92, 0.06),
        (0.08, 0.5, 0.06)
    ]
    circles.extend(corners)

    return circles[:26]


def corner_emphasis_pattern():
    """Place larger circles in corners and edges, fill center."""
    circles = []

    # 4 corner circles (largest)
    corner_r = 0.11
    margin = corner_r + 0.01
    corners = [
        (margin, margin, corner_r),
        (1 - margin, margin, corner_r),
        (margin, 1 - margin, corner_r),
        (1 - margin, 1 - margin, corner_r)
    ]
    circles.extend(corners)

    # Edge circles: 3 per edge = 12 circles
    edge_r = 0.075
    edge_margin = edge_r + 0.01
    for i in range(3):
        pos = 0.25 + i * 0.25
        circles.extend([
            (pos, edge_margin, edge_r),  # bottom
            (pos, 1 - edge_margin, edge_r),  # top
            (edge_margin, pos, edge_r),  # left
            (1 - edge_margin, pos, edge_r)  # right
        ])

    # Center fill: 10 circles in a grid
    center_r = 0.055
    for i in range(2):
        for j in range(5):
            x = 0.35 + i * 0.3
            y = 0.2 + j * 0.15
            circles.append((x, y, center_r))

    return circles[:26]


def spiral_pattern():
    """Place circles in an Archimedean spiral."""
    circles = []
    n = 26

    # Spiral parameters
    a = 0.02  # Starting radius
    b = 0.08  # Growth rate

    for i in range(n):
        theta = i * 0.9  # Angular spacing
        r_spiral = a + b * theta

        # Convert to Cartesian, centered at (0.5, 0.5)
        x = 0.5 + r_spiral * math.cos(theta)
        y = 0.5 + r_spiral * math.sin(theta)

        # Clamp to valid range
        x = max(0.1, min(0.9, x))
        y = max(0.1, min(0.9, y))

        # Larger radii for outer circles
        radius = 0.04 + 0.03 * (i / n)
        circles.append((x, y, radius))

    return circles


def hexagonal_grid_pattern():
    """Place circles in a hexagonal close-packing pattern."""
    circles = []

    # Hexagonal spacing
    r = 0.09
    dx = r * 2
    dy = r * math.sqrt(3)

    rows = [
        (0.15, 5),  # y, count
        (0.15 + dy, 5),
        (0.15 + 2*dy, 5),
        (0.15 + 3*dy, 5),
        (0.15 + 4*dy, 6)
    ]

    for y_base, count in rows:
        for i in range(count):
            x = 0.15 + i * dx
            if count == 5:
                x += dx / 2  # Offset for odd rows
            circles.append((x, y_base, r * 0.9))
        if len(circles) >= 26:
            break

    return circles[:26]


def to_params(circles):
    """Convert circles list to flat parameter array."""
    return np.array([v for x, y, r in circles for v in (x, y, r)])


def from_params(params):
    """Convert flat parameter array to circles list."""
    return [(params[i*3], params[i*3+1], params[i*3+2]) for i in range(26)]


def bounds_constraint(params):
    """Constraint: circles must stay within [0,1]x[0,1]."""
    circles = from_params(params)
    c = []
    for x, y, r in circles:
        c.extend([x - r, 1 - x - r, y - r, 1 - y - r])
    return np.array(c)


def overlap_constraint(params):
    """Constraint: circles must not overlap."""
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


def objective(params):
    """Objective: maximize sum of radii (minimize negative sum)."""
    return -sum(r for _, _, r in from_params(params))


def slsqp_refine(init_circles, maxiter=300):
    """Refine circle packing using SLSQP optimization."""
    try:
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

        if result.success or result.status in [0, 9]:  # Success or iteration limit
            return from_params(result.x)
        else:
            return init_circles
    except Exception as e:
        return init_circles


def validate_solution(circles):
    """Quick validation check."""
    eps = 1e-6

    if len(circles) != 26:
        return False

    # Boundary check
    for x, y, r in circles:
        if r <= 0 or x - r < -eps or x + r > 1 + eps or y - r < -eps or y + r > 1 + eps:
            return False

    # Overlap check
    for i in range(len(circles)):
        for j in range(i + 1, len(circles)):
            x1, y1, r1 = circles[i]
            x2, y2, r2 = circles[j]
            dist = math.sqrt((x1 - x2)**2 + (y1 - y2)**2)
            if dist < r1 + r2 - eps:
                return False

    return True


def main():
    """Multi-start optimization with diverse geometric patterns."""

    # Generate diverse initial patterns
    heuristics = [
        ("radial_rings", radial_rings_pattern()),
        ("corner_emphasis", corner_emphasis_pattern()),
        ("spiral", spiral_pattern()),
        ("hexagonal_grid", hexagonal_grid_pattern())
    ]

    best_circles = None
    best_score = 0

    # Try each heuristic with SLSQP refinement
    for name, init_circles in heuristics:
        # Refine with SLSQP
        refined = slsqp_refine(init_circles, maxiter=300)

        # Validate and score
        if validate_solution(refined):
            score = sum(r for _, _, r in refined)
            if score > best_score:
                best_score = score
                best_circles = refined

    # If no valid solution found, use best initialization
    if best_circles is None:
        for name, init_circles in heuristics:
            if validate_solution(init_circles):
                best_circles = init_circles
                best_score = sum(r for _, _, r in init_circles)
                break

    # Format output
    if best_circles is None:
        # Fallback: simple grid
        best_circles = []
        for i in range(26):
            row = i // 6
            col = i % 6
            x = 0.1 + col * 0.15
            y = 0.1 + row * 0.18
            best_circles.append((x, y, 0.05))
        best_score = sum(r for _, _, r in best_circles)

    # Output JSON
    solution = {
        "agent": "agent_4",
        "circles": [[x, y, r] for x, y, r in best_circles],
        "num_circles": 26,
        "score": round(best_score, 6)
    }

    print(json.dumps(solution))


if __name__ == "__main__":
    main()
