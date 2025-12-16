#!/usr/bin/env python3
"""
Agent 2 Gen3: Hexagonal Close-Packing (HCP) Strategy
Physics-inspired packing using hexagonal/honeycomb geometry.
"""

import json
import math
import numpy as np
from scipy.optimize import minimize, NonlinearConstraint

NUM_CIRCLES = 26


def hexagonal_init():
    """
    Initialize circles in hexagonal close-packing pattern.
    Honeycomb arrangement with offset rows.
    """
    circles = []

    # Start with estimated radius that allows ~26 circles
    # Hexagonal packing efficiency: ~0.9069
    # For 26 circles, estimate spacing
    base_r = 0.085

    # Hexagonal spacing
    dx = 2 * base_r  # horizontal spacing
    dy = math.sqrt(3) * base_r  # vertical spacing (equilateral triangle height)

    # Build hexagonal grid
    row = 0
    while len(circles) < NUM_CIRCLES:
        # Determine row offset (alternate rows offset by dx/2)
        x_offset = (dx / 2) if row % 2 == 1 else 0

        # Start position for this row
        y = base_r + row * dy

        # Stop if we exceed boundary
        if y + base_r > 1.0:
            break

        # Fill row with circles
        col = 0
        while True:
            x = base_r + x_offset + col * dx

            # Stop if we exceed boundary
            if x + base_r > 1.0:
                break

            circles.append((x, y, base_r))

            if len(circles) >= NUM_CIRCLES:
                break

            col += 1

        row += 1

    # If we don't have enough circles, fill remaining with tighter packing
    if len(circles) < NUM_CIRCLES:
        # Add circles in gaps
        for i in range(NUM_CIRCLES - len(circles)):
            # Try to place in available space
            x = 0.5 + (i % 3 - 1) * 0.2
            y = 0.5 + (i // 3 - 1) * 0.2
            circles.append((x, y, base_r * 0.8))

    # Trim to exactly NUM_CIRCLES
    circles = circles[:NUM_CIRCLES]

    # Scale down all radii proportionally to remove overlaps
    scale = 0.92  # Conservative scaling
    circles = [(x, y, r * scale) for x, y, r in circles]

    return circles


def greedy_expansion(circles, max_iterations=50):
    """
    Greedily expand radii where possible without violating constraints.
    """
    circles = list(circles)  # Copy
    eps = 1e-6

    for iteration in range(max_iterations):
        improved = False

        for i in range(len(circles)):
            x, y, r = circles[i]

            # Calculate maximum safe radius
            max_r = min(x, 1 - x, y, 1 - y)  # Boundary constraint

            # Check against other circles
            for j in range(len(circles)):
                if i == j:
                    continue
                x2, y2, r2 = circles[j]
                dist = math.sqrt((x - x2) ** 2 + (y - y2) ** 2)
                # Maximum radius such that dist >= r + r2
                max_r = min(max_r, dist - r2 - eps)

            # Expand if possible
            if max_r > r + eps:
                new_r = r + min(0.002, (max_r - r) * 0.5)  # Conservative growth
                circles[i] = (x, y, new_r)
                improved = True

        if not improved:
            break

    return circles


def optimize_positions(circles, iterations=30):
    """
    Fine-tune positions to maximize radii using simple gradient-free approach.
    """
    circles = list(circles)
    eps = 1e-6
    step_size = 0.005

    for iteration in range(iterations):
        improved = False

        for i in range(len(circles)):
            x, y, r = circles[i]
            best_score = sum(rc[2] for rc in circles)
            best_pos = (x, y)

            # Try small position adjustments
            for dx, dy in [(step_size, 0), (-step_size, 0), (0, step_size), (0, -step_size)]:
                new_x, new_y = x + dx, y + dy

                # Check if position is valid
                if new_x - r < -eps or new_x + r > 1 + eps:
                    continue
                if new_y - r < -eps or new_y + r > 1 + eps:
                    continue

                # Check overlaps
                valid = True
                for j in range(len(circles)):
                    if i == j:
                        continue
                    x2, y2, r2 = circles[j]
                    dist = math.sqrt((new_x - x2) ** 2 + (new_y - y2) ** 2)
                    if dist < r + r2 - eps:
                        valid = False
                        break

                if valid:
                    # Create test configuration
                    test_circles = list(circles)
                    test_circles[i] = (new_x, new_y, r)

                    # Try expanding radius at new position
                    max_r = min(new_x, 1 - new_x, new_y, 1 - new_y)
                    for j in range(len(circles)):
                        if i == j:
                            continue
                        x2, y2, r2 = test_circles[j]
                        dist = math.sqrt((new_x - x2) ** 2 + (new_y - y2) ** 2)
                        max_r = min(max_r, dist - r2 - eps)

                    if max_r > r:
                        test_circles[i] = (new_x, new_y, max_r)

                    test_score = sum(rc[2] for rc in test_circles)
                    if test_score > best_score:
                        best_score = test_score
                        best_pos = (new_x, new_y)
                        improved = True

            if best_pos != (x, y):
                circles[i] = (best_pos[0], best_pos[1], r)

        if not improved:
            break

    return circles


def slsqp_refine(init_circles, maxiter=200):
    """
    Refine solution using SLSQP gradient-based optimization.
    """
    def to_params(circles):
        return np.array([v for x, y, r in circles for v in (x, y, r)])

    def from_params(params):
        return [(params[i*3], params[i*3+1], params[i*3+2]) for i in range(NUM_CIRCLES)]

    def objective(params):
        return -sum(r for _, _, r in from_params(params))

    def bounds_constraint(params):
        circles = from_params(params)
        c = []
        for x, y, r in circles:
            c.extend([x-r, 1-x-r, y-r, 1-y-r])
        return np.array(c)

    def overlap_constraint(params):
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
            options={'maxiter': maxiter, 'ftol': 1e-9}
        )

        if result.success or result.status == 0:
            return from_params(result.x)
        else:
            return init_circles
    except:
        return init_circles


def validate_solution(circles, eps=1e-6):
    """Validate that solution meets all constraints."""
    if len(circles) != NUM_CIRCLES:
        return False

    for x, y, r in circles:
        if r <= 0:
            return False
        if x - r < -eps or x + r > 1 + eps:
            return False
        if y - r < -eps or y + r > 1 + eps:
            return False

    for i in range(len(circles)):
        x1, y1, r1 = circles[i]
        for j in range(i + 1, len(circles)):
            x2, y2, r2 = circles[j]
            dist = math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
            if dist < r1 + r2 - eps:
                return False

    return True


def main():
    # Step 1: Initialize with hexagonal pattern
    circles = hexagonal_init()

    # Step 2: Greedy expansion
    circles = greedy_expansion(circles, max_iterations=40)

    # Step 3: Position optimization
    circles = optimize_positions(circles, iterations=25)

    # Step 4: Another round of greedy expansion
    circles = greedy_expansion(circles, max_iterations=30)

    # Step 5: SLSQP refinement (if time allows)
    circles = slsqp_refine(circles, maxiter=150)

    # Final validation
    is_valid = validate_solution(circles)
    total_score = sum(r for _, _, r in circles)

    # Output JSON
    solution = {
        "agent": "agent_2",
        "circles": [[float(x), float(y), float(r)] for x, y, r in circles],
        "num_circles": NUM_CIRCLES,
        "score": round(total_score, 6),
        "valid": is_valid,
        "strategy": "hexagonal_close_packing"
    }

    print(json.dumps(solution))


if __name__ == "__main__":
    main()
