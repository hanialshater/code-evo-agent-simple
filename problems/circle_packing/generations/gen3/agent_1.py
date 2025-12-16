"""
Gen3 Agent 1: Corner Emphasis Geometry
Strategy: Place largest circles in corners, medium on edges, fill interior gaps
"""

import json
import math
import numpy as np
from scipy.optimize import minimize, NonlinearConstraint

NUM_CIRCLES = 26


def distance(c1, c2):
    """Calculate Euclidean distance between two circle centers."""
    return math.sqrt((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2)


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


def corner_emphasis_init():
    """
    Initialize circles with corner emphasis geometry.
    Strategy:
    1. Place large circles at 4 corners
    2. Place medium circles along edges (not diagonals)
    3. Fill interior with smaller circles
    """
    circles = []

    # Phase 1: Corner circles (4 large circles)
    # Start with aggressive corner sizes, will optimize later
    corner_positions = [
        (0.12, 0.12),   # bottom-left
        (0.88, 0.12),   # bottom-right
        (0.12, 0.88),   # top-left
        (0.88, 0.88)    # top-right
    ]

    for cx, cy in corner_positions:
        r = 0.11  # Start with large radius for corners
        circles.append((cx, cy, r))

    # Phase 2: Edge circles (8 medium circles along edges, avoiding diagonals)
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

    # Phase 3: Interior fill with greedy placement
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
            # Remove this candidate
            candidates = [(x, y) for x, y in candidates
                         if abs(x - best_circle[0]) > 0.05 or abs(y - best_circle[1]) > 0.05]

    # If we still need more circles, add tiny ones anywhere they fit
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
            # Emergency: just place a very tiny circle
            x, y = 0.5 + np.random.uniform(-0.1, 0.1), 0.5 + np.random.uniform(-0.1, 0.1)
            circles.append((x, y, 0.01))

    return circles[:NUM_CIRCLES]


def to_params(circles):
    """Convert circles list to parameter array."""
    return np.array([v for x, y, r in circles for v in (x, y, r)])


def from_params(params):
    """Convert parameter array to circles list."""
    return [(params[i*3], params[i*3+1], params[i*3+2]) for i in range(NUM_CIRCLES)]


def bounds_constraint(params):
    """Boundary constraints for SLSQP."""
    circles = from_params(params)
    c = []
    for x, y, r in circles:
        c.extend([x - r, 1 - x - r, y - r, 1 - y - r])
    return np.array(c)


def overlap_constraint(params):
    """Overlap constraints for SLSQP."""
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
    """Refine solution using SLSQP optimization."""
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
        return from_params(result.x)
    except:
        return init_circles


def main():
    """Main execution: generate and optimize corner emphasis solution."""

    # Generate corner emphasis initialization
    init_circles = corner_emphasis_init()

    # Refine with SLSQP
    final_circles = slsqp_refine(init_circles, maxiter=300)

    # Calculate score
    total_score = sum(r for _, _, r in final_circles)

    # Output JSON
    result = {
        "agent": "agent_1",
        "circles": [[x, y, r] for x, y, r in final_circles],
        "num_circles": NUM_CIRCLES,
        "score": round(total_score, 6)
    }

    print(json.dumps(result))


if __name__ == "__main__":
    main()
