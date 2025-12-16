"""
Gen4 Agent 2: Adaptive Corner Geometry with Dynamic Fill
Strategy: Multi-start corner arrangements with adaptive radii and SLSQP refinement

Building on Gen3 Agent 1's 99.62% success, this agent tests 5+ fundamentally
different corner arrangements to explore diverse local optima.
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


def find_max_radius(x, y, existing_circles, max_r=0.15, min_r=0.01, iterations=15):
    """Binary search for maximum radius at given position."""
    r_max = max_r
    r_min = min_r

    for _ in range(iterations):
        r = (r_max + r_min) / 2
        if is_valid_placement(x, y, r, existing_circles):
            r_min = r
        else:
            r_max = r

    return r_min


def strategy_1_square_corners():
    """Strategy 1: Classic 4-corner square layout (baseline from Gen3)."""
    circles = []

    # 4 corners with large circles
    corner_positions = [
        (0.12, 0.12),   # bottom-left
        (0.88, 0.12),   # bottom-right
        (0.12, 0.88),   # top-left
        (0.88, 0.88)    # top-right
    ]

    for cx, cy in corner_positions:
        r = 0.11
        circles.append((cx, cy, r))

    # Edge circles
    edge_positions = [
        (0.35, 0.08), (0.65, 0.08),  # bottom
        (0.35, 0.92), (0.65, 0.92),  # top
        (0.08, 0.35), (0.08, 0.65),  # left
        (0.92, 0.35), (0.92, 0.65),  # right
    ]

    for ex, ey in edge_positions:
        r = find_max_radius(ex, ey, circles, max_r=0.09)
        if r > 0.02:
            circles.append((ex, ey, r))

    # Interior fill
    circles = greedy_interior_fill(circles)
    return circles


def strategy_2_extended_corners():
    """Strategy 2: Extended corners with 6 circles (2 per corner region)."""
    circles = []

    # Double corners - 2 circles per corner region
    corner_regions = [
        [(0.10, 0.10), (0.18, 0.10)],  # bottom-left
        [(0.90, 0.10), (0.82, 0.10)],  # bottom-right
        [(0.10, 0.90), (0.10, 0.82)],  # top-left
        [(0.90, 0.90), (0.90, 0.82)],  # top-right
    ]

    for region in corner_regions:
        for cx, cy in region:
            r = find_max_radius(cx, cy, circles, max_r=0.10)
            if r > 0.02:
                circles.append((cx, cy, r))

    # Fewer edge circles since corners are extended
    edge_positions = [
        (0.50, 0.07),  # bottom center
        (0.50, 0.93),  # top center
        (0.07, 0.50),  # left center
        (0.93, 0.50),  # right center
    ]

    for ex, ey in edge_positions:
        r = find_max_radius(ex, ey, circles, max_r=0.08)
        if r > 0.02:
            circles.append((ex, ey, r))

    circles = greedy_interior_fill(circles)
    return circles


def strategy_3_diamond_pattern():
    """Strategy 3: Diamond pattern with circles at diagonal emphasis."""
    circles = []

    # Corners pushed slightly inward
    corner_positions = [
        (0.14, 0.14),
        (0.86, 0.14),
        (0.14, 0.86),
        (0.86, 0.86)
    ]

    for cx, cy in corner_positions:
        r = 0.10
        circles.append((cx, cy, r))

    # Diagonal emphasis - circles along diagonals
    diagonal_positions = [
        (0.30, 0.30), (0.70, 0.30),  # bottom diagonals
        (0.30, 0.70), (0.70, 0.70),  # top diagonals
    ]

    for dx, dy in diagonal_positions:
        r = find_max_radius(dx, dy, circles, max_r=0.09)
        if r > 0.02:
            circles.append((dx, dy, r))

    # Edge positions
    edge_positions = [
        (0.50, 0.08), (0.50, 0.92),
        (0.08, 0.50), (0.92, 0.50),
    ]

    for ex, ey in edge_positions:
        r = find_max_radius(ex, ey, circles, max_r=0.08)
        if r > 0.02:
            circles.append((ex, ey, r))

    circles = greedy_interior_fill(circles)
    return circles


def strategy_4_asymmetric_corners():
    """Strategy 4: Asymmetric corner sizes for diverse optimization."""
    circles = []

    # Varying corner radii
    corner_configs = [
        (0.11, 0.11, 0.11),  # bottom-left (large)
        (0.89, 0.11, 0.10),  # bottom-right (medium)
        (0.11, 0.89, 0.10),  # top-left (medium)
        (0.89, 0.89, 0.12),  # top-right (extra large)
    ]

    for cx, cy, r in corner_configs:
        circles.append((cx, cy, r))

    # Compensating edge placement
    edge_positions = [
        (0.32, 0.07), (0.68, 0.07),  # bottom
        (0.32, 0.93), (0.68, 0.93),  # top
        (0.07, 0.32), (0.07, 0.68),  # left
        (0.93, 0.32), (0.93, 0.68),  # right
    ]

    for ex, ey in edge_positions:
        r = find_max_radius(ex, ey, circles, max_r=0.09)
        if r > 0.02:
            circles.append((ex, ey, r))

    circles = greedy_interior_fill(circles)
    return circles


def strategy_5_mixed_edge_corner():
    """Strategy 5: Balanced edge and corner emphasis."""
    circles = []

    # Moderate corner circles
    corner_positions = [
        (0.13, 0.13), (0.87, 0.13),
        (0.13, 0.87), (0.87, 0.87)
    ]

    for cx, cy in corner_positions:
        r = 0.10
        circles.append((cx, cy, r))

    # Strong edge emphasis with more circles
    edge_positions = [
        (0.28, 0.07), (0.50, 0.07), (0.72, 0.07),  # bottom
        (0.28, 0.93), (0.50, 0.93), (0.72, 0.93),  # top
        (0.07, 0.28), (0.07, 0.50), (0.07, 0.72),  # left
        (0.93, 0.28), (0.93, 0.50), (0.93, 0.72),  # right
    ]

    for ex, ey in edge_positions:
        r = find_max_radius(ex, ey, circles, max_r=0.07)
        if r > 0.02:
            circles.append((ex, ey, r))

    circles = greedy_interior_fill(circles)
    return circles


def strategy_6_tight_corners():
    """Strategy 6: Very tight corner placement for maximum corner radii."""
    circles = []

    # Corners very close to edges
    corner_positions = [
        (0.095, 0.095),
        (0.905, 0.095),
        (0.095, 0.905),
        (0.905, 0.905)
    ]

    for cx, cy in corner_positions:
        r = find_max_radius(cx, cy, circles, max_r=0.095)
        circles.append((cx, cy, r))

    # Edge positions with adaptive spacing
    edge_positions = [
        (0.30, 0.07), (0.50, 0.07), (0.70, 0.07),  # bottom
        (0.30, 0.93), (0.50, 0.93), (0.70, 0.93),  # top
        (0.07, 0.30), (0.07, 0.50), (0.07, 0.70),  # left
        (0.93, 0.30), (0.93, 0.50), (0.93, 0.70),  # right
    ]

    for ex, ey in edge_positions:
        r = find_max_radius(ex, ey, circles, max_r=0.08)
        if r > 0.02:
            circles.append((ex, ey, r))

    circles = greedy_interior_fill(circles)
    return circles


def greedy_interior_fill(circles):
    """Fill remaining space with greedy placement."""
    remaining = NUM_CIRCLES - len(circles)

    if remaining <= 0:
        return circles[:NUM_CIRCLES]

    # Create candidate grid for interior
    candidates = []
    for x in np.linspace(0.20, 0.80, 10):
        for y in np.linspace(0.20, 0.80, 10):
            candidates.append((x, y))

    # Greedy placement
    for _ in range(remaining):
        best_circle = None
        best_radius = 0

        for cx, cy in candidates:
            r = find_max_radius(cx, cy, circles, max_r=0.15)

            if r > best_radius:
                best_radius = r
                best_circle = (cx, cy, r)

        if best_circle and best_radius > 0.01:
            circles.append(best_circle)
            # Remove nearby candidates
            candidates = [(x, y) for x, y in candidates
                         if abs(x - best_circle[0]) > 0.05 or abs(y - best_circle[1]) > 0.05]
        else:
            break

    # Fill any remaining with random placement
    while len(circles) < NUM_CIRCLES:
        placed = False
        for _ in range(50):
            x = np.random.uniform(0.1, 0.9)
            y = np.random.uniform(0.1, 0.9)
            r = find_max_radius(x, y, circles, max_r=0.05, min_r=0.01)
            if r > 0.01:
                circles.append((x, y, r))
                placed = True
                break

        if not placed:
            # Emergency placement
            x, y = 0.5 + np.random.uniform(-0.2, 0.2), 0.5 + np.random.uniform(-0.2, 0.2)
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


def slsqp_refine(init_circles, maxiter=350):
    """Refine solution using SLSQP optimization with increased iterations."""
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
        return from_params(result.x), -result.fun
    except:
        score = sum(r for _, _, r in init_circles)
        return init_circles, score


def validate_solution(circles, eps=1e-6):
    """Validate a solution meets all constraints."""
    if len(circles) != NUM_CIRCLES:
        return False

    # Check boundaries and positive radii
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


def main():
    """Main execution: test multiple corner strategies and return best."""

    # All strategies to test
    strategies = [
        ("square_corners", strategy_1_square_corners),
        ("extended_corners", strategy_2_extended_corners),
        ("diamond_pattern", strategy_3_diamond_pattern),
        ("asymmetric_corners", strategy_4_asymmetric_corners),
        ("mixed_edge_corner", strategy_5_mixed_edge_corner),
        ("tight_corners", strategy_6_tight_corners),
    ]

    best_circles = None
    best_score = 0
    best_strategy = None

    # Test each strategy
    for name, strategy_func in strategies:
        try:
            # Generate initialization
            init_circles = strategy_func()

            # Validate initialization
            if not validate_solution(init_circles):
                continue

            # Refine with SLSQP
            refined_circles, score = slsqp_refine(init_circles, maxiter=350)

            # Validate refined solution
            if validate_solution(refined_circles) and score > best_score:
                best_score = score
                best_circles = refined_circles
                best_strategy = name

        except Exception:
            # Skip failed strategies
            continue

    # Fallback to strategy 1 if nothing worked
    if best_circles is None:
        init_circles = strategy_1_square_corners()
        best_circles, best_score = slsqp_refine(init_circles, maxiter=350)
        best_strategy = "square_corners_fallback"

    # Final validation
    if not validate_solution(best_circles):
        # Emergency: return a simple valid solution
        best_circles = strategy_1_square_corners()
        best_score = sum(r for _, _, r in best_circles)

    # Output JSON
    result = {
        "agent": "agent_2",
        "circles": [[x, y, r] for x, y, r in best_circles],
        "num_circles": NUM_CIRCLES,
        "score": round(best_score, 6)
    }

    print(json.dumps(result))


if __name__ == "__main__":
    main()
