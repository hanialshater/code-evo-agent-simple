#!/usr/bin/env python3
"""
Gen5 Agent 2: Ensemble of Top 4 Corner Variant Strategies
Strategy: Combine all proven approaches from Gen1-4 to maximize success probability

This agent tests 4 elite strategies in parallel:
- Strategy A: Tight corners (Gen4 Agent 2 - 99.62%)
- Strategy B: Mixed edge+corner (Gen4 Agent 2 variant - 99.50%)
- Strategy C: Gen3 Agent 1 corner emphasis (99.62% baseline)
- Strategy D: Gen2 Agent 1 multi-start diagonal (99.00% - for diversity)

Returns best result with strategy metadata.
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


def greedy_interior_fill(circles, target_count=NUM_CIRCLES):
    """Fill remaining space with greedy placement."""
    remaining = target_count - len(circles)

    if remaining <= 0:
        return circles[:target_count]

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
    while len(circles) < target_count:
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

    return circles[:target_count]


# ============================================================================
# STRATEGY A: TIGHT CORNERS (Gen4 Agent 2 winning strategy)
# ============================================================================

def strategy_a_tight_corners():
    """Strategy A: Very tight corner placement for maximum corner radii."""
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


# ============================================================================
# STRATEGY B: MIXED EDGE+CORNER (Gen4 Agent 2 variant)
# ============================================================================

def strategy_b_mixed_edge_corner():
    """Strategy B: Balanced edge and corner emphasis."""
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


# ============================================================================
# STRATEGY C: CORNER EMPHASIS GEOMETRY (Gen3 Agent 1)
# ============================================================================

def strategy_c_corner_emphasis():
    """
    Strategy C: Corner emphasis geometry from Gen3 Agent 1.
    Place large circles at 4 corners, medium on edges, fill interior gaps.
    """
    circles = []

    # Phase 1: Corner circles (4 large circles)
    corner_positions = [
        (0.12, 0.12),   # bottom-left
        (0.88, 0.12),   # bottom-right
        (0.12, 0.88),   # top-left
        (0.88, 0.88)    # top-right
    ]

    for cx, cy in corner_positions:
        r = 0.11  # Start with large radius for corners
        circles.append((cx, cy, r))

    # Phase 2: Edge circles (8 medium circles along edges)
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


# ============================================================================
# STRATEGY D: DIAGONAL LAYERING (Gen2 Agent 1 - multi-start foundation)
# ============================================================================

def strategy_d_diagonal_layering():
    """Strategy D: Enhanced diagonal layering pattern from Gen2."""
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


# ============================================================================
# SLSQP OPTIMIZATION
# ============================================================================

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


def slsqp_refine(init_circles, maxiter=450):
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
            options={'maxiter': maxiter, 'ftol': 1e-10}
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


# ============================================================================
# MAIN ENSEMBLE LOGIC
# ============================================================================

def main():
    """Main execution: test all 4 elite strategies and return best."""

    # All strategies to test
    strategies = [
        ("Strategy A: Tight Corners", strategy_a_tight_corners),
        ("Strategy B: Mixed Edge+Corner", strategy_b_mixed_edge_corner),
        ("Strategy C: Corner Emphasis", strategy_c_corner_emphasis),
        ("Strategy D: Diagonal Layering", strategy_d_diagonal_layering),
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

            # Refine with SLSQP (450 iterations, ftol=1e-10)
            refined_circles, score = slsqp_refine(init_circles, maxiter=450)

            # Validate refined solution
            if validate_solution(refined_circles) and score > best_score:
                best_score = score
                best_circles = refined_circles
                best_strategy = name

        except Exception:
            # Skip failed strategies
            continue

    # Fallback to tight corners if nothing worked
    if best_circles is None:
        init_circles = strategy_a_tight_corners()
        best_circles, best_score = slsqp_refine(init_circles, maxiter=450)
        best_strategy = "Strategy A: Tight Corners (fallback)"

    # Final validation
    if not validate_solution(best_circles):
        # Emergency: return a simple valid solution
        best_circles = strategy_c_corner_emphasis()
        best_score = sum(r for _, _, r in best_circles)
        best_strategy = "Strategy C: Corner Emphasis (emergency)"

    # Output JSON with strategy metadata
    result = {
        "agent": "agent_2",
        "circles": [[x, y, r] for x, y, r in best_circles],
        "num_circles": NUM_CIRCLES,
        "score": round(best_score, 6),
        "winning_strategy": best_strategy
    }

    print(json.dumps(result))


if __name__ == "__main__":
    main()
