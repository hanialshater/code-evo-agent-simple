"""
Gen5 Agent 1: Aggressive SLSQP Polish with Post-Optimization Refinement
Strategy: Ultra-aggressive optimization with post-SLSQP perturbation refinement

Building on Gen4 Agent 2's tight corners approach (99.62%), this agent applies:
1. Tight corners initialization (best from Gen4)
2. Ultra-aggressive SLSQP (500 iter, ftol=1e-11)
3. Post-optimization perturbation refinement
4. Multi-variant ensemble selection

Target: 99.8%+ (2.631+)
"""

import json
import math
import numpy as np
from scipy.optimize import minimize, NonlinearConstraint
import time

NUM_CIRCLES = 26
TIMEOUT = 14  # Leave 1s margin for safety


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


def find_max_radius(x, y, existing_circles, max_r=0.15, min_r=0.01, iterations=20):
    """Binary search for maximum radius at given position (increased iterations)."""
    r_max = max_r
    r_min = min_r

    for _ in range(iterations):
        r = (r_max + r_min) / 2
        if is_valid_placement(x, y, r, existing_circles):
            r_min = r
        else:
            r_max = r

    return r_min


def tight_corners_initialization():
    """Tight corners strategy - proven best from Gen4 Agent 2."""
    circles = []

    # Corners very close to edges (0.095 from edge)
    corner_positions = [
        (0.095, 0.095),
        (0.905, 0.095),
        (0.095, 0.905),
        (0.905, 0.905)
    ]

    for cx, cy in corner_positions:
        r = find_max_radius(cx, cy, circles, max_r=0.095)
        circles.append((cx, cy, r))

    # Edge positions with optimal spacing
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


def mixed_edge_initialization():
    """Mixed edge/corner strategy - alternative from Gen4."""
    circles = []

    # Moderate corner circles
    corner_positions = [
        (0.13, 0.13), (0.87, 0.13),
        (0.13, 0.87), (0.87, 0.87)
    ]

    for cx, cy in corner_positions:
        r = 0.10
        circles.append((cx, cy, r))

    # Strong edge emphasis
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


def square_corners_initialization():
    """Classic square corners - stable baseline."""
    circles = []

    # 4 corners with large circles
    corner_positions = [
        (0.12, 0.12),
        (0.88, 0.12),
        (0.12, 0.88),
        (0.88, 0.88)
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
    """Overlap constraints for SLSQP with tight tolerance."""
    circles = from_params(params)
    c = []
    eps = 1e-9  # Ultra-tight constraint tolerance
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


def aggressive_slsqp_refine(init_circles, maxiter=500):
    """Ultra-aggressive SLSQP refinement with tight convergence."""
    try:
        result = minimize(
            objective,
            to_params(init_circles),
            method='SLSQP',
            bounds=[(0, 1), (0, 1), (0.01, 0.15)] * NUM_CIRCLES,
            constraints=[
                NonlinearConstraint(bounds_constraint, 0, np.inf, jac='cs'),
                NonlinearConstraint(overlap_constraint, 0, np.inf, jac='cs')
            ],
            options={
                'maxiter': maxiter,
                'ftol': 1e-11,  # Ultra-tight convergence
                'disp': False
            }
        )
        return from_params(result.x), -result.fun
    except:
        score = sum(r for _, _, r in init_circles)
        return init_circles, score


def perturb_and_refine(circles, perturbation_pct=0.02):
    """
    Post-optimization perturbation refinement.

    Identify circles with most potential and perturb their radii,
    then re-optimize to potentially find better local optimum.
    """
    # Sort circles by radius to identify candidates for growth
    indexed_circles = [(i, circles[i]) for i in range(len(circles))]
    indexed_circles.sort(key=lambda x: x[1][2], reverse=True)

    # Take top 3 largest circles as perturbation candidates
    perturbed_circles = list(circles)

    for i in range(min(3, len(indexed_circles))):
        idx, (x, y, r) = indexed_circles[i]
        # Increase radius by perturbation percentage
        new_r = min(r * (1 + perturbation_pct), 0.15)
        perturbed_circles[idx] = (x, y, new_r)

    # Re-optimize with shorter iteration budget
    try:
        refined_circles, score = aggressive_slsqp_refine(perturbed_circles, maxiter=200)
        return refined_circles, score
    except:
        return circles, sum(r for _, _, r in circles)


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
    """Main execution: ensemble of strategies with aggressive polish."""
    start_time = time.time()

    # Define 3 initialization strategies
    strategies = [
        ("tight_corners", tight_corners_initialization),
        ("mixed_edge", mixed_edge_initialization),
        ("square_corners", square_corners_initialization),
    ]

    best_circles = None
    best_score = 0
    best_strategy = None

    # Test each strategy with full pipeline
    for name, strategy_func in strategies:
        # Check timeout
        if time.time() - start_time > TIMEOUT:
            break

        try:
            # Phase 1: Generate initialization
            init_circles = strategy_func()

            if not validate_solution(init_circles):
                continue

            # Phase 2: Aggressive SLSQP refinement
            refined_circles, score = aggressive_slsqp_refine(init_circles, maxiter=500)

            if not validate_solution(refined_circles):
                continue

            # Phase 3: Post-optimization perturbation refinement
            # Try multiple perturbation levels
            for perturb_pct in [0.01, 0.02, 0.03]:
                # Check timeout
                if time.time() - start_time > TIMEOUT:
                    break

                perturbed_circles, perturbed_score = perturb_and_refine(
                    refined_circles,
                    perturbation_pct=perturb_pct
                )

                if validate_solution(perturbed_circles) and perturbed_score > score:
                    refined_circles = perturbed_circles
                    score = perturbed_score

            # Update best if improved
            if score > best_score:
                best_score = score
                best_circles = refined_circles
                best_strategy = name

        except Exception:
            # Skip failed strategies
            continue

    # Fallback to tight corners if nothing worked
    if best_circles is None:
        init_circles = tight_corners_initialization()
        best_circles, best_score = aggressive_slsqp_refine(init_circles, maxiter=500)
        best_strategy = "tight_corners_fallback"

    # Final validation
    if not validate_solution(best_circles):
        # Emergency: return a simple valid solution
        best_circles = tight_corners_initialization()
        best_score = sum(r for _, _, r in best_circles)

    # Output JSON
    result = {
        "agent": "agent_1",
        "circles": [[x, y, r] for x, y, r in best_circles],
        "num_circles": NUM_CIRCLES,
        "score": round(best_score, 6)
    }

    print(json.dumps(result))


if __name__ == "__main__":
    main()
