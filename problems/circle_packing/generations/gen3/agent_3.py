#!/usr/bin/env python3
"""
Agent 3 - Gen 3: Ensemble of Winners
Strategy: Run multiple proven initialization patterns in parallel, select best
- Diagonal layering (proven 99.42%)
- Grid-based (proven 98.70%)
- Corner emphasis (innovation)
- Random aggressive expansion
"""

import json
import numpy as np
import time
from scipy.optimize import minimize, NonlinearConstraint

# Constants
NUM_CIRCLES = 26
MAX_TIME = 14.0  # Leave buffer for final validation

def to_params(circles):
    """Convert circle list to flat parameter array."""
    return np.array([v for x, y, r in circles for v in (x, y, r)])

def from_params(params):
    """Convert flat parameter array to circle list."""
    return [(params[i*3], params[i*3+1], params[i*3+2]) for i in range(NUM_CIRCLES)]

def bounds_constraint(params):
    """Boundary constraints: circles must stay within [0,1]x[0,1]."""
    circles = from_params(params)
    c = []
    for x, y, r in circles:
        c.extend([x-r, 1-x-r, y-r, 1-y-r])
    return np.array(c)

def overlap_constraint(params):
    """Non-overlap constraints: circles must not overlap."""
    circles = from_params(params)
    c = []
    eps = 1e-7
    for i in range(NUM_CIRCLES):
        for j in range(i+1, NUM_CIRCLES):
            x1, y1, r1 = circles[i]
            x2, y2, r2 = circles[j]
            dist = np.sqrt((x1-x2)**2 + (y1-y2)**2)
            c.append(dist - (r1+r2) - eps)
    return np.array(c)

def objective(params):
    """Objective: maximize sum of radii (minimize negative sum)."""
    return -sum(r for _, _, r in from_params(params))

def validate(circles, eps=1e-6):
    """Quick validation check."""
    if len(circles) != NUM_CIRCLES:
        return False
    for x, y, r in circles:
        if r <= 0 or x-r < -eps or x+r > 1+eps or y-r < -eps or y+r > 1+eps:
            return False
    for i in range(NUM_CIRCLES):
        for j in range(i+1, NUM_CIRCLES):
            x1, y1, r1 = circles[i]
            x2, y2, r2 = circles[j]
            dist = np.sqrt((x1-x2)**2 + (y1-y2)**2)
            if dist < r1 + r2 - eps:
                return False
    return True

def score_circles(circles):
    """Calculate score (sum of radii)."""
    return sum(r for _, _, r in circles)

def remove_overlaps(circles, eps=1e-6):
    """Shrink circles to remove overlaps."""
    circles = list(circles)  # Make mutable copy
    changed = True
    max_iters = 50
    iters = 0
    while changed and iters < max_iters:
        changed = False
        iters += 1
        for i in range(len(circles)):
            x1, y1, r1 = circles[i]
            min_r = r1

            # Check boundaries
            min_r = min(min_r, x1, 1-x1, y1, 1-y1)

            # Check overlaps
            for j in range(len(circles)):
                if i == j:
                    continue
                x2, y2, r2 = circles[j]
                dist = np.sqrt((x1-x2)**2 + (y1-y2)**2)
                max_r = dist - r2 - eps
                if max_r < min_r:
                    min_r = max_r

            if min_r < r1 - 1e-8:
                circles[i] = (x1, y1, max(min_r, 0.01))
                changed = True

    return circles

def greedy_expand(circles, iterations=30):
    """Greedily expand circles without creating overlaps."""
    circles = list(circles)  # Make mutable copy
    for _ in range(iterations):
        improved = False
        for i in range(len(circles)):
            x, y, r = circles[i]

            # Find max possible radius
            max_r = min(x, 1-x, y, 1-y)

            for j in range(len(circles)):
                if i == j:
                    continue
                x2, y2, r2 = circles[j]
                dist = np.sqrt((x-x2)**2 + (y-y2)**2)
                max_r = min(max_r, dist - r2 - 1e-6)

            # Expand if possible
            if max_r > r + 1e-8:
                circles[i] = (x, y, max_r)
                improved = True

        if not improved:
            break

    return circles

def init_diagonal_layering():
    """Diagonal layering pattern (proven 99.42% in Gen1)."""
    circles = []

    # Main diagonal
    for i in range(6):
        x = 0.1 + i * 0.16
        y = 0.1 + i * 0.16
        circles.append((x, y, 0.09))

    # Anti-diagonal
    for i in range(6):
        x = 0.1 + i * 0.16
        y = 0.9 - i * 0.16
        circles.append((x, y, 0.09))

    # Fill gaps
    fill_positions = [
        (0.25, 0.5), (0.5, 0.25), (0.5, 0.75), (0.75, 0.5),
        (0.35, 0.65), (0.65, 0.35), (0.15, 0.5), (0.85, 0.5),
        (0.5, 0.15), (0.5, 0.85), (0.3, 0.3), (0.7, 0.7),
        (0.3, 0.7), (0.7, 0.3)
    ]

    for x, y in fill_positions:
        if len(circles) >= NUM_CIRCLES:
            break
        circles.append((x, y, 0.08))

    return circles[:NUM_CIRCLES]

def init_grid_based():
    """Grid-based pattern (proven 98.70% in Gen1)."""
    circles = []
    # 5x5 grid for 25 circles, plus 1 in center
    grid_size = 5
    spacing = 1.0 / (grid_size + 1)

    for i in range(grid_size):
        for j in range(grid_size):
            if len(circles) >= NUM_CIRCLES:
                break
            x = (i + 1) * spacing
            y = (j + 1) * spacing
            circles.append((x, y, 0.08))

    # Add center circle
    if len(circles) < NUM_CIRCLES:
        circles.append((0.5, 0.5, 0.08))

    return circles[:NUM_CIRCLES]

def init_corner_emphasis():
    """Corner emphasis - hexagonal packing in corners."""
    circles = []

    # Four corner clusters (hexagonal pattern)
    corners = [(0.2, 0.2), (0.8, 0.2), (0.2, 0.8), (0.8, 0.8)]
    hex_offsets = [
        (0, 0), (0.12, 0), (-0.12, 0),
        (0.06, 0.1), (-0.06, 0.1),
        (0.06, -0.1), (-0.06, -0.1)
    ]

    for cx, cy in corners:
        for dx, dy in hex_offsets:
            if len(circles) >= NUM_CIRCLES:
                break
            x = cx + dx
            y = cy + dy
            if 0.08 < x < 0.92 and 0.08 < y < 0.92:
                circles.append((x, y, 0.075))

    # Fill remaining
    while len(circles) < NUM_CIRCLES:
        circles.append((0.5, 0.5, 0.07))

    return circles[:NUM_CIRCLES]

def init_random_aggressive():
    """Random placement with aggressive initial radii."""
    circles = []
    np.random.seed(42)

    for i in range(NUM_CIRCLES):
        x = np.random.uniform(0.1, 0.9)
        y = np.random.uniform(0.1, 0.9)
        r = np.random.uniform(0.07, 0.12)
        circles.append((x, y, r))

    return circles

def init_hexagonal():
    """Hexagonal close packing initialization."""
    circles = []
    base_r = 0.09
    dx = base_r * 2.1  # Horizontal spacing
    dy = base_r * 1.8  # Vertical spacing (slightly compressed)

    # Create hexagonal rows
    y = base_r + 0.05
    row = 0
    while y < 1 - base_r - 0.05 and len(circles) < NUM_CIRCLES:
        # Offset every other row
        x_offset = (dx / 2) if row % 2 == 1 else 0
        x = base_r + 0.05 + x_offset

        while x < 1 - base_r - 0.05 and len(circles) < NUM_CIRCLES:
            circles.append((x, y, base_r))
            x += dx

        y += dy
        row += 1

    # Fill to 26 if needed
    while len(circles) < NUM_CIRCLES:
        circles.append((0.5, 0.5, 0.06))

    return circles[:NUM_CIRCLES]

def init_concentric():
    """Concentric layers - perimeter, inner, center (from Gen1 Agent 3)."""
    circles = []

    # Outer perimeter: small circles around edges
    perimeter_circles = [
        # Corners
        (0.065, 0.065, 0.065),
        (0.935, 0.065, 0.065),
        (0.065, 0.935, 0.065),
        (0.935, 0.935, 0.065),
        # Top edge
        (0.25, 0.065, 0.065),
        (0.50, 0.065, 0.065),
        (0.75, 0.065, 0.065),
        # Bottom edge
        (0.25, 0.935, 0.065),
        (0.50, 0.935, 0.065),
        (0.75, 0.935, 0.065),
        # Left edge
        (0.065, 0.33, 0.065),
        (0.065, 0.50, 0.065),
        (0.065, 0.67, 0.065),
        # Right edge
        (0.935, 0.33, 0.065),
        (0.935, 0.50, 0.065),
        (0.935, 0.67, 0.065),
    ]
    circles.extend(perimeter_circles)

    # Inner layer: medium circles
    inner_layer = [
        (0.25, 0.25, 0.072),
        (0.50, 0.25, 0.072),
        (0.75, 0.25, 0.072),
        (0.25, 0.50, 0.072),
        (0.75, 0.50, 0.072),
        (0.25, 0.75, 0.072),
        (0.50, 0.75, 0.072),
        (0.75, 0.75, 0.072),
    ]
    circles.extend(inner_layer)

    # Center circles: largest
    center_circles = [
        (0.42, 0.50, 0.075),
        (0.58, 0.50, 0.075),
    ]
    circles.extend(center_circles)

    return circles[:NUM_CIRCLES]

def init_horizontal_layers():
    """Horizontal layers with decreasing radii (from Gen1 Agent 3)."""
    circles = []

    # Configuration: [num_circles_in_layer, y_position, base_radius]
    layer_config = [
        (4, 0.10, 0.09),   # Bottom layer: 4 larger circles
        (5, 0.26, 0.08),   # Layer 2: 5 medium-large circles
        (5, 0.42, 0.075),  # Layer 3: 5 medium circles
        (6, 0.58, 0.07),   # Layer 4: 6 medium-small circles
        (6, 0.82, 0.065),  # Top layer: 6 smaller circles
    ]

    for num_in_layer, y_center, base_r in layer_config:
        spacing = 1.0 / (num_in_layer + 1)
        for i in range(num_in_layer):
            x = spacing * (i + 1)
            # Add slight variation
            r = base_r * (1.0 - 0.05 * (i % 2))
            circles.append((x, y_center, r))

    return circles[:NUM_CIRCLES]

def run_approach(name, init_fn, use_slsqp=False, slsqp_iters=100):
    """Run a single approach with initialization and optimization."""
    try:
        # Initialize
        circles = init_fn()
        circles = remove_overlaps(circles)
        circles = greedy_expand(circles, iterations=30)

        # Optional SLSQP refinement
        if use_slsqp:
            try:
                result = minimize(
                    objective,
                    to_params(circles),
                    method='SLSQP',
                    bounds=[(0, 1), (0, 1), (0.01, 0.15)] * NUM_CIRCLES,
                    constraints=[
                        NonlinearConstraint(bounds_constraint, 0, np.inf),
                        NonlinearConstraint(overlap_constraint, 0, np.inf)
                    ],
                    options={'maxiter': slsqp_iters, 'ftol': 1e-9}
                )
                if result.success:
                    circles = from_params(result.x)
            except:
                pass  # Fall back to greedy result

        # Validate and score
        if validate(circles):
            return circles, score_circles(circles)
        else:
            return circles, 0.0
    except:
        return [], 0.0

def main():
    start_time = time.time()

    best_circles = []
    best_score = 0.0
    best_name = ""

    # Test all 6 initialization patterns with SLSQP
    approaches = [
        ("concentric", init_concentric, 600),
        ("horizontal", init_horizontal_layers, 600),
        ("diagonal", init_diagonal_layering, 500),
        ("grid", init_grid_based, 400),
        ("corner", init_corner_emphasis, 300),
        ("hexagonal", init_hexagonal, 300),
    ]

    for name, init_fn, iters in approaches:
        if time.time() - start_time >= MAX_TIME - 1:
            break

        circles, sc = run_approach(name, init_fn, use_slsqp=True, slsqp_iters=iters)
        if sc > best_score:
            best_circles = circles
            best_score = sc
            best_name = name

    # Final validation
    if not validate(best_circles):
        # Fallback to safe concentric approach
        best_circles = init_concentric()
        best_circles = remove_overlaps(best_circles)
        best_circles = greedy_expand(best_circles, iterations=50)
        best_score = score_circles(best_circles)
        best_name = "fallback"

    # Output JSON
    result = {
        "agent": "agent_3",
        "circles": [[x, y, r] for x, y, r in best_circles],
        "num_circles": len(best_circles),
        "score": round(best_score, 6)
    }

    print(json.dumps(result))

if __name__ == "__main__":
    main()
