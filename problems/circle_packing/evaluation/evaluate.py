"""Circle packing evaluator - validates and scores circle packing solutions."""

import json
import sys
import math
from typing import List, Tuple, Optional

# Benchmark from AlphaEvolve
BENCHMARK = 2.635
NUM_CIRCLES = 26


def validate(circles: List[Tuple[float, float, float]], eps: float = 1e-6) -> dict:
    """
    Validate a circle packing solution.

    Args:
        circles: List of (x, y, r) tuples
        eps: Tolerance for constraint checking

    Returns:
        Dictionary with 'valid' boolean and 'errors' list
    """
    errors = []

    # Check count
    if len(circles) != NUM_CIRCLES:
        errors.append(f"Expected {NUM_CIRCLES} circles, got {len(circles)}")
        return {"valid": False, "errors": errors}

    # Check each circle
    for i, (x, y, r) in enumerate(circles):
        # Positive radius
        if r <= 0:
            errors.append(f"Circle {i}: radius {r} must be positive")

        # Boundary constraints
        if x - r < -eps:
            errors.append(f"Circle {i}: left boundary violation (x-r = {x-r:.6f})")
        if x + r > 1 + eps:
            errors.append(f"Circle {i}: right boundary violation (x+r = {x+r:.6f})")
        if y - r < -eps:
            errors.append(f"Circle {i}: bottom boundary violation (y-r = {y-r:.6f})")
        if y + r > 1 + eps:
            errors.append(f"Circle {i}: top boundary violation (y+r = {y+r:.6f})")

    # Check overlaps
    for i in range(len(circles)):
        x1, y1, r1 = circles[i]
        for j in range(i + 1, len(circles)):
            x2, y2, r2 = circles[j]
            dist = math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
            min_dist = r1 + r2
            if dist < min_dist - eps:
                overlap = min_dist - dist
                errors.append(
                    f"Circles {i} and {j}: overlap by {overlap:.6f} "
                    f"(dist={dist:.6f}, min={min_dist:.6f})"
                )

    return {"valid": len(errors) == 0, "errors": errors}


def score(circles: List[Tuple[float, float, float]]) -> float:
    """
    Calculate the score (sum of radii) for a valid solution.

    Args:
        circles: List of (x, y, r) tuples

    Returns:
        Sum of all radii
    """
    return sum(r for _, _, r in circles)


def evaluate(
    solution: dict,
    benchmark: Optional[float] = None
) -> dict:
    """
    Full evaluation of a circle packing solution.

    Args:
        solution: Dictionary with 'circles' key containing list of [x, y, r]
        benchmark: Optional benchmark value (defaults to BENCHMARK)

    Returns:
        Evaluation result dictionary
    """
    if benchmark is None:
        benchmark = BENCHMARK

    # Extract circles
    if "circles" not in solution:
        return {
            "valid": False,
            "score": 0,
            "error": "Missing 'circles' key in solution"
        }

    # Convert to tuples
    try:
        circles = [(c[0], c[1], c[2]) for c in solution["circles"]]
    except (IndexError, TypeError) as e:
        return {
            "valid": False,
            "score": 0,
            "error": f"Invalid circle format: {e}"
        }

    # Validate
    validation = validate(circles)

    if not validation["valid"]:
        return {
            "valid": False,
            "score": 0,
            "errors": validation["errors"][:5],  # Limit error output
            "num_errors": len(validation["errors"])
        }

    # Score
    total_score = score(circles)
    pct = (total_score / benchmark) * 100

    # Statistics
    radii = [r for _, _, r in circles]

    return {
        "valid": True,
        "score": round(total_score, 6),
        "pct_benchmark": round(pct, 2),
        "benchmark": benchmark,
        "num_circles": len(circles),
        "stats": {
            "min_radius": round(min(radii), 6),
            "max_radius": round(max(radii), 6),
            "avg_radius": round(sum(radii) / len(radii), 6)
        }
    }


def visualize(circles: List[Tuple[float, float, float]], output_path: str = None):
    """
    Create a visualization of the circle packing.

    Args:
        circles: List of (x, y, r) tuples
        output_path: Path to save the image (optional)
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches

        fig, ax = plt.subplots(1, 1, figsize=(8, 8))

        # Draw unit square
        square = patches.Rectangle((0, 0), 1, 1, fill=False, edgecolor='black', linewidth=2)
        ax.add_patch(square)

        # Draw circles
        colors = plt.cm.viridis([i / len(circles) for i in range(len(circles))])
        for i, (x, y, r) in enumerate(circles):
            circle = patches.Circle((x, y), r, fill=True, facecolor=colors[i],
                                     edgecolor='black', alpha=0.7)
            ax.add_patch(circle)

        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.set_aspect('equal')
        ax.set_title(f'Circle Packing: n={len(circles)}, sum(r)={score(circles):.4f}')

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"Saved visualization to {output_path}")
        else:
            plt.show()

        plt.close()

    except ImportError:
        print("matplotlib not available for visualization")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python evaluate.py <solution.json> [--visualize output.png]")
        sys.exit(1)

    # Load solution
    with open(sys.argv[1]) as f:
        solution = json.load(f)

    # Evaluate
    result = evaluate(solution)
    print(json.dumps(result, indent=2))

    # Visualize if requested
    if "--visualize" in sys.argv:
        viz_idx = sys.argv.index("--visualize")
        output_path = sys.argv[viz_idx + 1] if viz_idx + 1 < len(sys.argv) else None
        circles = [(c[0], c[1], c[2]) for c in solution["circles"]]
        visualize(circles, output_path)
