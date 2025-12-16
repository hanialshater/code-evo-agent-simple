# Circle Packing in Unit Square

## Objective

**Maximize** the sum of radii for 26 circles packed inside a unit square [0,1]×[0,1].

## Constraints

1. **Boundary**: Each circle must stay fully within the square
   - For each circle (x, y, r): `r ≤ x ≤ 1-r` and `r ≤ y ≤ 1-r`

2. **Non-overlap**: No two circles may overlap
   - For all pairs (i, j) where i < j: `distance(center_i, center_j) ≥ r_i + r_j`

## Solution Format

```python
circles = [(x1, y1, r1), (x2, y2, r2), ..., (x26, y26, r26)]
```

Each tuple contains:
- `x`: x-coordinate of center (0 to 1)
- `y`: y-coordinate of center (0 to 1)
- `r`: radius (must be positive, typically 0.01 to 0.15)

## Output Format

Your solution script must print JSON to stdout:

```json
{
    "agent": "your_agent_name",
    "circles": [[x, y, r], [x, y, r], ...],
    "num_circles": 26,
    "score": 2.619
}
```

## Benchmark

| Source | Score | Notes |
|--------|-------|-------|
| AlphaEvolve | 2.635 | Best known |
| Target (99%) | 2.609 | Acceptable solution |
| Baseline | 1.97 | Simple heuristic |

## Proven Approaches

### 1. Multi-Start SLSQP (Best: 99.4%)
Generate 5+ diverse heuristic initializations, refine each with SLSQP, select best.

```python
heuristics = [dense_grid(), corner_emphasis(), layered(), random_seed(), spiral()]
for name, init in heuristics:
    refined = slsqp_refine(init, maxiter=300)
    if score(refined) > best_score:
        best = refined
```

### 2. Genetic Algorithm + SLSQP (97.6%)
Evolve population, refine best with gradient optimization.

### 3. Cascading Local Improvements (97.6%)
Iteratively expand radii and adjust positions.

## SLSQP Template

```python
from scipy.optimize import minimize, NonlinearConstraint
import numpy as np

def to_params(circles):
    return np.array([v for x,y,r in circles for v in (x,y,r)])

def from_params(params):
    return [(params[i*3], params[i*3+1], params[i*3+2]) for i in range(26)]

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
            x1,y1,r1 = circles[i]
            x2,y2,r2 = circles[j]
            dist = np.sqrt((x1-x2)**2 + (y1-y2)**2)
            c.append(dist - (r1+r2) - eps)
    return np.array(c)

def objective(params):
    return -sum(r for _,_,r in from_params(params))

result = minimize(
    objective,
    to_params(init_circles),
    method='SLSQP',
    bounds=[(0,1), (0,1), (0.01, 0.15)] * 26,
    constraints=[
        NonlinearConstraint(bounds_constraint, 0, np.inf),
        NonlinearConstraint(overlap_constraint, 0, np.inf)
    ],
    options={'maxiter': 300, 'ftol': 1e-9}
)
final_circles = from_params(result.x)
```

## Validation

```python
def validate(circles, eps=1e-6):
    if len(circles) != 26:
        return False
    # Boundary check
    for x, y, r in circles:
        if r <= 0 or x-r < -eps or x+r > 1+eps or y-r < -eps or y+r > 1+eps:
            return False
    # Overlap check
    for i in range(len(circles)):
        for j in range(i+1, len(circles)):
            x1,y1,r1 = circles[i]
            x2,y2,r2 = circles[j]
            dist = np.sqrt((x1-x2)**2 + (y1-y2)**2)
            if dist < r1 + r2 - eps:
                return False
    return True
```

## Tips

1. **Multi-start is critical** - Different initializations find different local optima
2. **NonlinearConstraint > penalty methods** - Direct constraints converge better
3. **Validate before scoring** - Invalid solutions should score 0
4. **300 iterations usually sufficient** - Convergence by ~200 iterations
5. **Diverse heuristics matter** - Grid, corner, layered, random, spiral all find different optima
