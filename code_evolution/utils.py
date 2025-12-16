"""Utility functions for code evolution."""

import json
from pathlib import Path
from typing import Optional


def load_problem_config(problem_dir: str) -> dict:
    """
    Load problem configuration from problem.md and config.json.

    Args:
        problem_dir: Path to the problem directory

    Returns:
        Dictionary with problem configuration
    """
    problem_dir = Path(problem_dir)

    config = {
        "name": problem_dir.name,
        "dir": str(problem_dir),
        "description": "",
        "benchmark": None,
        "solution_format": None
    }

    # Load from config.json if exists
    config_file = problem_dir / "config.json"
    if config_file.exists():
        with open(config_file) as f:
            config.update(json.load(f))

    # Load description from problem.md if exists
    problem_md = problem_dir / "problem.md"
    if problem_md.exists():
        config["description"] = problem_md.read_text()

    return config


def ensure_generation_dir(problem_dir: str, generation: int) -> Path:
    """
    Ensure the generation directory exists.

    Returns:
        Path to the generation directory
    """
    gen_dir = Path(problem_dir) / "generations" / f"gen{generation}"
    gen_dir.mkdir(parents=True, exist_ok=True)
    return gen_dir


def save_generation_results(
    problem_dir: str,
    generation: int,
    results: list
) -> Path:
    """
    Save generation results to JSON file.

    Returns:
        Path to the results file
    """
    gen_dir = ensure_generation_dir(problem_dir, generation)
    results_file = gen_dir / "results.json"

    with open(results_file, "w") as f:
        json.dump({
            "generation": generation,
            "results": results
        }, f, indent=2)

    return results_file


def format_agent_prompt(
    problem_description: str,
    approach: str,
    output_path: str,
    template: str = "",
    archive_best: Optional[str] = None
) -> str:
    """
    Format the prompt for an agent.

    Args:
        problem_description: The problem definition
        approach: The specific approach for this agent
        output_path: Where the agent should write its solution
        template: Optional solution template
        archive_best: Optional best solution code for reference

    Returns:
        Formatted prompt string
    """
    prompt = f'''You are an autonomous optimization agent. Your task is to implement a solution.

## Problem
{problem_description}

## Your Approach
{approach}

## Output Requirements
1. Write your solution to: {output_path}
2. Solution must be valid Python that prints JSON to stdout
3. Include validation before output
4. Print progress during optimization

'''

    if archive_best:
        prompt += f'''## Reference: Current Best Solution
```python
{archive_best}
```

'''

    if template:
        prompt += f'''## Solution Template
```python
{template}
```

'''

    prompt += '''## Important
- Your solution MUST print valid JSON as the last line of output
- The JSON must contain the solution in the format specified by the problem
- Validate your solution before printing
- You have full autonomy to implement the approach as you see fit
'''

    return prompt
