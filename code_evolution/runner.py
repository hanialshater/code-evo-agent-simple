"""Solution runner and evaluator utilities."""

import subprocess
import json
import sys
from pathlib import Path
from typing import Optional


def run_solution(solution_path: str, timeout: int = 15) -> dict:
    """
    Run a solution file and capture its JSON output.

    Args:
        solution_path: Path to the Python solution file
        timeout: Maximum execution time in seconds (default 15s to avoid timeouts)

    Returns:
        Dictionary with 'success', 'output', and optionally 'error'
    """
    solution_path = Path(solution_path)
    if not solution_path.exists():
        return {"success": False, "error": f"File not found: {solution_path}"}

    try:
        result = subprocess.run(
            [sys.executable, str(solution_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=solution_path.parent
        )

        if result.returncode != 0:
            return {
                "success": False,
                "error": f"Process exited with code {result.returncode}",
                "stderr": result.stderr,
                "stdout": result.stdout
            }

        # Try to parse JSON from stdout
        try:
            output = json.loads(result.stdout.strip().split('\n')[-1])
            return {"success": True, "output": output, "stdout": result.stdout}
        except json.JSONDecodeError:
            # Try to find JSON in output
            for line in reversed(result.stdout.strip().split('\n')):
                try:
                    output = json.loads(line)
                    return {"success": True, "output": output, "stdout": result.stdout}
                except json.JSONDecodeError:
                    continue
            return {
                "success": False,
                "error": "Could not parse JSON from output",
                "stdout": result.stdout,
                "stderr": result.stderr
            }

    except subprocess.TimeoutExpired:
        return {"success": False, "error": f"Timeout after {timeout} seconds"}
    except Exception as e:
        return {"success": False, "error": str(e)}


def evaluate_solution(
    solution_output: dict,
    evaluator_path: str,
    benchmark: Optional[float] = None
) -> dict:
    """
    Evaluate a solution using the problem's evaluator.

    Args:
        solution_output: The JSON output from the solution
        evaluator_path: Path to the evaluate.py file
        benchmark: Optional benchmark value for percentage calculation

    Returns:
        Evaluation result dictionary
    """
    evaluator_path = Path(evaluator_path)
    if not evaluator_path.exists():
        return {"valid": False, "error": f"Evaluator not found: {evaluator_path}"}

    # Import the evaluator module
    import importlib.util
    spec = importlib.util.spec_from_file_location("evaluator", evaluator_path)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)

    # Run evaluation
    try:
        result = evaluator.evaluate(solution_output, benchmark=benchmark)
        return result
    except Exception as e:
        return {"valid": False, "error": str(e)}


def run_and_evaluate(
    solution_path: str,
    evaluator_path: str,
    benchmark: Optional[float] = None,
    timeout: int = 15
) -> dict:
    """
    Run a solution and evaluate it in one step.

    Args:
        solution_path: Path to the solution file
        evaluator_path: Path to the evaluator script
        benchmark: Optional benchmark value
        timeout: Maximum execution time in seconds (default 15s)

    Returns:
        Combined result with run info and evaluation
    """
    run_result = run_solution(solution_path, timeout=timeout)

    if not run_result["success"]:
        return {
            "success": False,
            "run_error": run_result.get("error"),
            "valid": False,
            "score": 0
        }

    eval_result = evaluate_solution(
        run_result["output"],
        evaluator_path,
        benchmark=benchmark
    )

    return {
        "success": True,
        "stdout": run_result.get("stdout", ""),
        **eval_result
    }
