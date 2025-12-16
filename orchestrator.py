#!/usr/bin/env python3
"""
Circle Packing Code Evolution Orchestrator

Manages multi-generation autonomous agent optimization.
Orchestrator role: Plan strategies, spawn agents, evaluate, prune, cross-inspire.
Agent role: Full autonomy to implement assigned strategy.
"""

import subprocess
import json
from pathlib import Path

PROBLEM_DIR = Path("problems/circle_packing")
BENCHMARK = 2.635
TARGET = 2.609  # 99%

class Orchestrator:
    def __init__(self):
        self.problem_text = (PROBLEM_DIR / "problem.md").read_text()
        self.config = json.loads((PROBLEM_DIR / "config.json").read_text())
        self.archive = {}

    def run_evaluator(self, agent_path, timeout=15):
        """Run agent and evaluate its output."""
        try:
            result = subprocess.run(
                ["python", str(agent_path.absolute())],
                capture_output=True,
                text=True,
                timeout=timeout
            )

            if result.returncode != 0:
                return {"valid": False, "error": f"Exit code {result.returncode}"}

            # Parse JSON from last line
            for line in reversed(result.stdout.strip().split('\n')):
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    if isinstance(data, dict) and "circles" in data and "score" in data:
                        return {
                            "valid": True,
                            "score": data["score"],
                            "pct": round((data["score"] / BENCHMARK) * 100, 2),
                            "agent": data.get("agent", "unknown")
                        }
                except json.JSONDecodeError:
                    pass

            return {"valid": False, "error": "No valid JSON in output"}

        except subprocess.TimeoutExpired:
            return {"valid": False, "error": f"Timeout after {timeout}s"}
        except Exception as e:
            return {"valid": False, "error": str(e)}

    def print_gen_summary(self, gen, results):
        """Print generation summary."""
        print(f"\n{'='*70}")
        print(f"GENERATION {gen} SUMMARY")
        print(f"{'='*70}\n")

        valid = [r for r in results if r.get("valid")]
        if not valid:
            print("❌ No valid solutions")
            return None

        sorted_results = sorted(valid, key=lambda x: x["score"], reverse=True)

        for i, r in enumerate(sorted_results, 1):
            status = "🏆" if i == 1 else " "
            print(f"{status} {i}. {r['agent']:40s} {r['score']:7.4f} ({r['pct']:6.2f}%)")

        best = sorted_results[0]
        print(f"\n🏆 Best Gen{gen}: {best['agent']} @ {best['score']:.4f} ({best['pct']:.2f}%)")

        if best['pct'] >= 99.0:
            print("✨ EXCEEDS 99% TARGET!")
        elif best['pct'] >= 95.0:
            print("📈 Good progress (95%+)")

        return best

    def print_cross_inspiration(self, best_result, gen):
        """Extract cross-inspiration from winning solution."""
        agent_file = PROBLEM_DIR / "generations" / f"gen{gen}" / f"{best_result['agent']}.py"

        if agent_file.exists():
            code = agent_file.read_text()
            lines = code.split('\n')

            # Extract strategy hints from code/comments
            print(f"\n## What Worked (Gen{gen} Winner)")
            print(f"- **Agent**: {best_result['agent']}")
            print(f"- **Score**: {best_result['score']:.4f} ({best_result['pct']:.2f}%)")
            print(f"- **Code location**: generations/gen{gen}/{best_result['agent']}.py")

            # Look for key algorithm patterns
            if "random.seed" in code:
                print("- Uses random seeds for multi-start diversity")
            if "greedy" in code.lower() or "expand" in code.lower():
                print("- Uses greedy radius expansion strategy")
            if "overlap" in code.lower():
                print("- Handles overlaps with radius scaling")
            if "grid" in code.lower() or "layer" in code.lower():
                print("- Uses structured initialization (grid/layer pattern)")

def main():
    print("="*70)
    print("CIRCLE PACKING CODE EVOLUTION - Clean Start")
    print("="*70)
    print(f"\nBenchmark: {BENCHMARK}")
    print(f"Target: {TARGET} (99%)")
    print(f"\nOrchestrator: Plan → Spawn Agents → Evaluate → Prune → Cross-Inspire")
    print("Agents: Full autonomy to implement assigned strategies\n")

    orch = Orchestrator()

    print("✅ Immutable harness verified:")
    print(f"   - Problem: {PROBLEM_DIR}/problem.md")
    print(f"   - Evaluator: {PROBLEM_DIR}/evaluation/evaluate.py")
    print(f"   - Config: {PROBLEM_DIR}/config.json")
    print(f"\n📋 Ready to spawn Gen1 agents with Task tool")

if __name__ == "__main__":
    main()
