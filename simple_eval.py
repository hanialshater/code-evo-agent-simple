#!/usr/bin/env python3
"""Simple evaluator for a generation."""

import subprocess
import json
import sys
from pathlib import Path

BENCHMARK = 2.635

def eval_agent(agent_file):
    """Run agent and return score."""
    try:
        result = subprocess.run(
            ["python", str(agent_file)],
            capture_output=True,
            text=True,
            timeout=15
        )

        if result.returncode != 0:
            return None

        # Parse JSON from last line
        for line in reversed(result.stdout.strip().split('\n')):
            if line.strip():
                try:
                    data = json.loads(line)
                    return {
                        "score": data.get("score"),
                        "circles": data.get("circles"),
                        "agent": data.get("agent")
                    }
                except:
                    pass
        return None
    except:
        return None

def main():
    gen = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    gen_dir = Path(f"problems/circle_packing/generations/gen{gen}")

    print(f"\n{'='*70}")
    print(f"GENERATION {gen} EVALUATION")
    print(f"{'='*70}\n")

    agents = sorted(gen_dir.glob("agent_*.py"))
    results = []

    for agent_file in agents:
        name = agent_file.stem
        print(f"⏱️  {name}...", end=" ", flush=True)

        output = eval_agent(agent_file)
        if output and output["score"]:
            score = output["score"]
            pct = (score / BENCHMARK) * 100
            print(f"✅ {score:.4f} ({pct:.2f}%)")
            results.append({"agent": name, "score": score, "pct": pct})
        else:
            print("❌ Failed")

    if results:
        print(f"\n{'-'*70}")
        sorted_results = sorted(results, key=lambda x: x["score"], reverse=True)

        for i, r in enumerate(sorted_results, 1):
            emoji = "🏆" if i == 1 else " "
            print(f"{emoji} {i}. {r['agent']:30s} {r['score']:7.4f} ({r['pct']:6.2f}%)")

        best = sorted_results[0]
        print(f"\n🏆 Gen{gen} Winner: {best['agent']} @ {best['score']:.4f} ({best['pct']:.2f}%)")

        if best['pct'] >= 99.0:
            print("✨ EXCEEDS 99% TARGET!")
    else:
        print("❌ No valid solutions")

if __name__ == "__main__":
    main()
