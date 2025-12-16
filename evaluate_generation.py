#!/usr/bin/env python3
"""Evaluate all agents in a generation."""

import subprocess
import json
import sys
from pathlib import Path

def evaluate_gen(gen_num):
    """Evaluate all agents in a generation."""
    gen_dir = Path(f"problems/circle_packing/generations/gen{gen_num}")
    evaluator = Path("problems/circle_packing/evaluation/evaluate.py")
    benchmark = 2.635

    if not gen_dir.exists():
        print(f"❌ Generation {gen_num} directory not found")
        return

    agent_files = sorted(gen_dir.glob("agent_*.py"))

    if not agent_files:
        print(f"❌ No agents found in {gen_dir}")
        return

    print(f"\n{'='*70}")
    print(f"GENERATION {gen_num} EVALUATION")
    print(f"{'='*70}\n")

    results = []

    for agent_file in agent_files:
        agent_name = agent_file.stem
        print(f"⏱️  {agent_name}...", end=" ", flush=True)

        try:
            # Run agent with 15s timeout
            result = subprocess.run(
                ["python", str(agent_file.absolute())],
                capture_output=True,
                text=True,
                timeout=15
            )

            if result.returncode != 0:
                print(f"❌ Exit code {result.returncode}")
                continue

            # Parse JSON from last line
            output = None
            for line in reversed(result.stdout.strip().split('\n')):
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    if isinstance(data, dict) and "circles" in data and "score" in data:
                        output = data
                        break
                except json.JSONDecodeError:
                    pass

            if not output:
                print(f"❌ No valid JSON")
                continue

            # Run evaluator
            eval_result = subprocess.run(
                ["python", str(evaluator.absolute()), json.dumps({"circles": output["circles"]}).replace('"', '\\"')],
                capture_output=True,
                text=True,
                timeout=5,
                input=json.dumps({"circles": output["circles"], "benchmark": benchmark})
            )

            # Parse evaluator output
            try:
                eval_data = json.loads(eval_result.stdout.strip().split('\n')[-1])
                if eval_data.get("valid"):
                    score = eval_data["score"]
                    pct = (score / benchmark) * 100
                    print(f"✅ {score:.4f} ({pct:.2f}%)")
                    results.append({
                        "agent": agent_name,
                        "score": score,
                        "pct": pct,
                        "valid": True
                    })
                else:
                    print(f"❌ Invalid: {eval_data.get('error', 'Unknown')[:50]}")
            except:
                print(f"❌ Eval error")

        except subprocess.TimeoutExpired:
            print(f"⏱️  Timeout")
        except Exception as e:
            print(f"❌ {str(e)[:50]}")

    # Summary
    if results:
        print(f"\n{'-'*70}")
        sorted_results = sorted(results, key=lambda x: x["score"], reverse=True)

        for i, r in enumerate(sorted_results, 1):
            emoji = "🏆" if i == 1 else " "
            print(f"{emoji} {i}. {r['agent']:30s} {r['score']:7.4f} ({r['pct']:6.2f}%)")

        best = sorted_results[0]
        print(f"\n🏆 Best Gen{gen_num}: {best['agent']} @ {best['score']:.4f} ({best['pct']:.2f}%)")

        if best['pct'] >= 99.0:
            print("✨ EXCEEDS 99% TARGET!")
            return best
    else:
        print("❌ No valid solutions found")

    return None

if __name__ == "__main__":
    gen = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    evaluate_gen(gen)
