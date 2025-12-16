# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Code Evolution is an autonomous multi-agent system for solving complex optimization problems through evolutionary approaches. Claude acts as the orchestrator, spawning agents via the Task tool to explore different solution strategies in parallel.

## Commands

```bash
# Run a solution and capture JSON output
python problems/<name>/generations/gen1/agent_1.py

# Evaluate a solution
python problems/<name>/evaluation/evaluate.py solution.json

# Evaluate with visualization (circle packing)
python problems/circle_packing/evaluation/evaluate.py solution.json --visualize output.png
```

## Architecture

```
orchestrator (Claude)
    ├── spawns agents (Task tool, subagent_type='general-purpose')
    ├── evaluates solutions (runs evaluate.py)
    ├── manages archive (Archive class)
    └── plans next generation based on results
```

**Core modules:**
- `code_evolution/runner.py` - `run_solution()`, `evaluate_solution()`, `run_and_evaluate()`
- `code_evolution/archive.py` - `Archive` class for tracking best solutions across generations
- `code_evolution/utils.py` - `load_problem_config()`, `format_agent_prompt()`

## Adding New Problems

1. Create `problems/<name>/problem.md` with objective, constraints, benchmark, solution format
2. Create `problems/<name>/config.json` with benchmark value and metadata
3. Create `problems/<name>/evaluation/evaluate.py` implementing:
   - `validate(solution)` - returns dict with `valid` bool and `errors` list
   - `score(solution)` - returns float
   - `evaluate(solution, benchmark=None)` - returns full result dict

## Evolution Workflow

1. **Gen 1-3 (Explore)**: Spawn 3-4 agents with diverse approaches
2. **Gen 4-5 (Exploit)**: Focus on winning approach, add gradient optimization
3. **Gen 6-7 (Polish)**: Multi-start optimization, push toward benchmark

Agent solutions write to `generations/gen{N}/agent_{id}.py` and must output JSON to stdout.

## Key Patterns

- **Multi-start SLSQP**: Best for continuous optimization - test 5+ diverse heuristic initializations
- **Hybrid methods**: Heuristic initialization + gradient refinement beats either alone
- **Validation first**: Invalid solutions score 0; validate before optimizing
