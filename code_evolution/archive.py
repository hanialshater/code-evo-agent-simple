"""Archive management for evolutionary optimization."""

import json
import shutil
from pathlib import Path
from datetime import datetime
from typing import Optional, List


class Archive:
    """Manages the archive of best solutions across generations."""

    def __init__(self, problem_dir: str):
        self.problem_dir = Path(problem_dir)
        self.archive_dir = self.problem_dir / "generations" / "archive"
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self.history_file = self.archive_dir / "history.json"
        self._load_history()

    def _load_history(self):
        """Load evolution history from file."""
        if self.history_file.exists():
            with open(self.history_file) as f:
                self.history = json.load(f)
        else:
            self.history = {
                "best_score": 0,
                "best_solution_path": None,
                "generations": []
            }

    def _save_history(self):
        """Save evolution history to file."""
        with open(self.history_file, "w") as f:
            json.dump(self.history, f, indent=2)

    def record_generation(
        self,
        generation: int,
        results: List[dict],
        notes: str = ""
    ) -> dict:
        """
        Record results from a generation.

        Args:
            generation: Generation number
            results: List of agent results with 'agent', 'score', 'valid', 'path'
            notes: Optional notes about this generation

        Returns:
            Summary of the generation
        """
        valid_results = [r for r in results if r.get("valid", False)]

        if not valid_results:
            gen_summary = {
                "generation": generation,
                "timestamp": datetime.now().isoformat(),
                "num_agents": len(results),
                "num_valid": 0,
                "best_score": 0,
                "best_agent": None,
                "notes": notes
            }
        else:
            best = max(valid_results, key=lambda x: x.get("score", 0))
            gen_summary = {
                "generation": generation,
                "timestamp": datetime.now().isoformat(),
                "num_agents": len(results),
                "num_valid": len(valid_results),
                "best_score": best["score"],
                "best_agent": best.get("agent"),
                "best_path": best.get("path"),
                "all_scores": {r.get("agent"): r.get("score", 0) for r in results},
                "notes": notes
            }

            # Update global best if improved
            if best["score"] > self.history["best_score"]:
                self.history["best_score"] = best["score"]
                if best.get("path"):
                    # Copy to archive
                    best_path = Path(best["path"])
                    archive_path = self.archive_dir / f"best_solution.py"
                    shutil.copy(best_path, archive_path)
                    self.history["best_solution_path"] = str(archive_path)

        self.history["generations"].append(gen_summary)
        self._save_history()

        return gen_summary

    def get_best(self) -> Optional[dict]:
        """Get the current best solution info."""
        if self.history["best_score"] == 0:
            return None
        return {
            "score": self.history["best_score"],
            "path": self.history["best_solution_path"]
        }

    def get_generation_results(self, generation: int) -> Optional[dict]:
        """Get results from a specific generation."""
        for gen in self.history["generations"]:
            if gen["generation"] == generation:
                return gen
        return None

    def get_evolution_summary(self) -> str:
        """Get a human-readable summary of the evolution."""
        if not self.history["generations"]:
            return "No generations recorded yet."

        lines = ["## Evolution Summary\n"]
        lines.append(f"Best Score: {self.history['best_score']:.4f}\n")
        lines.append("\n| Gen | Agents | Valid | Best Score | Best Agent |")
        lines.append("|-----|--------|-------|------------|------------|")

        for gen in self.history["generations"]:
            lines.append(
                f"| {gen['generation']} | {gen['num_agents']} | "
                f"{gen['num_valid']} | {gen['best_score']:.4f} | "
                f"{gen.get('best_agent', 'N/A')} |"
            )

        return "\n".join(lines)

    def load_best_solution(self) -> Optional[str]:
        """Load the source code of the best solution."""
        if not self.history["best_solution_path"]:
            return None
        path = Path(self.history["best_solution_path"])
        if path.exists():
            return path.read_text()
        return None
