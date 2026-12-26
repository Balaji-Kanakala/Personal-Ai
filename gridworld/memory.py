"""Memory for the agent: the best move it has learned for every cell.

The Q-table keeps changing while the agent trains. The memory is a snapshot
taken from it: one move per cell, and nothing else. Running from memory
means following those moves exactly, with no exploring and no learning.
"""

import json
from pathlib import Path


class Memory:

    def __init__(self, path=None):
        # Where the memory is kept on disk (None: only in this process).
        self.path = Path(path) if path else None

        self.moves = {}     # cell -> best move, e.g. {(0, 0): "DOWN"}
        self.episodes = 0   # how many episodes the agent had trained when saved

        self.load()

    def capture(self, agent, episodes=0):
        """Copy the best-known move of every cell the agent has learned about."""
        self.moves = {
            state: max(agent.actions, key=scores.get)
            for state, scores in agent.q_table.items()
            if any(scores.values())
        }
        self.episodes = episodes
        self.save()

    def best_action(self, state):
        """The remembered move for this cell, or None if there is none."""
        return self.moves.get(tuple(state))

    def clear(self):
        self.moves = {}
        self.episodes = 0

        if self.path and self.path.exists():
            self.path.unlink()

    def to_json(self):
        """The memory in a form that can be sent to the browser or saved."""
        return {
            "moves": {f"{x},{y}": action for (x, y), action in sorted(self.moves.items())},
            "cells": len(self.moves),
            "episodes": self.episodes,
        }

    def save(self):
        if self.path:
            self.path.write_text(json.dumps(self.to_json(), indent=2), encoding="utf-8")

    def load(self):
        """Read the memory back from disk. A missing or broken file is ignored."""
        if not (self.path and self.path.exists()):
            return

        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            moves = {
                tuple(int(part) for part in cell.split(",")): str(action)
                for cell, action in data["moves"].items()
            }
            episodes = int(data.get("episodes", 0))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return

        self.moves = moves
        self.episodes = episodes
