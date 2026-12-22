import random
import tempfile
import unittest
from pathlib import Path

from gridworld import Environment, Memory, QLearningAgent
from gridworld.train import train


class MemoryTests(unittest.TestCase):
    def setUp(self):
        random.seed(0)
        self.env = Environment()
        self.agent = QLearningAgent()

    def test_empty_until_captured(self):
        memory = Memory()
        self.assertEqual(memory.moves, {})
        self.assertIsNone(memory.best_action((0, 0)))

        memory.capture(self.agent)  # an untrained agent has nothing to remember
        self.assertEqual(memory.moves, {})

    def test_capture_keeps_the_best_move_per_cell(self):
        self.agent.q_table[(0, 0)] = {"UP": -2.0, "DOWN": 3.0, "LEFT": -2.0, "RIGHT": 1.0}
        self.agent.q_table[(4, 4)] = {"UP": 0.0, "DOWN": 0.0, "LEFT": 0.0, "RIGHT": 0.0}

        memory = Memory()
        memory.capture(self.agent, episodes=7)

        self.assertEqual(memory.moves, {(0, 0): "DOWN"})  # (4, 4) was never learned
        self.assertEqual(memory.best_action([0, 0]), "DOWN")
        self.assertEqual(memory.to_json(), {"moves": {"0,0": "DOWN"}, "cells": 1, "episodes": 7})

    def test_memory_alone_reaches_the_goal(self):
        train(self.env, self.agent, episodes=1000)
        memory = Memory()
        memory.capture(self.agent)

        state = self.env.reset()["position"]
        for _ in range(12):
            result, _, done = self.env.step(memory.best_action(state))
            state = result["position"]

        self.assertTrue(done)
        self.assertEqual(state, self.env.goal)

    def test_memory_does_not_change_when_the_agent_keeps_learning(self):
        self.agent.q_table[(0, 0)] = {"UP": 0.0, "DOWN": 3.0, "LEFT": 0.0, "RIGHT": 1.0}
        memory = Memory()
        memory.capture(self.agent)

        self.agent.q_table[(0, 0)]["RIGHT"] = 9.0
        self.assertEqual(memory.best_action((0, 0)), "DOWN")

    def test_saved_to_disk_and_loaded_again(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "memory.json"
            self.agent.q_table[(1, 0)] = {"UP": 0.0, "DOWN": 2.0, "LEFT": 0.0, "RIGHT": 0.0}

            Memory(path).capture(self.agent, episodes=5)
            again = Memory(path)
            self.assertEqual(again.moves, {(1, 0): "DOWN"})
            self.assertEqual(again.episodes, 5)

            again.clear()
            self.assertFalse(path.exists())
            self.assertEqual(Memory(path).moves, {})

    def test_broken_file_is_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "memory.json"
            path.write_text("not json", encoding="utf-8")
            self.assertEqual(Memory(path).moves, {})


if __name__ == "__main__":
    unittest.main()
