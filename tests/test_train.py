import random
import unittest

from gridworld import Environment, QLearningAgent
from gridworld.train import best_path, train


class TrainTests(unittest.TestCase):
    def setUp(self):
        random.seed(0)
        self.env = Environment()
        self.agent = QLearningAgent()

    def test_one_update_matches_the_formula(self):
        # 0 + 0.1 * (-1 + 0.9 * 0 - 0) = -0.1
        self.agent.learn((0, 0), "RIGHT", -1, (0, 1), False)
        self.assertAlmostEqual(self.agent.q_table[(0, 0)]["RIGHT"], -0.1)

    def test_epsilon_decays_but_not_below_minimum(self):
        rewards = train(self.env, self.agent, episodes=2000)
        self.assertEqual(len(rewards), 2000)
        self.assertEqual(self.agent.epsilon, self.agent.epsilon_min)

    def test_trained_agent_finds_shortest_path(self):
        train(self.env, self.agent, episodes=1000)
        cells, actions, reached = best_path(self.env, self.agent)
        self.assertTrue(reached)
        self.assertEqual(cells[-1], self.env.goal)
        self.assertEqual(len(actions), 12)


if __name__ == "__main__":
    unittest.main()
