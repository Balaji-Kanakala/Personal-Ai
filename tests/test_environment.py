import unittest

from gridworld import Environment


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.env = Environment()
        self.env.reset()

    def test_normal_move_costs_one(self):
        state, reward, done = self.env.step("RIGHT")
        self.assertEqual(state["position"], (0, 1))
        self.assertEqual(reward, -1)
        self.assertFalse(done)

    def test_wall_keeps_position(self):
        state, reward, _ = self.env.step("UP")
        self.assertEqual(state["position"], (0, 0))
        self.assertEqual(reward, -2)

    def test_obstacle_keeps_position(self):
        self.env.step("RIGHT")
        state, reward, _ = self.env.step("DOWN")  # (1, 1) is an obstacle
        self.assertEqual(state["position"], (0, 1))
        self.assertEqual(reward, -5)

    def test_reaching_goal_ends_episode(self):
        for action in ["DOWN"] * 3 + ["RIGHT", "DOWN"] + ["RIGHT"] * 3 + ["UP"] * 4:
            _, reward, done = self.env.step(action)
        self.assertTrue(done)
        self.assertEqual(reward, 10)

    def test_invalid_action_raises(self):
        with self.assertRaises(ValueError):
            self.env.step(3)


if __name__ == "__main__":
    unittest.main()
