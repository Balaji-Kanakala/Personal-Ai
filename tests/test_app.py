import unittest

import app as app_module
from app import app, env, memory


class AppTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        env.reset()
        memory.path = None  # never touch a real memory.json
        memory.clear()

    def test_home_page_loads(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"app.js", response.data)

    def test_static_files_served(self):
        for path in ("/static/style.css", "/static/app.js"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200, path)
            response.close()

    def test_move_and_reset(self):
        response = self.client.post("/api/move", json={"action": "RIGHT"})
        self.assertEqual(response.get_json()["state"]["position"], [0, 1])
        response = self.client.post("/api/reset")
        self.assertEqual(response.get_json()["position"], [0, 0])

    def test_bad_action_returns_400(self):
        response = self.client.post("/api/move", json={"action": "JUMP"})
        self.assertEqual(response.status_code, 400)
        response = self.client.post("/api/move", data="not json")
        self.assertEqual(response.status_code, 400)

    def test_agent_step_moves_and_learns(self):
        self.client.post("/api/agent/forget")
        result = self.client.post("/api/agent/step").get_json()
        self.assertFalse(result["new_episode"])
        self.assertIn(result["action"], ("UP", "DOWN", "LEFT", "RIGHT"))
        self.assertEqual(result["state"]["moves"], 1)
        self.assertEqual(result["old_q"], 0)
        self.assertAlmostEqual(result["new_q"], 0.1 * result["last_reward"])

    def test_agent_train_then_follow_policy_to_goal(self):
        self.client.post("/api/agent/forget")
        result = self.client.post("/api/agent/train", json={"episodes": 1000}).get_json()
        self.assertEqual(result["agent"]["episode"], 1001)
        self.assertEqual(result["state"]["position"], [0, 0])
        self.assertIn(result["agent"]["policy"]["0,0"], ("DOWN",))

        result = self.client.post("/api/agent/forget").get_json()
        self.assertEqual(result["agent"]["episode"], 1)
        self.assertEqual(result["agent"]["policy"], {})

    def test_agent_step_starts_new_episode_after_goal(self):
        self.client.post("/api/agent/forget")
        for action in ["DOWN"] * 3 + ["RIGHT", "DOWN"] + ["RIGHT"] * 3 + ["UP"] * 4:
            self.client.post("/api/move", json={"action": action})
        result = self.client.post("/api/agent/step").get_json()
        self.assertTrue(result["new_episode"])
        self.assertEqual(result["agent"]["episode"], 2)
        self.assertEqual(result["state"]["position"], [0, 0])

    def test_train_takes_episodes_and_moves(self):
        self.client.post("/api/agent/forget")
        response = self.client.post("/api/agent/train", json={"episodes": 200, "max_steps": 1000})
        result = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(result["episodes"], 200)
        self.assertEqual(result["max_steps"], 1000)
        self.assertEqual(result["agent"]["episode"], 201)
        self.assertIsInstance(result["average_reward"], float)

    def test_train_moves_limit_cuts_episodes_short(self):
        self.client.post("/api/agent/forget")
        self.client.post("/api/agent/train", json={"episodes": 5, "max_steps": 3})
        # In 3 moves from (0, 0) the agent can only have learned about nearby cells.
        learned = app_module.agent.q_table.keys()
        self.assertTrue(all(x + y <= 3 for x, y in learned), learned)

    def test_train_rejects_bad_numbers(self):
        for body in ({"episodes": "many"}, {"episodes": 0}, {"episodes": 5001},
                     {"max_steps": 0}, {"max_steps": 1001}, {"max_steps": 1.5}, {"max_steps": None}):
            response = self.client.post("/api/agent/train", json=body)
            self.assertEqual(response.status_code, 400, body)
            self.assertIn("error", response.get_json())

    def test_agent_step_uses_moves_limit(self):
        self.client.post("/api/agent/forget")
        first = self.client.post("/api/agent/step", json={"max_steps": 1}).get_json()
        self.assertFalse(first["new_episode"])
        second = self.client.post("/api/agent/step", json={"max_steps": 1}).get_json()
        self.assertTrue(second["new_episode"])

    def test_memory_is_empty_at_first(self):
        self.assertEqual(self.client.get("/api/memory").get_json()["cells"], 0)
        self.assertEqual(self.client.post("/api/memory/step").status_code, 400)
        self.client.post("/api/agent/forget")
        self.assertEqual(self.client.post("/api/memory/save").status_code, 400)

    def test_memory_only_run_reaches_goal_without_learning(self):
        self.client.post("/api/agent/forget")
        self.client.post("/api/agent/train", json={"episodes": 1000})
        saved = self.client.post("/api/memory/save").get_json()
        self.assertEqual(saved["episodes"], 1000)
        self.assertEqual(saved["moves"]["0,0"], "DOWN")

        # Forget the Q-table: memory must be enough on its own.
        self.client.post("/api/agent/forget")
        for move in range(12):
            result = self.client.post("/api/memory/step").get_json()
            self.assertFalse(result["stuck"], result)
            self.assertEqual(result["action"], saved["moves"][f"{result['from'][0]},{result['from'][1]}"])
        self.assertTrue(result["done"])
        self.assertEqual(result["state"]["moves"], 12)

        info = self.client.get("/api/agent").get_json()
        self.assertEqual(info["policy"], {})   # nothing was learned
        self.assertEqual(info["episode"], 1)

        # The next step starts a new run from the start cell.
        result = self.client.post("/api/memory/step").get_json()
        self.assertTrue(result["new_run"])
        self.assertEqual(result["state"]["position"], [0, 0])

    def test_memory_step_stops_when_going_in_circles(self):
        memory.moves = {(0, 0): "UP"}  # straight into the wall
        result = self.client.post("/api/memory/step").get_json()
        self.assertTrue(result["stuck"])
        self.assertEqual(result["state"]["position"], [0, 0])

        env.reset()
        memory.moves = {(0, 0): "RIGHT"}  # (0, 1) has no remembered move
        self.assertFalse(self.client.post("/api/memory/step").get_json()["stuck"])
        result = self.client.post("/api/memory/step").get_json()
        self.assertTrue(result["stuck"])
        self.assertNotIn("action", result)

    def test_clear_memory(self):
        memory.moves = {(0, 0): "DOWN"}
        self.assertEqual(self.client.post("/api/memory/clear").get_json()["cells"], 0)
        self.assertEqual(self.client.post("/api/memory/step").status_code, 400)


if __name__ == "__main__":
    unittest.main()
