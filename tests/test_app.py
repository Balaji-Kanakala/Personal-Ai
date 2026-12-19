import unittest

from app import app, env


class AppTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        env.reset()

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


if __name__ == "__main__":
    unittest.main()
