"""Web UI for the grid world: python app.py, then open http://127.0.0.1:5000"""

from flask import Flask, jsonify, render_template, request

from gridworld import Environment, QLearningAgent
from gridworld.train import train

MAX_STEPS = 200  # an episode is cut off after this many moves

app = Flask(__name__)
env = Environment()
agent = QLearningAgent()
episode = 1


def agent_info():
    """What the agent currently knows, for the UI."""
    # Best-known action for every cell the agent has learned something about.
    policy = {
        f"{x},{y}": agent.best_action((x, y))
        for (x, y), scores in agent.q_table.items()
        if any(scores.values())
    }

    return {
        "episode": episode,
        "epsilon": round(agent.epsilon, 3),
        "q_values": dict(agent.q_table.get(env.position, {})),
        "policy": policy,
    }


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/state")
def state():
    return jsonify(env.get_state())


@app.route("/api/move", methods=["POST"])
def move():
    data = request.get_json(silent=True) or {}

    try:
        new_state, reward, done = env.step(data.get("action"))
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    return jsonify({"state": new_state, "last_reward": reward, "done": done})


@app.route("/api/reset", methods=["POST"])
def reset():
    return jsonify(env.reset())


@app.route("/api/agent")
def agent_state():
    return jsonify(agent_info())


@app.route("/api/agent/step", methods=["POST"])
def agent_step():
    """The agent makes ONE move and learns from it."""
    global episode

    # The last episode is over: start the next one instead of moving.
    if env.done or env.moves >= MAX_STEPS:
        agent.decay_epsilon()
        episode += 1
        env.reset()

        return jsonify({
            "new_episode": True,
            "state": env.get_state(),
            "agent": agent_info(),
        })

    position = env.position
    action = agent.choose_action(position)
    old_q = agent.get_q_values(position)[action]

    new_state, reward, done = env.step(action)
    agent.learn(position, action, reward, env.position, done)

    return jsonify({
        "new_episode": False,
        "state": new_state,
        "from": position,
        "action": action,
        "last_reward": reward,
        "done": done,
        "old_q": old_q,
        "new_q": agent.q_table[position][action],
        "agent": agent_info(),
    })


@app.route("/api/agent/train", methods=["POST"])
def agent_train():
    """Play many episodes at full speed, without showing each move."""
    global episode

    data = request.get_json(silent=True) or {}

    try:
        episodes = max(1, min(int(data.get("episodes", 100)), 5000))
    except (TypeError, ValueError):
        return jsonify({"error": "episodes must be a number"}), 400

    train(env, agent, episodes=episodes, max_steps=MAX_STEPS)
    episode += episodes
    env.reset()

    return jsonify({"state": env.get_state(), "agent": agent_info()})


@app.route("/api/agent/forget", methods=["POST"])
def agent_forget():
    """Throw away the Q-table and start learning from zero."""
    global agent, episode

    agent = QLearningAgent()
    episode = 1
    env.reset()

    return jsonify({"state": env.get_state(), "agent": agent_info()})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
