"""Web UI for the grid world: python app.py, then open http://127.0.0.1:5000"""

import os

from flask import Flask, jsonify, render_template, request

from gridworld import ACTIONS, Environment, Memory, QLearningAgent
from gridworld.train import train

MAX_STEPS = 200      # an episode is cut off after this many moves, unless asked otherwise
MOVES_LIMIT = 1000   # the most moves per episode the UI may ask for
EPISODES_LIMIT = 5000

app = Flask(__name__)
env = Environment()
agent = QLearningAgent()
episode = 1

# The best move per cell, saved from the trained agent. Kept in a file so it
# is still there after the app restarts.
memory = Memory(os.environ.get("MEMORY_FILE", "memory.json"))
memory_trail = set()  # cells visited in the current run from memory
memory_moves = None    # env.moves after the last move from memory


def read_number(data, name, default, highest):
    """A whole number from the request, between 1 and `highest`."""
    value = data.get(name, default)

    try:
        if isinstance(value, bool) or float(value) != int(value):
            raise ValueError
        value = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a whole number") from None

    if not 1 <= value <= highest:
        raise ValueError(f"{name} must be between 1 and {highest}")

    return value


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

    data = request.get_json(silent=True) or {}

    try:
        max_steps = read_number(data, "max_steps", MAX_STEPS, MOVES_LIMIT)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    # The last episode is over: start the next one instead of moving.
    if env.done or env.moves >= max_steps:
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
        episodes = read_number(data, "episodes", 100, EPISODES_LIMIT)
        max_steps = read_number(data, "max_steps", MAX_STEPS, MOVES_LIMIT)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    rewards = train(env, agent, episodes=episodes, max_steps=max_steps)
    episode += episodes
    env.reset()

    return jsonify({
        "state": env.get_state(),
        "agent": agent_info(),
        "episodes": episodes,
        "max_steps": max_steps,
        "average_reward": round(sum(rewards) / len(rewards), 1),
    })


@app.route("/api/agent/forget", methods=["POST"])
def agent_forget():
    """Throw away the Q-table and start learning from zero."""
    global agent, episode

    agent = QLearningAgent()
    episode = 1
    env.reset()

    return jsonify({"state": env.get_state(), "agent": agent_info()})


@app.route("/api/memory")
def memory_state():
    return jsonify(memory.to_json())


@app.route("/api/memory/save", methods=["POST"])
def memory_save():
    """Keep the best move of every cell the agent has learned about."""
    memory.capture(agent, episodes=episode - 1)

    if not memory.moves:
        return jsonify({"error": "The agent has not learned anything yet. Train it first."}), 400

    return jsonify(memory.to_json())


@app.route("/api/memory/clear", methods=["POST"])
def memory_clear():
    memory.clear()
    return jsonify(memory.to_json())


@app.route("/api/memory/step", methods=["POST"])
def memory_step():
    """ONE move taken from memory only: no exploring and no learning."""
    global memory_moves

    data = request.get_json(silent=True) or {}

    try:
        max_steps = read_number(data, "max_steps", MAX_STEPS, MOVES_LIMIT)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    if not memory.moves:
        return jsonify({"error": "Memory is empty. Train the agent, then save to memory."}), 400

    # The last run is over: go back to the start instead of moving.
    if env.done or env.moves >= max_steps:
        env.reset()
        return jsonify({"new_run": True, "state": env.get_state()})

    # Something else moved the agent since the last memory move: start a new trail.
    if env.moves != memory_moves:
        memory_trail.clear()

    position = env.position
    memory_trail.add(position)
    action = memory.best_action(position)

    if action not in ACTIONS:
        return jsonify({
            "stuck": True,
            "from": position,
            "state": env.get_state(),
            "reason": "Memory has no move for this cell.",
        })

    new_state, reward, done = env.step(action)
    memory_moves = env.moves

    # Memory always gives the same move for a cell, so coming back to a cell
    # (or not leaving it) means going round in circles for ever.
    stuck = not done and env.position in memory_trail

    return jsonify({
        "new_run": False,
        "state": new_state,
        "from": position,
        "action": action,
        "last_reward": reward,
        "done": done,
        "stuck": stuck,
        "reason": "Memory leads back to a cell it already visited." if stuck else "",
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
