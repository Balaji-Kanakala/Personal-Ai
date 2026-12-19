"""Training loop for the agent: python -m gridworld.train"""

from gridworld.agent import QLearningAgent
from gridworld.environment import Environment


def train(env, agent, episodes=1000, max_steps=200):
    """Let the agent play many episodes, learning after every move.

    Returns a list with the total reward of each episode.
    """
    rewards = []

    for _ in range(episodes):
        # The agent's state is just the cell it stands on, e.g. (0, 0).
        state = env.reset()["position"]

        for _ in range(max_steps):
            action = agent.choose_action(state)

            result, reward, done = env.step(action)
            next_state = result["position"]

            agent.learn(state, action, reward, next_state, done)

            state = next_state

            if done:
                break

        agent.decay_epsilon()
        rewards.append(env.total_reward)

    return rewards


def best_path(env, agent, max_steps=50):
    """Follow the best-known action from the start, without exploring.

    Returns (cells visited, actions taken, whether the goal was reached).
    """
    state = env.reset()["position"]
    cells = [state]
    actions = []

    for _ in range(max_steps):
        action = agent.best_action(state)

        result, _, done = env.step(action)
        state = result["position"]

        cells.append(state)
        actions.append(action)

        if done:
            break

    return cells, actions, env.done


def print_q_table(agent):
    print(f"{'state':<8}" + "".join(f"{action:>8}" for action in agent.actions))

    for state in sorted(agent.q_table):
        scores = agent.q_table[state]
        print(f"{str(state):<8}" + "".join(f"{scores[a]:>8.2f}" for a in agent.actions))


if __name__ == "__main__":
    env = Environment()
    agent = QLearningAgent()

    rewards = train(env, agent)

    # Average reward per 100 episodes: it should climb as the agent learns.
    for start in range(0, len(rewards), 100):
        chunk = rewards[start:start + 100]
        print(f"episodes {start + 1:>4}-{start + len(chunk):<4} "
              f"average reward {sum(chunk) / len(chunk):8.1f}")

    print()
    print_q_table(agent)

    cells, actions, reached = best_path(env, agent)

    print()
    print("Reached the goal:", reached)
    print("Moves:", len(actions), "| total reward:", env.total_reward)
    print("Actions:", " ".join(actions))
    print("Cells:", " -> ".join(str(cell) for cell in cells))
