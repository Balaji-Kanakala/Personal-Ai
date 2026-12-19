"""The learning agent: tabular Q-learning."""

import random

from gridworld.environment import ACTIONS


class QLearningAgent:

    def __init__(
        self,
        learning_rate=0.1,
        discount_factor=0.9,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
    ):
        # state -> {action: score}. Rows are added the first time a state is seen.
        self.q_table = {}

        self.actions = list(ACTIONS)

        self.learning_rate = learning_rate      # how far each update moves the old score
        self.discount_factor = discount_factor  # how much future reward counts
        self.epsilon = epsilon                  # chance of a random (exploring) move
        self.epsilon_min = epsilon_min          # never explore less than this
        self.epsilon_decay = epsilon_decay      # epsilon is multiplied by this each episode

    def get_q_values(self, state):
        if state not in self.q_table:
            self.q_table[state] = {
                action: 0.0 for action in self.actions
            }

        return self.q_table[state]

    def best_action(self, state):
        """The highest-scoring action for this state (ties broken at random)."""
        q_values = self.get_q_values(state)
        best_score = max(q_values.values())

        return random.choice(
            [action for action, score in q_values.items() if score == best_score]
        )

    def choose_action(self, state):
        # Explore: try a random action
        if random.random() < self.epsilon:
            return random.choice(self.actions)

        # Exploit: choose the best-known action
        return self.best_action(state)

    def learn(self, state, action, reward, next_state, done):
        current_q = self.get_q_values(state)[action]

        if done:
            future_q = 0
        else:
            future_q = max(
                self.get_q_values(next_state).values()
            )

        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * future_q - current_q
        )

        self.q_table[state][action] = new_q

    def decay_epsilon(self):
        """Explore a little less. Call once at the end of every episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
