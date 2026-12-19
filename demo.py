"""Run the grid world in the terminal: python demo.py"""

from gridworld import Environment

env = Environment()

state = env.reset()
print("Initial state:", state["position"])
env.render()

state, reward, done = env.step("RIGHT")
print("New state:", state["position"])
print("Reward:", reward)
print("Completed:", done)
env.render()
