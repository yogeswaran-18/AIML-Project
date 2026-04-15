import numpy as np
from agent.dqn_agent import DQNAgent
from carla_env.env import CarEnv
from utils.preprocess import preprocess
import matplotlib.pyplot as plt

env = CarEnv()

state_shape = (224,224,3)
action_size = 3

agent = DQNAgent(state_shape, action_size)

episodes = 50
batch_size = 32

rewards_history = []

for e in range(episodes):
    state = preprocess(env.reset())
    state = np.reshape(state, [1, *state_shape])

    total_reward = 0

    for t in range(200):
        action = agent.act(state)

        next_state, reward, done = env.step(action)
        next_state = preprocess(next_state)
        next_state = np.reshape(next_state, [1, *state_shape])

        agent.remember(state, action, reward, next_state, done)

        state = next_state
        total_reward += reward

        if done:
            break

        if len(agent.memory) > batch_size:
            agent.replay(batch_size)

    rewards_history.append(total_reward)
    print(f"Episode {e+1}: Reward = {total_reward}")

# Plot reward graph
plt.plot(rewards_history)
plt.title("Reward vs Episodes")
plt.xlabel("Episodes")
plt.ylabel("Reward")
plt.show()