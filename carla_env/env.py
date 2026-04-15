import numpy as np

class CarEnv:
    def __init__(self):
        self.state_shape = (224, 224, 3)

    def reset(self):
        return np.random.rand(*self.state_shape)

    def step(self, action):
        next_state = np.random.rand(*self.state_shape)

        # reward logic (simple simulation)
        reward = 1 if action == 1 else -0.1

        done = np.random.rand() < 0.01

        return next_state, reward, done