import gymnasium as gym
import numpy as np
from IPython import display
import random
from matplotlib import pyplot as plt


# 定义环境
class MyWrapper(gym.Wrapper):
    def __init__(self):
        # is_slippery 控制会不会滑
        env = gym.make(
            'FrozenLake-v1',
            render_mode='rgb_array',
            is_slippery=False
        )
        super().__init__(env)
        self.env = env

    def reset(self):
        state, _ = self.env.reset()
        return state

    def step(self, action):
        state, reward, terminated, truncated, info = self.env.step(action)
        over = terminated or truncated

        # 走一步扣一份，逼迫机器人尽快结束游戏
        if not over:
            reward = -1

        # 掉坑扣 100 分
        if over and reward == 0:
            reward = -100

        return state, reward, over

    # 打印游戏图像
    def show(self):
        plt.figure(figsize=(3, 3))
        plt.imshow(self.env.render())
        plt.show()


env = MyWrapper()
env.reset()

Q = np.zeros((16, 4))

# epsilon-greedy 选择动作
def choose_action(state, epsilon=0.1):
    if random.random() < epsilon:
        return env.action_space.sample()
    return Q[state].argmax()


# 玩一局游戏并记录数据
def play(show=False):
    data = []
    reward_sum = 0

    state = env.reset()
    action = choose_action(state)
    over = False

    while not over:
        next_state, reward, over = env.step(action)

        # SARSA 需要记录实际在 next_state 下选择的 next_action
        next_action = choose_action(next_state)

        data.append((state, action, reward, next_state, next_action, over))

        reward_sum += reward
        state = next_state
        action = next_action

        if show:
            display.clear_output(wait=True)
            env.show()

    return data, reward_sum


# 训练
def train():
    for epoch in range(2000):
        # 玩一局游戏并得到数据
        for state, action, reward, next_state, next_action, over in play()[0]:
            # 当前 Q 值
            value = Q[state, action]

            # SARSA 目标：使用实际选择的 next_action
            target = reward + 0.9 * Q[next_state, next_action] * (1 - over)

            # TD 误差
            update = (target - value) * 0.02

            # 更新 Q 表
            Q[state, action] += update

        if epoch % 100 == 0:
            print(epoch, play()[-1])


if __name__ == "__main__":
    train()
    play(True)[-1]
