import gymnasium as gym
import torch
import random
import numpy as np
from IPython import display


# 定义环境
class MyWrapper(gym.Wrapper):

    def __init__(self):
        env = gym.make('CartPole-v1', render_mode='rgb_array')
        super().__init__(env)
        self.env = env
        self.step_n = 0

    def reset(self):
        state, _ = self.env.reset()
        self.step_n = 0
        return state

    def step(self, action):
        state, reward, terminated, truncated, info = self.env.step(action)
        over = terminated or truncated

        # 限制最大步数
        self.step_n += 1
        if self.step_n >= 200:
            over = True

        # 没坚持到最后,扣分
        if over and self.step_n < 200:
            reward = -1000

        return state, reward, over

    # 打印游戏图像
    def show(self):
        from matplotlib import pyplot as plt
        plt.figure(figsize=(3, 3))
        plt.imshow(self.env.render())
        plt.show()


env = MyWrapper()

env.reset()

#定义模型,计算每个动作的概率
model = torch.nn.Sequential(
    torch.nn.Linear(4, 64),
    torch.nn.ReLU(),
    torch.nn.Linear(64, 64),
    torch.nn.ReLU(),
    torch.nn.Linear(64, 2),
    torch.nn.Softmax(dim=1),
)

#玩一局游戏并记录数据
def play(show=False):
    state = []
    action = []
    reward = []

    s = env.reset()
    o = False
    while not o:
        # pi函数
        prob = model(torch.FloatTensor(s).reshape(1, 4))[0].tolist()
        a = random.choices(range(2), weights=prob, k=1)[0]

        ns, r, o = env.step(a)

        state.append(s)
        action.append(a)
        reward.append(r)

        s = ns

        if show:
            display.clear_output(wait=True)
            env.show()

    state = torch.FloatTensor(state).reshape(-1, 4)
    action = torch.LongTensor(action).reshape(-1, 1)
    reward = torch.FloatTensor(reward).reshape(-1, 1)

    return state, action, reward, reward.sum().item()

#训练
def train():
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)

    #训练N局
    for epoch in range(1000):

        #一个epoch最少玩N步
        steps = 0
        while steps < 200:

            #玩一局游戏,得到数据
            state, action, reward, _ = play()
            steps += len(state)

            #计算当前state的价值,其实就是Q(state,action),这里是用蒙特卡洛法估计的u_t的回报
            value = []
            for i in range(len(reward)):
                s = 0
                for j in range(i, len(reward)):
                    s += reward[j] * 0.99**(j - i)
                value.append(s)
            value = torch.FloatTensor(value).reshape(-1, 1)

            #重新计算动作的概率
            prob = model(state).gather(dim=1, index=action)

            #求Q最大的导函数 -> partial value / partial action
            # ln(Q_pi(a_t | s_t;theda)) * u_t
            prob = (prob + 1e-8).log() * value
            for i in range(len(prob)):
                prob[i] = prob[i] * 0.99**i
            # 带负表示梯度上升
            loss = -prob.mean()

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        if epoch % 100 == 0:
            test_result = sum([play()[-1] for _ in range(20)]) / 20
            print(epoch, loss.item(), test_result)

if __name__ == "__main__":
    train()
    play(True)[-1]