import gymnasium as gym
import torch
from IPython import display
import random

'''
Q(state,action) = state下最优action分数 + 误差
为了限制误差的范围,可以对它去均值,相当于去基线
Q(state,action) = state下最优action分数 + 误差 - mean(误差)
这么理解起来有点蛋疼,所以我这么理解
Q(state,action) = state分数 + action分数 - mean(action分数)
'''

#定义环境
class MyWrapper(gym.Wrapper):

    def __init__(self):
        env = gym.make('CartPole-v1', render_mode='rgb_array')
        super().__init__(env)
        self.env = env
        self.step_n = 0
        self._fig = None
        self._img = None
        self._axes = None

    def reset(self):
        state, _ = self.env.reset()
        self.step_n = 0
        return state

    def step(self, action):
        state, reward, terminated, truncated, info = self.env.step(action)
        over = terminated or truncated

        #限制最大步数
        self.step_n += 1
        if self.step_n >= 200:
            over = True

        #没坚持到最后,扣分
        if over and self.step_n < 200:
            reward = -1000

        return state, reward, over

    #打印游戏图像(复用同一画布刷新,形成连续动画)
    def show(self):
        from matplotlib import pyplot as plt
        frame = self.env.render()
        if self._fig is None:
            plt.ion()  # 交互模式,不阻塞
            self._fig, self._axes = plt.subplots(figsize=(3, 3))
            self._axes.axis('off')
            self._img = self._axes.imshow(frame)
            plt.show(block=False)
        else:
            self._img.set_data(frame)
        self._fig.canvas.draw_idle()
        plt.pause(0.02)  # 控制帧率(约50fps)

    #关闭动画窗口
    def close_show(self):
        if self._fig is not None:
            from matplotlib import pyplot as plt
            plt.close(self._fig)
            self._fig = self._img = self._axes = None


env = MyWrapper()

env.reset()


class Model(torch.nn.Module):

    def __init__(self):
        super().__init__()

        self.fc = torch.nn.Sequential(
            torch.nn.Linear(4, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 64),
            torch.nn.ReLU(),
        )

        self.fc_action = torch.nn.Linear(64, 2)
        self.fc_state = torch.nn.Linear(64, 1)

    def forward(self, state):
        state = self.fc(state)

        #评估state的价值
        value_state = self.fc_state(state)

        #每个state下每个action的价值
        value_action = self.fc_action(state)

        #综合以上两者计算最终的价值,action去均值是为了数值稳定
        return value_state + value_action - value_action.mean(dim=-1, keepdim=True)


model = Model()
model_delay = Model()

#复制参数
model_delay.load_state_dict(model.state_dict())

#复制参数

#玩一局游戏并记录数据
def play(show=False):
    data = []
    reward_sum = 0

    state = env.reset()
    over = False
    while not over:
        action = model(torch.FloatTensor(state).reshape(1, 4)).argmax().item()
        if random.random() < 0.1:
            action = env.action_space.sample()

        next_state, reward, over = env.step(action)

        data.append((state, action, reward, next_state, over))
        reward_sum += reward

        state = next_state

        if show:
            display.clear_output(wait=True)
            env.show()

    if show:
        env.close_show()

    return data, reward_sum


play()[-1]


#数据池
class Pool:

    def __init__(self):
        self.pool = []

    def __len__(self):
        return len(self.pool)

    def __getitem__(self, i):
        return self.pool[i]

    #更新动作池
    def update(self):
        #每次更新不少于N条新数据
        old_len = len(self.pool)
        while len(pool) - old_len < 200:
            self.pool.extend(play()[0])

        #只保留最新的N条数据
        self.pool = self.pool[-2_0000:]

    #获取一批数据样本
    def sample(self):
        data = random.sample(self.pool, 64)

        state = torch.FloatTensor([i[0] for i in data]).reshape(-1, 4)
        action = torch.LongTensor([i[1] for i in data]).reshape(-1, 1)
        reward = torch.FloatTensor([i[2] for i in data]).reshape(-1, 1)
        next_state = torch.FloatTensor([i[3] for i in data]).reshape(-1, 4)
        over = torch.LongTensor([i[4] for i in data]).reshape(-1, 1)

        return state, action, reward, next_state, over


pool = Pool()
pool.update()
pool.sample()

len(pool), pool[0]


#训练
def train():
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    loss_fn = torch.nn.MSELoss()

    #共更新N轮数据
    for epoch in range(1000):
        pool.update()

        #每次更新数据后,训练N次
        for i in range(200):

            #采样N条数据
            state, action, reward, next_state, over = pool.sample()

            #计算value
            value = model(state).gather(dim=1, index=action)

            #计算target
            with torch.no_grad():
                target = model_delay(next_state)
            target = target.max(dim=1)[0].reshape(-1, 1)
            target = target * 0.99 * (1 - over) + reward

            loss = loss_fn(value, target)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        #复制参数
        if (epoch + 1) % 5 == 0:
            model_delay.load_state_dict(model.state_dict())

        if epoch % 100 == 0:
            test_result = sum([play()[-1] for _ in range(20)]) / 20
            print(epoch, len(pool), test_result)


if __name__ == "__main__":
    train()
    play(True)[-1]
