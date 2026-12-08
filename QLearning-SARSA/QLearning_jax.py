import gymnasium as gym
import jax
import jax.numpy as jnp
from IPython import display
import random
from matplotlib import pyplot as plt

#定义环境
class MyWrapper(gym.Wrapper):

    def __init__(self):
        #is_slippery控制会不会滑
        env = gym.make('FrozenLake-v1',
                       render_mode='rgb_array',
                       is_slippery=False)

        super().__init__(env)
        self.env = env

    def reset(self):
        state, _ = self.env.reset()
        return state

    def step(self, action):
        state, reward, terminated, truncated, info = self.env.step(action)
        over = terminated or truncated

        #走一步扣一份,逼迫机器人尽快结束游戏
        if not over:
            reward = -1

        #掉坑扣100分
        if over and reward == 0:
            reward = -100

        return state, reward, over

    #打印游戏图像
    def show(self):
        plt.figure(figsize=(3, 3))
        plt.imshow(self.env.render())
        plt.show()


env = MyWrapper()

#初始化Q表,定义了每个状态下每个动作的价值
Q = jnp.zeros((env.observation_space.n, env.action_space.n))

#玩一局游戏并记录数据
def play(show=False):
    greedy_actions = jnp.argmax(Q, axis=1).tolist()
    data = []
    reward_sum = 0

    state = env.reset()
    over = False
    while not over:
        action = greedy_actions[state]
        if random.random() < 0.1:
            action = env.action_space.sample()

        next_state, reward, over = env.step(action)

        data.append((state, action, reward, next_state, over))
        reward_sum += reward

        state = next_state

        if show:
            display.clear_output(wait=True)
            env.show()

    return data, reward_sum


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
        while len(self.pool) - old_len < 200:
            self.pool.extend(play()[0])

        #只保留最新的N条数据
        self.pool = self.pool[-1_0000:]

    #获取一批数据样本
    def sample(self):
        return random.choice(self.pool)


pool = Pool()


@jax.jit
def update_q_table(q_table, states, actions, rewards, next_states):
    def update(q, transition):
        state, action, reward, next_state = transition
        # Keep the original TD target, including for episode-ending transitions.
        target = reward + 0.9 * jnp.max(q[next_state])
        delta = 0.1 * (target - q[state, action])
        return q.at[state, action].add(delta), None

    q_table, _ = jax.lax.scan(
        update, q_table, (states, actions, rewards, next_states)
    )
    return q_table


def train():
    global Q

    pool.update()
    for epoch in range(1000):
        pool.update()
        states, actions, rewards, next_states, _ = zip(
            *(pool.sample() for _ in range(200))
        )
        Q = update_q_table(
            Q,
            jnp.asarray(states, dtype=jnp.int32),
            jnp.asarray(actions, dtype=jnp.int32),
            jnp.asarray(rewards, dtype=Q.dtype),
            jnp.asarray(next_states, dtype=jnp.int32),
        )
        if epoch % 100 == 0:
            print(epoch, len(pool), play()[-1])


if __name__ == "__main__":
    train()
    play(show=True)
