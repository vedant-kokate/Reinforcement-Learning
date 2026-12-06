# Reinforcement learning experiments

These are the experiments I ran in June 2021 while learning reinforcement learning. There's one tabular Q-learning agent written from scratch, a Deep Q-learning agent that learns to play Snake, and several [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) agents on OpenAI Gym environments, including one custom environment.

They're learning exercises, kept as they were. Each section below gives the result the notebook recorded.

## Snake: Deep Q-learning from scratch

[`Snake/`](Snake/) is a Snake game written in pygame, with an agent that learns to play it in PyTorch.

- **The state** is 11 values: danger straight ahead, to the right and to the left; the direction the snake is moving; and where the food is relative to the head.
- **The model** is a small network, `Linear_QNet(11, 256, 3)`. It chooses one of three moves: straight, right or left.
- **Training** uses experience replay, keeping up to 100,000 moves and training on batches of 1,000. The discount is γ = 0.9. Exploration starts high and drops as more games are played.

![Snake training: score per game and running mean over about 530 games](Snake/Figure_1.png)

For about 80 games the agent scores almost nothing. Then it picks up the game quickly. By around 530 games its average score is about 27, and its best single game is 68.

```sh
cd Snake && python agent.py        # needs pygame, torch, matplotlib
```

## Taxi: tabular Q-learning ([`taxi park.ipynb`](taxi%20park.ipynb))

Q-learning on `Taxi-v3` with no library, just a 500 × 6 Q-table, a learning rate α = 0.1 and a discount γ = 0.6. It trains for 100,000 episodes, which takes about 47 seconds. In 100 test episodes afterwards, the taxi averages **12.97 steps per trip with 0 penalties**. For comparison, the random agent earlier in the notebook took 2,533 steps to finish a single trip.

## Stable-Baselines3 agents

| Notebook | Environment | Algorithm | Training steps | Result |
| --- | --- | --- | ---: | --- |
| [`Cart Pole.ipynb`](Cart%20Pole.ipynb) | `CartPole-v0` | PPO, and also DQN | 20,000 | **200 / 200** mean reward over 10 episodes, the maximum. Training stops early once the reward reaches 200. |
| [`Breakout.ipynb`](Breakout.ipynb) | `Breakout-v0` (Atari) | A2C, CNN policy | 400,000 | **10.8 ± 2.6** mean reward over 10 episodes |
| [`self driving car.ipynb`](self%20driving%20car.ipynb) | `CarRacing-v0` | PPO, CNN policy | 4,000 | A first run only. It was too short to learn to drive. |
| [`Untitled.ipynb`](Untitled.ipynb) | Custom `ShowerEnv` | PPO | 40,000 | **12.0 ± 58.8** mean reward |

`ShowerEnv` is a Gym environment I wrote: the agent turns the water down, leaves it, or turns it up, one degree at a time, over a 60-step shower. It earns +1 for each step the temperature is between 37 and 39 °C, and −1 otherwise. Writing it was the point of that notebook. It needed its own observation and action spaces, a reward function and a reset.

The trained models are in [`Training/Saved Models/`](Training/Saved%20Models/), and the TensorBoard logs are in [`Training/Logs/`](Training/Logs/).

## Running the Atari notebook

The Atari ROMs are copyrighted, so they aren't in this repo. Install them locally before running `Breakout.ipynb`:

```sh
pip install "autorom[accept-rom-license]" && AutoROM --accept-license
```

The notebooks use the 2021 APIs (`gym` before 0.26, and Stable-Baselines3 1.x), so they need those versions to run unchanged.
