"""
Diffusion Policy + PPO 结合训练脚本
====================================
核心思路（BC预训练 + PPO微调，两阶段）：
  阶段1（蒸馏/BC预训练）：加载已训练好的 Diffusion Policy（去噪扩散策略），
      用它在专家数据集的状态上采样出"教师动作"，把这些(state, teacher_action)
      样本蒸馏进一个标准的 PPO 高斯策略网络（只回归均值），从而让 PPO 策略
      一开始就具备接近专家的动作分布，而不是从随机初始化开始。
      之所以要"蒸馏"而不是直接把扩散模型当PPO策略用，是因为扩散策略的
      log_prob 需要对整条去噪链做积分，没有闭式解，无法直接套入PPO的
      重要性采样比值(ratio)计算，因此工程上更稳妥的方式是先蒸馏出一个
      可求闭式log_prob的高斯策略，再用它做标准PPO强化学习微调。
  阶段2（PPO微调）：复用 ppo_v8.py 中验证过的 PPOPolicy/PPOValue/ppo_update
      逻辑，在环境中真实交互，用强化学习进一步提升蒸馏后策略的性能。
  阶段3：测试并录制视频，同时输出关节角度等对比图。
"""
import math
import os

import cv2
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

import loco_mujoco

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Noto Sans CJK JP', 'SimHei']
plt.rcParams['font.size'] = 12
plt.rcParams['axes.unicode_minus'] = False

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")


# ========================= 1. Diffusion Policy 定义（与 bc_4.py 保持一致） =========================
NUM_DIFFUSION_STEPS = 20


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        dev = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / max(half_dim - 1, 1)
        emb = torch.exp(torch.arange(half_dim, device=dev, dtype=torch.float32) * -emb)
        emb = t.float()[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class DiffusionPolicy(nn.Module):
    def __init__(self, state_dim, action_dim, time_dim=64, hidden_dim=256):
        super(DiffusionPolicy, self).__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim * 4),
            nn.Mish(),
            nn.Linear(time_dim * 4, time_dim),
        )
        self.network = nn.Sequential(
            nn.Linear(state_dim + action_dim + time_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Mish(),
            nn.Linear(hidden_dim // 2, action_dim),
        )

    def forward(self, noisy_action, state, t):
        t_emb = self.time_mlp(t)
        x = torch.cat([noisy_action, state, t_emb], dim=-1)
        return self.network(x)


class DiffusionScheduler:
    def __init__(self, num_timesteps, device, beta_start=1e-4, beta_end=0.02):
        self.num_timesteps = num_timesteps
        betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod

    @torch.no_grad()
    def sample(self, model, state, action_dim, device):
        model.eval()
        batch_size = state.shape[0]
        action = torch.randn(batch_size, action_dim, device=device)
        for t in reversed(range(self.num_timesteps)):
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
            predicted_noise = model(action, state, t_batch)
            alpha = self.alphas[t]
            alpha_cumprod = self.alphas_cumprod[t]
            beta = self.betas[t]
            coef1 = 1.0 / torch.sqrt(alpha)
            coef2 = beta / torch.sqrt(1.0 - alpha_cumprod)
            mean = coef1 * (action - coef2 * predicted_noise)
            if t > 0:
                noise = torch.randn_like(action)
                action = mean + torch.sqrt(beta) * noise
            else:
                action = mean
        return torch.clamp(action, -1.0, 1.0)


# ========================= 2. PPO 策略/价值网络定义（与 ppo_v8.py 保持一致） =========================
class PPOPolicy(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(PPOPolicy, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )
        self.log_std = nn.Parameter(torch.ones(output_dim) * 0.5)

    def forward(self, state, episode=0):
        mean = torch.tanh(self.network(state))
        log_std_clipped = torch.clamp(self.log_std, -2.3, 5)
        std = torch.exp(torch.clamp(log_std_clipped - 0.0001 * episode, -20, 5))
        return mean, std

    def get_action(self, state, episode=0):
        mean, std = self(state, episode)
        dist = Normal(mean, std)
        action = dist.sample()
        action = torch.clamp(action, -1.0, 1.0)
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob


class PPOValue(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        return self.network(x)


def compute_returns(rewards, gamma=0.95):
    returns = []
    discounted_reward = 0
    for reward in reversed(rewards):
        discounted_reward = reward + gamma * discounted_reward
        returns.insert(0, discounted_reward)
    return torch.as_tensor(returns, dtype=torch.float32)


def soft_update(target, source, tau=0.05):
    for target_param, source_param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(tau * source_param.data + (1.0 - tau) * target_param.data)


def ppo_update(policy, value_net, target_value_net, optimizer, value_optimizer, states, actions,
               log_probs_old, returns, episode, clip_eps=0.1, epochs=10, entropy_coef=0.1,
               smooth_coef=0.2, temporal_smooth_coef=0.1):
    policy.train()
    value_net.train()
    actor_losses = []
    value_losses = []

    for _ in range(epochs):
        mean, std = policy(states, episode)
        dist = Normal(mean, std)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        values = value_net(states).squeeze()

        with torch.no_grad():
            target_values = target_value_net(states).squeeze()

        advantages = returns - target_values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        advantages = torch.clamp(advantages, -10, 10)

        ratio = torch.clamp(torch.exp(log_probs - log_probs_old.detach()), 0.01, 100.0)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
        entropy = dist.entropy().mean()

        smooth_loss = 0
        if len(actions) > 1:
            action_diff = (actions[1:] - actions[:-1]).pow(2).mean()
            smooth_loss = smooth_coef * action_diff

        temporal_smooth_loss = 0
        if len(actions) > 1:
            temporal_diff = torch.diff(actions, dim=0).pow(2).mean()
            temporal_smooth_loss = temporal_smooth_coef * temporal_diff

        actor_loss = -torch.min(surr1, surr2).mean() - entropy_coef * entropy + smooth_loss + temporal_smooth_loss
        value_loss = (values - target_values.detach()).pow(2).mean()

        optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
        optimizer.step()

        value_optimizer.zero_grad()
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(value_net.parameters(), 10.0)
        value_optimizer.step()

        soft_update(target_value_net, value_net, tau=0.05)

        actor_losses.append(actor_loss.item())
        value_losses.append(value_loss.item())

    return np.mean(actor_losses), np.mean(value_losses)


# ========================= 3. 加载环境 =========================
env = loco_mujoco.LocoEnv.make("HumanoidTorque.run", dataset_type="perfect")
state_dim = 36
action_dim = 13

policy = PPOPolicy(state_dim, action_dim).to(device)
value_net = PPOValue(state_dim).to(device)
target_value_net = PPOValue(state_dim).to(device)
target_value_net.load_state_dict(value_net.state_dict())

optimizer = optim.Adam(policy.parameters(), lr=1e-4, weight_decay=1e-5)
value_optimizer = optim.Adam(value_net.parameters(), lr=5e-4, weight_decay=1e-5)

table_dir = "/home/zheng/mujoco/table/diffusion_ppo_train"
os.makedirs(table_dir, exist_ok=True)


# ========================= 阶段1：加载 Diffusion Policy，蒸馏到 PPOPolicy =========================
DIFFUSION_MODEL_PATH = "diffusion_bc_model.pth"
DISTILL_EPOCHS = 100
DISTILL_BATCH_SIZE = 256

print(f"\n===== 阶段1：加载扩散策略 {DIFFUSION_MODEL_PATH} 并蒸馏到 PPO 高斯策略 =====")
diffusion_model = DiffusionPolicy(state_dim, action_dim).to(device)
diffusion_model.load_state_dict(torch.load(DIFFUSION_MODEL_PATH, map_location=device))
diffusion_model.eval()
scheduler = DiffusionScheduler(NUM_DIFFUSION_STEPS, device)

dataset = env.create_dataset()
dataset_states = dataset["states"]
states_tensor_all = torch.tensor(dataset_states, dtype=torch.float32)
num_states = states_tensor_all.shape[0]
print(f"蒸馏使用的状态样本数: {num_states}")

distill_optimizer = optim.Adam(policy.parameters(), lr=1e-3)
distill_losses = []

for epoch in range(DISTILL_EPOCHS):
    perm = torch.randperm(num_states)
    epoch_loss = 0.0
    num_batches = 0
    for start in range(0, num_states, DISTILL_BATCH_SIZE):
        idx = perm[start:start + DISTILL_BATCH_SIZE]
        state_batch = states_tensor_all[idx].to(device)

        # 用扩散策略采样"教师动作"
        teacher_action = scheduler.sample(diffusion_model, state_batch, action_dim, device)

        # PPO策略均值回归到教师动作
        mean, _ = policy(state_batch, episode=0)
        loss = nn.functional.mse_loss(mean, teacher_action)

        distill_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
        distill_optimizer.step()

        epoch_loss += loss.item()
        num_batches += 1

    avg_loss = epoch_loss / num_batches
    distill_losses.append(avg_loss)
    print(f"蒸馏轮次 {epoch + 1}/{DISTILL_EPOCHS}, 均值回归损失: {avg_loss:.4f}")

plt.figure(figsize=(10, 6))
plt.plot(distill_losses, label="蒸馏损失（PPO均值 vs 扩散策略教师动作）")
plt.xlabel("轮次")
plt.ylabel("MSE损失")
plt.title("Diffusion Policy 蒸馏至 PPO 高斯策略 - 损失曲线")
plt.legend(frameon=False)
plt.grid(True)
plt.savefig(os.path.join(table_dir, "蒸馏损失曲线.png"))
plt.close()

torch.save(policy.state_dict(), "diffusion_ppo_init_model.pth")
print("蒸馏完成，初始化后的PPO策略已保存为 diffusion_ppo_init_model.pth")


# ========================= 阶段2：PPO 强化学习微调 =========================
print("\n===== 阶段2：在环境中用PPO对蒸馏后的策略进行强化学习微调 =====")

num_episodes = 1000  # 由于已经用扩散策略蒸馏做了良好的初始化，微调所需轮数远少于从零训练的7000轮
max_steps_per_episode = 200
gamma = 0.95
batch_states, batch_actions, batch_log_probs, batch_returns = [], [], [], []

running_reward_mean = 0.0
running_reward_std = 1.0
running_reward_count = 0
alpha = 0.1
action_norm_penalty = 0.01
short_episode_penalty = 0.8
long_episode_bonus = 4.0
survival_reward = 2.0

episode_rewards_record = []
actor_loss_record = []
value_loss_record = []
stability_metrics = []

max_steps = 0
longest_model_path = "diffusion_ppo_longest_steps_model.pth"

for episode in range(num_episodes):
    state = env.reset()
    episode_reward = 0
    states, actions, rewards, log_probs_old = [], [], [], []
    episode_stability = []

    raw_rewards = []
    prev_action = None
    for step in range(max_steps_per_episode):
        state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
        action, log_prob = policy.get_action(state_tensor, episode)
        action = action.cpu().numpy()[0]

        next_state, reward, done, info = env.step(action)
        action_norm = np.linalg.norm(action)
        if action_norm > 2.0:
            reward -= action_norm_penalty * action_norm

        if not done:
            reward += survival_reward
        raw_rewards.append(reward)
        episode_reward += reward

        if step > 0:
            action_diff = np.linalg.norm(action - prev_action)
            episode_stability.append(action_diff)
        prev_action = action

        states.append(state_tensor)
        actions.append(torch.as_tensor(action, dtype=torch.float32).unsqueeze(0).to(device))
        rewards.append(reward)
        log_probs_old.append(log_prob)

        state = next_state
        if done:
            break

    episode_steps = len(raw_rewards)
    if episode_steps > max_steps:
        max_steps = episode_steps
        torch.save(policy.state_dict(), longest_model_path)
        print(f"保存最长步数模型，步数 {max_steps}，第 {episode + 1} 轮")

    if len(raw_rewards) < 3:
        penalty = short_episode_penalty / len(raw_rewards)
        raw_rewards = [r - penalty for r in raw_rewards]
        episode_reward -= penalty

    if len(raw_rewards) > 3:
        bonus = long_episode_bonus * np.log(len(raw_rewards))
        raw_rewards = [r + bonus for r in raw_rewards]
        episode_reward += bonus

    if raw_rewards:
        episode_rewards = np.array(raw_rewards)
        episode_mean = np.mean(episode_rewards)
        episode_std = np.std(episode_rewards) + 1e-8

        if running_reward_count == 0:
            running_reward_mean = episode_mean
            running_reward_std = episode_std
        else:
            running_reward_mean = (1 - alpha) * running_reward_mean + alpha * episode_mean
            running_reward_std = (1 - alpha) * running_reward_std + alpha * episode_std
        running_reward_count += 1

        rewards = [(r - running_reward_mean) / running_reward_std for r in raw_rewards]
    else:
        rewards = raw_rewards

    stability = np.mean(episode_stability) if episode_stability else 0
    stability_metrics.append(stability)
    episode_rewards_record.append(episode_reward)

    returns = compute_returns(rewards, gamma=0.97).to(device)

    batch_states.extend(states)
    batch_actions.extend(actions)
    batch_log_probs.extend(log_probs_old)
    batch_returns.extend(returns)

    if (episode + 1) % 60 == 0:
        batch_states_cat = torch.cat(batch_states)
        batch_actions_cat = torch.cat(batch_actions)
        batch_log_probs_cat = torch.cat(batch_log_probs)
        batch_returns_cat = torch.as_tensor(batch_returns, dtype=torch.float32).to(device)

        actor_loss, value_loss = ppo_update(
            policy, value_net, target_value_net, optimizer, value_optimizer,
            batch_states_cat, batch_actions_cat, batch_log_probs_cat, batch_returns_cat,
            episode, temporal_smooth_coef=0.1
        )
        actor_loss_record.append(actor_loss)
        value_loss_record.append(value_loss)
        batch_states, batch_actions, batch_log_probs, batch_returns = [], [], [], []

    print(f"Episode {episode + 1}/{num_episodes}, Reward: {episode_reward:.2f}, Steps: {len(rewards)}")

torch.save(policy.state_dict(), "diffusion_ppo_model.pth")
print("最终模型已保存为 diffusion_ppo_model.pth")

# ========================= 可视化 =========================
plt.figure(figsize=(10, 6))
plt.plot(episode_rewards_record, label="原始总奖励", alpha=0.5)
avg_rewards = [np.mean(episode_rewards_record[max(0, i - 10):i + 1]) for i in range(len(episode_rewards_record))]
plt.plot(avg_rewards, label="平滑平均奖励（窗口=10）", linestyle="--")
plt.xlabel("训练轮数")
plt.ylabel("奖励")
plt.title("Diffusion+PPO 奖励变化曲线")
plt.legend(frameon=False)
plt.grid(True)
plt.savefig(os.path.join(table_dir, "Diffusion_PPO奖励变化曲线.png"))
plt.close()

plt.figure(figsize=(10, 6))
plt.plot(actor_loss_record, label="策略损失")
plt.plot(value_loss_record, label="价值损失")
plt.xlabel("更新次数")
plt.ylabel("损失")
plt.title("Diffusion+PPO 损失函数曲线")
plt.legend(frameon=False)
plt.grid(True)
plt.savefig(os.path.join(table_dir, "Diffusion_PPO损失函数曲线.png"))
plt.close()

plt.figure(figsize=(10, 6))
plt.plot(stability_metrics, label="动作稳定性（动作差的均值）")
plt.xlabel("训练轮数")
plt.ylabel("稳定性")
plt.title("Diffusion+PPO 动作稳定性变化曲线")
plt.legend(frameon=False)
plt.grid(True)
plt.savefig(os.path.join(table_dir, "Diffusion_PPO动作稳定性曲线.png"))
plt.close()


# ========================= 阶段3：测试并录制视频 =========================
def record_test(policy, env, video_dir, prefix="diffusion_ppo"):
    policy.eval()
    total_reward = 0
    max_steps_ep = 200
    num_ep = 10
    total_steps = 0
    ep_max_steps = 0
    max_episode = 0
    max_episode_joint_angles = []
    episode_steps = []

    video_path = os.path.join(video_dir, f"{prefix}.mp4")
    os.makedirs(video_dir, exist_ok=True)
    os.makedirs(table_dir, exist_ok=True)
    print(f"视频将保存至：{video_path}")

    model = env._model
    viewer = mujoco.Renderer(model, width=640, height=480)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(video_path, fourcc, 30.0, (640, 480))
    if not video_writer.isOpened():
        print("错误：VideoWriter 初始化失败")
        return total_reward, total_steps

    with torch.no_grad():
        for episode in range(num_ep):
            state = env.reset()
            episode_reward = 0
            step = 0
            episode_joint_angles = []
            print(f"\n开始 {prefix} 第 {episode + 1}/{num_ep} 回合")

            while step < max_steps_ep:
                state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
                mean, _ = policy(state_tensor, episode)
                action = mean.cpu().numpy()[0]
                action = np.clip(action, -1.0, 1.0)
                next_state, reward, done, info = env.step(action)
                if not done:
                    reward += survival_reward
                episode_reward += reward
                state = next_state

                data = env._data
                mujoco.mj_forward(model, data)
                viewer.update_scene(data, camera="track")
                frame = viewer.render()
                episode_joint_angles.append(data.qpos[:19].copy())

                if frame is not None and frame.size > 0:
                    if frame.shape != (480, 640, 3):
                        frame = cv2.resize(frame, (640, 480))
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    video_writer.write(frame_bgr)

                step += 1
                total_steps += 1
                print(f"{prefix} 第 {episode + 1} 回合，第 {step} 步，奖励: {reward:.4f}, 完成: {done}")

                if done:
                    print(f"{prefix} 第 {episode + 1} 回合在第 {step} 步终止，奖励: {episode_reward:.2f}")
                    break

            total_reward += episode_reward
            episode_steps.append(step)
            if step > ep_max_steps:
                ep_max_steps = step
                max_episode = episode + 1
                max_episode_joint_angles = episode_joint_angles

    video_writer.release()
    print(f"{prefix} 在 {num_ep} 回合中的总奖励: {total_reward:.2f}, 总步数: {total_steps}")

    plt.figure(figsize=(10, 6))
    episodes_x = np.arange(1, num_ep + 1)
    plt.plot(episodes_x, episode_steps, label='每回合时间步数', marker='o')
    avg_steps = np.mean(episode_steps)
    plt.axhline(y=avg_steps, color='r', linestyle='--', label=f'平均时间步数: {avg_steps:.2f}')
    plt.title('Diffusion+PPO 十轮测试时间步曲线')
    plt.xlabel('回合')
    plt.ylabel('时间步数')
    plt.legend(frameon=False)
    plt.grid(True)
    plt.savefig(os.path.join(table_dir, 'Diffusion_PPO十轮测试时间步曲线.png'))
    plt.close()

    return total_reward, total_steps


video_dir = "/home/zheng/mujoco/new_test_videos"
print("\n测试 Diffusion+PPO 模型并录制视频：")
final_reward, final_steps = record_test(policy, env, video_dir, "diffusion_ppo")

print("\n===== 训练结束 =====")
print(f"蒸馏初始模型: diffusion_ppo_init_model.pth")
print(f"最长步数模型: {longest_model_path} (max_steps={max_steps})")
print(f"最终模型: diffusion_ppo_model.pth")
