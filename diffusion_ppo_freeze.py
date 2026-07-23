"""
在 diffusion_ppo_continue.py 续训得到的最佳模型基础上，
增加"冻结前2层"处理后再继续PPO微调。

冻结方案：
  PPOPolicy.network 结构为：
    network[0] = Linear(36 -> 256)   <- 冻结（保留蒸馏学到的底层状态特征提取）
    network[1] = ReLU
    network[2] = Linear(256 -> 128)  <- 冻结（保留蒸馏学到的中层特征）
    network[3] = ReLU
    network[4] = Linear(128 -> 13)   <- 可训练（只微调输出层，将中层特征映射为动作）
  log_std 保持可训练（PPO需要自适应调整探索噪声）。

好处：
  - 蒸馏阶段已经从 Diffusion Policy 学到了较好的状态->隐层特征映射，
    冻结前两层可以防止PPO微调的策略梯度噪声破坏这部分已经学好的表示，
  - 只需要训练最后一层（13*128+13个参数），微调更快、更稳定，
    不容易发生像上一版无冻结/无标准差保护那样"一言不合就把好模型冲毁"的问题。
"""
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

plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'Noto Sans CJK JP', 'SimHei']
plt.rcParams['font.size'] = 12
plt.rcParams['axes.unicode_minus'] = False

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")


# ========================= PPO 策略/价值网络定义 =========================
class PPOPolicy(nn.Module):
    def __init__(self, input_dim, output_dim, init_log_std=-1.5):
        super(PPOPolicy, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),   # network[0] 将被冻结
            nn.ReLU(),                   # network[1]
            nn.Linear(256, 128),         # network[2] 将被冻结
            nn.ReLU(),                   # network[3]
            nn.Linear(128, output_dim),  # network[4] 保持可训练
        )
        self.log_std = nn.Parameter(torch.ones(output_dim) * init_log_std)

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

    def freeze_first_n_linear_layers(self, n=2):
        """冻结 network 中前 n 个 Linear 层的参数（不冻结 ReLU，因为它无参数）"""
        linear_layers = [m for m in self.network if isinstance(m, nn.Linear)]
        for layer in linear_layers[:n]:
            for param in layer.parameters():
                param.requires_grad = False
        return linear_layers[:n]

    def print_trainable_status(self):
        for name, param in self.named_parameters():
            print(f"  {name}: requires_grad={param.requires_grad}, shape={tuple(param.shape)}")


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
               log_probs_old, returns, episode, clip_eps=0.1, epochs=10, entropy_coef=0.05,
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
        torch.nn.utils.clip_grad_norm_(
            [p for p in policy.parameters() if p.requires_grad], 5.0
        )
        optimizer.step()

        value_optimizer.zero_grad()
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(value_net.parameters(), 10.0)
        value_optimizer.step()

        soft_update(target_value_net, value_net, tau=0.05)

        actor_losses.append(actor_loss.item())
        value_losses.append(value_loss.item())

    return np.mean(actor_losses), np.mean(value_losses)


# ========================= 加载环境 =========================
env = loco_mujoco.LocoEnv.make("HumanoidTorque.run", dataset_type="perfect")
state_dim = 36
action_dim = 13

# 优先从上一轮续训得到的最佳模型继续（已经比蒸馏刚出炉时更适应环境），
# 若不存在则退回蒸馏初始模型
CANDIDATE_INIT_PATHS = [
    "diffusion_ppo_continue_best_model.pth",
    "diffusion_ppo_init_model.pth",
]
INIT_MODEL_PATH = next((p for p in CANDIDATE_INIT_PATHS if os.path.exists(p)), None)
if INIT_MODEL_PATH is None:
    raise FileNotFoundError(f"未找到可用的初始模型，候选路径: {CANDIDATE_INIT_PATHS}")

INIT_STD_LOG = -1.5  # std ≈ 0.22

policy = PPOPolicy(state_dim, action_dim, init_log_std=INIT_STD_LOG).to(device)
print(f"加载初始策略: {INIT_MODEL_PATH}")
state_dict = torch.load(INIT_MODEL_PATH, map_location=device)
policy.load_state_dict(state_dict)
with torch.no_grad():
    policy.log_std.fill_(INIT_STD_LOG)
print(f"已将 log_std 重置为 {INIT_STD_LOG} (std≈{np.exp(INIT_STD_LOG):.3f})")

# ---- 冻结前2层 ----
frozen_layers = policy.freeze_first_n_linear_layers(n=2)
print(f"\n已冻结前 {len(frozen_layers)} 个 Linear 层: {[tuple(l.weight.shape) for l in frozen_layers]}")
print("当前各参数可训练状态：")
policy.print_trainable_status()

value_net = PPOValue(state_dim).to(device)
target_value_net = PPOValue(state_dim).to(device)
target_value_net.load_state_dict(value_net.state_dict())

# 优化器只优化 requires_grad=True 的参数（冻结层不会被更新）
trainable_params = [p for p in policy.parameters() if p.requires_grad]
optimizer = optim.Adam(trainable_params, lr=1e-4, weight_decay=1e-5)
value_optimizer = optim.Adam(value_net.parameters(), lr=5e-4, weight_decay=1e-5)

table_dir = "/home/zheng/mujoco/table/diffusion_ppo_freeze"
os.makedirs(table_dir, exist_ok=True)


# ========================= 微调前 sanity check =========================
def quick_eval(policy, env, num_episodes=10, max_steps=200):
    policy.eval()
    steps_list = []
    with torch.no_grad():
        for _ in range(num_episodes):
            state = env.reset()
            for step in range(max_steps):
                state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
                mean, _ = policy(state_tensor, 0)
                action = np.clip(mean.cpu().numpy()[0], -1.0, 1.0)
                state, reward, done, info = env.step(action)
                if done:
                    break
            steps_list.append(step + 1)
    policy.train()
    return steps_list


print("\n微调前 sanity check（确定性均值动作，10轮）:")
init_steps = quick_eval(policy, env)
print(f"步数: {init_steps}, 平均: {np.mean(init_steps):.1f}")


# ========================= PPO 强化学习微调（冻结前2层） =========================
print("\n===== 开始PPO微调（冻结前2层，只训练输出层+log_std）=====")

num_episodes = 3000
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
longest_model_path = "diffusion_ppo_freeze_longest_model.pth"
best_model_path = "diffusion_ppo_freeze_best_model.pth"
best_avg_steps = 0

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

    if (episode + 1) % 100 == 0:
        eval_steps = quick_eval(policy, env, num_episodes=5)
        avg_steps = np.mean(eval_steps)
        print(f"[评估] 第 {episode + 1} 轮后，确定性均值动作5轮平均步数: {avg_steps:.1f} ({eval_steps})")
        if avg_steps > best_avg_steps:
            best_avg_steps = avg_steps
            torch.save(policy.state_dict(), best_model_path)
            print(f"  -> 新的最佳评估模型已保存 (avg_steps={avg_steps:.1f})")

    print(f"Episode {episode + 1}/{num_episodes}, Reward: {episode_reward:.2f}, Steps: {len(rewards)}")

torch.save(policy.state_dict(), "diffusion_ppo_freeze_final_model.pth")
print("最终模型已保存为 diffusion_ppo_freeze_final_model.pth")

# ========================= 可视化 =========================
plt.figure(figsize=(10, 6))
plt.plot(episode_rewards_record, label="原始总奖励", alpha=0.5)
avg_rewards = [np.mean(episode_rewards_record[max(0, i - 10):i + 1]) for i in range(len(episode_rewards_record))]
plt.plot(avg_rewards, label="平滑平均奖励（窗口=10）", linestyle="--")
plt.xlabel("训练轮数")
plt.ylabel("奖励")
plt.title("Diffusion+PPO(冻结前2层) 奖励变化曲线")
plt.legend(frameon=False)
plt.grid(True)
plt.savefig(os.path.join(table_dir, "冻结2层_奖励变化曲线.png"))
plt.close()

plt.figure(figsize=(10, 6))
plt.plot(actor_loss_record, label="策略损失")
plt.plot(value_loss_record, label="价值损失")
plt.xlabel("更新次数")
plt.ylabel("损失")
plt.title("Diffusion+PPO(冻结前2层) 损失函数曲线")
plt.legend(frameon=False)
plt.grid(True)
plt.savefig(os.path.join(table_dir, "冻结2层_损失函数曲线.png"))
plt.close()


# ========================= 测试并录制视频 =========================
def record_test(policy, env, video_dir, prefix="diffusion_ppo_freeze"):
    policy.eval()
    total_reward = 0
    max_steps_ep = 200
    num_ep = 10
    total_steps = 0
    episode_steps = []

    video_path = os.path.join(video_dir, f"{prefix}.mp4")
    os.makedirs(video_dir, exist_ok=True)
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
            print(f"\n开始 {prefix} 第 {episode + 1}/{num_ep} 回合")

            while step < max_steps_ep:
                state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
                mean, _ = policy(state_tensor, episode)
                action = np.clip(mean.cpu().numpy()[0], -1.0, 1.0)
                next_state, reward, done, info = env.step(action)
                if not done:
                    reward += survival_reward
                episode_reward += reward
                state = next_state

                data = env._data
                mujoco.mj_forward(model, data)
                viewer.update_scene(data, camera="track")
                frame = viewer.render()

                if frame is not None and frame.size > 0:
                    if frame.shape != (480, 640, 3):
                        frame = cv2.resize(frame, (640, 480))
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    video_writer.write(frame_bgr)

                step += 1
                total_steps += 1

                if done:
                    print(f"{prefix} 第 {episode + 1} 回合在第 {step} 步终止，奖励: {episode_reward:.2f}")
                    break

            total_reward += episode_reward
            episode_steps.append(step)

    video_writer.release()
    print(f"{prefix} 在 {num_ep} 回合中的总奖励: {total_reward:.2f}, 总步数: {total_steps}")
    print(f"各回合步数: {episode_steps}, 平均: {np.mean(episode_steps):.1f}")
    return total_reward, total_steps


best_path_to_use = best_model_path if os.path.exists(best_model_path) else "diffusion_ppo_freeze_final_model.pth"
print(f"\n加载用于测试的模型: {best_path_to_use}")
policy.load_state_dict(torch.load(best_path_to_use, map_location=device))

video_dir = "/home/zheng/mujoco/new_test_videos"
print("\n测试 Diffusion+PPO(冻结前2层) 模型并录制视频：")
final_reward, final_steps = record_test(policy, env, video_dir, "diffusion_ppo_freeze")

print("\n===== 冻结2层续训结束 =====")
print(f"初始来源模型: {INIT_MODEL_PATH}")
print(f"最长步数模型: {longest_model_path} (max_steps={max_steps})")
print(f"最佳评估模型: {best_model_path} (best_avg_steps={best_avg_steps:.1f})")
print(f"最终模型: diffusion_ppo_freeze_final_model.pth")
