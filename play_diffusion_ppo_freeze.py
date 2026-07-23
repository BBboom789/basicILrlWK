"""
播放"Diffusion蒸馏 + PPO(冻结前2层)微调"得到的最佳模型，
在交互式MuJoCo窗口中展示效果。
用法: python play_diffusion_ppo_freeze.py [模型路径] [episode数]
"""
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
import loco_mujoco

torch.manual_seed(42)
np.random.seed(42)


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


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else "diffusion_ppo_freeze_best_model.pth"
    num_episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    max_steps_per_episode = 200

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    print("正在创建环境...")
    env = loco_mujoco.LocoEnv.make("HumanoidTorque.run", dataset_type="perfect")

    state_dim = 36
    action_dim = 13
    policy = PPOPolicy(state_dim, action_dim).to(device)
    policy.load_state_dict(torch.load(model_path, map_location=device))
    policy.eval()
    print(f"已加载模型: {model_path}")

    print("正在打开MuJoCo交互窗口，请查看弹出的窗口...")
    try:
        with torch.no_grad():
            for episode in range(num_episodes):
                state = env.reset()
                episode_reward = 0.0
                step = 0
                for step in range(max_steps_per_episode):
                    state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
                    mean, _ = policy(state_tensor, episode)
                    action = np.clip(mean.cpu().numpy()[0], -1.0, 1.0)
                    state, reward, done, info = env.step(action)
                    episode_reward += reward
                    env.render()
                    if done:
                        break
                print(f"Episode {episode + 1}/{num_episodes}: reward={episode_reward:.2f}, steps={step + 1}")
    except KeyboardInterrupt:
        print("用户中断播放。")
    finally:
        try:
            env.stop()
        except Exception:
            pass


if __name__ == "__main__":
    main()
