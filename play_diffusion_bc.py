"""
加载训练好的 Diffusion Policy（扩散策略）模型，在交互式MuJoCo窗口中播放/展示效果。
用法: python play_diffusion_bc.py [模型路径] [episode数]
"""
import sys
import math
import numpy as np
import torch
import torch.nn as nn
import loco_mujoco

torch.manual_seed(42)
np.random.seed(42)

NUM_DIFFUSION_STEPS = 20


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / max(half_dim - 1, 1)
        emb = torch.exp(
            torch.arange(half_dim, device=device, dtype=torch.float32) * -emb
        )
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


def sample_action(model, scheduler, state_np, action_dim, device):
    state_tensor = torch.tensor(state_np, dtype=torch.float32).unsqueeze(0).to(device)
    action = scheduler.sample(model, state_tensor, action_dim, device)
    return action.cpu().numpy()[0]


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else "diffusion_bc_model.pth"
    num_episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    max_steps_per_episode = 1000

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    print("正在创建环境...")
    env = loco_mujoco.LocoEnv.make("HumanoidTorque.run", dataset_type="perfect")

    state_dim = 36
    action_dim = 13
    model = DiffusionPolicy(state_dim, action_dim).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    scheduler = DiffusionScheduler(NUM_DIFFUSION_STEPS, device)
    print(f"已加载模型: {model_path}")

    print("正在打开MuJoCo交互窗口，请查看弹出的窗口...")
    try:
        with torch.no_grad():
            for episode in range(num_episodes):
                state = env.reset()
                episode_reward = 0.0
                step = 0
                for step in range(max_steps_per_episode):
                    action = sample_action(model, scheduler, state, action_dim, device)
                    action = np.clip(action, -1.0, 1.0)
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
