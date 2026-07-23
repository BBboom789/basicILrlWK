"""
先无渲染快速跑若干个episode，找出存活步数最长（活得最久）的一轮，
然后重新播种随机数并重放整个序列，只在目标episode打开交互窗口播放。

用法: python play_bc_best.py [模型路径] [扫描episode数]
"""
import sys
import numpy as np
import torch
import torch.nn as nn
import loco_mujoco

MODEL_PATH = sys.argv[1] if len(sys.argv) > 1 else "bc_model.pth"
SCAN_EPISODES = int(sys.argv[2]) if len(sys.argv) > 2 else 30
MAX_STEPS_PER_EPISODE = 1000
SEED = 42


class BCModel(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(BCModel, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )

    def forward(self, x):
        return self.network(x)


def run_episode(env, model, device, render=False):
    state = env.reset()
    episode_reward = 0.0
    step = 0
    with torch.no_grad():
        for step in range(MAX_STEPS_PER_EPISODE):
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
            action = model(state_tensor).cpu().numpy()[0]
            action = np.clip(action, -1.0, 1.0)
            state, reward, done, info = env.step(action)
            episode_reward += reward
            if render:
                env.render()
            if done:
                break
    return step + 1, episode_reward


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    state_dim = 36
    action_dim = 13
    model = BCModel(state_dim, action_dim).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print(f"已加载模型: {MODEL_PATH}")

    # ---- 第一遍：无渲染快速扫描，找出存活最久的episode ----
    print(f"\n第一遍扫描 {SCAN_EPISODES} 个episode（无渲染，寻找存活最久的一轮）...")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    env = loco_mujoco.LocoEnv.make("HumanoidTorque.run", dataset_type="perfect")

    steps_list = []
    for ep in range(SCAN_EPISODES):
        steps, reward = run_episode(env, model, device, render=False)
        steps_list.append(steps)
        print(f"  Episode {ep + 1}/{SCAN_EPISODES}: steps={steps}, reward={reward:.2f}")

    best_idx = int(np.argmax(steps_list))
    best_steps = steps_list[best_idx]
    print(f"\n存活最久的是第 {best_idx + 1} 轮，共 {best_steps} 步。")
    env.stop()

    # ---- 第二遍：重新播种，复现相同的episode顺序，只渲染目标episode ----
    print("\n正在打开MuJoCo交互窗口，重放存活最久的一轮，请查看弹出的窗口...")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    env = loco_mujoco.LocoEnv.make("HumanoidTorque.run", dataset_type="perfect")

    try:
        for ep in range(SCAN_EPISODES):
            is_target = (ep == best_idx)
            steps, reward = run_episode(env, model, device, render=is_target)
            if is_target:
                print(f"[播放] Episode {ep + 1}: steps={steps}, reward={reward:.2f}")
                break
    except KeyboardInterrupt:
        print("用户中断播放。")
    finally:
        try:
            env.stop()
        except Exception:
            pass


if __name__ == "__main__":
    main()
