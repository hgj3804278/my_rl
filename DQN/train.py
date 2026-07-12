
import torch
import numpy as np
import time
from env_wrapper import make_env
from ddqn_agent import DDQNAgent

def train_ddqn(num_episodes=1000, target_update_freq=1000, save_path="breakout_ddqn.pth"):
    """
    训练 Double DQN 智能体玩 Breakout
    """
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 创建环境
    env = make_env()
    n_actions = env.action_space.n
    print(f"Action space size: {n_actions}")

    # 初始化智能体
    agent = DDQNAgent(
        n_actions=n_actions,
        device=device,
        lr=1e-4,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=1000000,
        buffer_capacity=1000000,
        batch_size=32
    )

    episode_rewards = []
    best_reward = -np.inf

    print("Starting training...")
    start_time = time.time()

    for episode in range(1, num_episodes + 1):
        state, _ = env.reset()
        total_reward = 0
        done = False
        step_count = 0

        while not done:
            # 选择动作
            action = agent.select_action(state)
            
            # 执行动作
            next_state, reward, done, truncated, info = env.step(action)
            total_reward += reward
            step_count += 1

            # 存储经验
            agent.memory.push(state, action, reward, next_state, done)
            
            # 优化模型
            loss = agent.optimize_model()
            
            # 更新状态
            state = next_state

            # 定期更新目标网络
            if agent.steps_done % target_update_freq == 0:
                agent.update_target_network()

        episode_rewards.append(total_reward)
        avg_reward = np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else np.mean(episode_rewards)

        if episode % 10 == 0:
            elapsed = time.time() - start_time
            print(f"Episode {episode}/{num_episodes} | Reward: {total_reward:.2f} | Avg Last 100: {avg_reward:.2f} | Steps: {agent.steps_done} | Time: {elapsed:.1f}s")

        # 保存最佳模型
        if total_reward > best_reward:
            best_reward = total_reward
            torch.save(agent.policy_net.state_dict(), save_path)
            print(f"New best model saved with reward: {best_reward}")

    env.close()
    print("Training finished.")
    return episode_rewards

if __name__ == "__main__":
    # 开始训练
    rewards = train_ddqn(num_episodes=500) # 实际训练中可能需要更多 episodes

