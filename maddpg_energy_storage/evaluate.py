"""
评估脚本

功能：
1. 加载训练好的模型
2. 在测试环境中评估性能
3. 与基线策略对比
4. 生成详细的评估报告
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import os
import json
from datetime import datetime

from environment import PowerGridEnvironment, TragedyOfCommonsEnv
from maddpg import MADDPGTrainer, MADDPGAgent, device
from visualization import GridVisualizer, AgentBehaviorAnalyzer, compare_strategies


def load_model(model_path: str, n_agents: int, obs_dim: int, action_dim: int) -> MADDPGTrainer:
    """
    加载训练好的模型
    
    Args:
        model_path: 模型路径
        n_agents: 智能体数量
        obs_dim: 观测维度
        action_dim: 动作维度
        
    Returns:
        trainer: 训练器（已加载模型）
    """
    trainer = MADDPGTrainer(
        n_agents=n_agents,
        obs_dim=obs_dim,
        action_dim=action_dim
    )
    
    trainer.load_all(model_path)
    
    return trainer


def evaluate_episode(
    env,
    agents: list,
    use_noise: bool = False,
    render: bool = False
) -> dict:
    """
    评估单个回合
    
    Args:
        env: 环境
        agents: 智能体列表
        use_noise: 是否使用探索噪声
        render: 是否渲染
        
    Returns:
        episode_info: 回合信息字典
    """
    obs = env.reset()
    episode_reward = 0
    episode_length = 0
    total_violations = 0
    total_overloads = 0
    step_rewards = []
    step_actions = []
    step_obs = []
    
    viz = GridVisualizer(env) if render else None
    
    for step in range(env.time_steps):
        # 选择动作
        actions = []
        for i, agent in enumerate(agents):
            noise_weight = 0.0 if not use_noise else 0.1
            action = agent.select_action(obs[i], noise_weight=noise_weight)
            actions.append(action)
        actions = np.array(actions)
        
        # 执行
        next_obs, rewards, done, info = env.step(actions)
        
        # 记录
        step_obs.append(obs.copy())
        step_actions.append(actions.copy())
        step_rewards.append(rewards.copy())
        
        episode_reward += np.sum(rewards)
        total_violations += info.get('voltage_violations', 0)
        total_overloads += info.get('line_overloads', 0)
        
        # 渲染
        if render:
            env.render()
        
        obs = next_obs
        episode_length += 1
        
        if done:
            break
    
    return {
        'reward': episode_reward,
        'length': episode_length,
        'violations': total_violations,
        'overloads': total_overloads,
        'step_rewards': step_rewards,
        'step_actions': step_actions,
        'step_obs': step_obs,
        'state_summary': env.get_state_summary()
    }


def evaluate_model(
    env,
    trainer: MADDPGTrainer,
    n_episodes: int = 10,
    use_noise: bool = False
) -> dict:
    """
    评估模型
    
    Args:
        env: 环境
        trainer: 训练器
        n_episodes: 评估回合数
        use_noise: 是否使用噪声
        
    Returns:
        results: 评估结果
    """
    print(f"评估 {n_episodes} 个回合...")
    
    rewards = []
    violations = []
    overloads = []
    lengths = []
    
    for episode in range(n_episodes):
        episode_info = evaluate_episode(env, trainer.agents, use_noise=use_noise)
        
        rewards.append(episode_info['reward'])
        violations.append(episode_info['violations'])
        overloads.append(episode_info['overloads'])
        lengths.append(episode_info['length'])
        
        print(f"Episode {episode + 1}: Reward={episode_info['reward']:.2f}, "
              f"Violations={episode_info['violations']}, "
              f"Overloads={episode_info['overloads']}")
    
    results = {
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'mean_violations': np.mean(violations),
        'std_violations': np.std(violations),
        'mean_overloads': np.mean(overloads),
        'std_overloads': np.std(overloads),
        'mean_length': np.mean(lengths),
        'rewards': rewards,
        'violations': violations,
        'overloads': overloads
    }
    
    return results


def compare_with_baselines(
    env,
    trainer: MADDPGTrainer,
    n_episodes: int = 10
) -> dict:
    """
    与基线策略对比
    
    Args:
        env: 环境
        trainer: MADDPG训练器
        n_episodes: 评估回合数
        
    Returns:
        comparison: 对比结果
    """
    print("\n" + "=" * 60)
    print("与基线策略对比")
    print("=" * 60)
    
    comparison = {}
    
    # 1. MADDPG策略
    print("\n1. MADDPG策略...")
    maddpg_results = evaluate_model(env, trainer, n_episodes, use_noise=False)
    comparison['MADDPG'] = maddpg_results['mean_reward']
    print(f"   平均奖励: {maddpg_results['mean_reward']:.2f} ± {maddpg_results['std_reward']:.2f}")
    
    # 2. 随机策略
    print("\n2. 随机策略...")
    random_rewards = []
    for _ in range(n_episodes):
        obs = env.reset()
        total_reward = 0
        for _ in range(env.time_steps):
            actions = np.random.uniform(-1, 1, env.n_houses)
            obs, rewards, done, _ = env.step(actions)
            total_reward += np.sum(rewards)
        random_rewards.append(total_reward)
    comparison['Random'] = np.mean(random_rewards)
    print(f"   平均奖励: {np.mean(random_rewards):.2f} ± {np.std(random_rewards):.2f}")
    
    # 3. 贪婪策略
    print("\n3. 贪婪策略（固定充放电时间）...")
    greedy_rewards = []
    for _ in range(n_episodes):
        obs = env.reset()
        total_reward = 0
        for t in range(env.time_steps):
            if 10 <= t <= 14:
                actions = -0.5 * np.ones(env.n_houses)  # 午间充电
            elif 18 <= t <= 21:
                actions = 0.5 * np.ones(env.n_houses)   # 晚间放电
            else:
                actions = np.zeros(env.n_houses)
            obs, rewards, done, _ = env.step(actions)
            total_reward += np.sum(rewards)
        greedy_rewards.append(total_reward)
    comparison['Greedy'] = np.mean(greedy_rewards)
    print(f"   平均奖励: {np.mean(greedy_rewards):.2f} ± {np.std(greedy_rewards):.2f}")
    
    # 4. 固定SOC策略
    print("\n4. 固定SOC策略...")
    fixed_soc_rewards = []
    for _ in range(n_episodes):
        obs = env.reset()
        total_reward = 0
        for _ in range(env.time_steps):
            soc_error = 0.5 - env.soc_states
            actions = np.clip(soc_error, -1, 1)
            obs, rewards, done, _ = env.step(actions)
            total_reward += np.sum(rewards)
        fixed_soc_rewards.append(total_reward)
    comparison['Fixed_SOC'] = np.mean(fixed_soc_rewards)
    print(f"   平均奖励: {np.mean(fixed_soc_rewards):.2f} ± {np.std(fixed_soc_rewards):.2f}")
    
    return comparison


def run_evaluation(
    model_path: str,
    env_config: dict,
    n_episodes: int = 10,
    save_dir: str = './evaluation_results'
):
    """
    运行完整评估流程
    
    Args:
        model_path: 模型路径
        env_config: 环境配置
        n_episodes: 评估回合数
        save_dir: 保存目录
    """
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    eval_dir = os.path.join(save_dir, f'eval_{timestamp}')
    os.makedirs(eval_dir, exist_ok=True)
    
    # 创建环境
    env = PowerGridEnvironment(**env_config)
    
    # 加载模型
    trainer = load_model(
        model_path=model_path,
        n_agents=env_config['n_houses'],
        obs_dim=5,
        action_dim=1
    )
    
    # 评估MADDPG
    maddpg_results = evaluate_model(env, trainer, n_episodes)
    
    # 对比基线
    comparison = compare_with_baselines(env, trainer, n_episodes)
    
    # 保存结果
    results = {
        'maddpg_results': maddpg_results,
        'comparison': comparison,
        'env_config': env_config
    }
    
    with open(os.path.join(eval_dir, 'evaluation_results.json'), 'w') as f:
        json.dump(results, f, indent=4)
    
    # 绘制对比图
    fig, ax = plt.subplots(figsize=(10, 6))
    
    strategies = list(comparison.keys())
    rewards = list(comparison.values())
    
    x = np.arange(len(strategies))
    colors = ['green' if s == 'MADDPG' else 'lightblue' for s in strategies]
    
    bars = ax.bar(x, rewards, color=colors, edgecolor='black', alpha=0.7)
    
    for bar, reward in zip(bars, rewards):
        height = bar.get_height()
        ax.annotate(f'{reward:.2f}',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3),
                   textcoords="offset points",
                   ha='center', va='bottom')
    
    ax.set_xlabel('策略')
    ax.set_ylabel('平均奖励')
    ax.set_title('策略性能对比')
    ax.set_xticks(x)
    ax.set_xticklabels(strategies, rotation=15)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(eval_dir, 'strategy_comparison.png'), dpi=150)
    plt.close()
    
    print(f"\n评估完成，结果保存在: {eval_dir}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='评估MADDPG模型')
    parser.add_argument('--model_path', type=str, default='./results/latest.pt', help='模型路径')
    parser.add_argument('--n_houses', type=int, default=10, help='用户数量')
    parser.add_argument('--n_episodes', type=int, default=10, help='评估回合数')
    parser.add_argument('--save_dir', type=str, default='./evaluation_results', help='保存目录')
    
    args = parser.parse_args()
    
    env_config = {
        'n_houses': args.n_houses,
        'time_steps': 24,
        'seed': 42
    }
    
    if os.path.exists(args.model_path):
        results = run_evaluation(
            model_path=args.model_path,
            env_config=env_config,
            n_episodes=args.n_episodes,
            save_dir=args.save_dir
        )
    else:
        print(f"模型文件不存在: {args.model_path}")
        print("请先训练模型或提供正确的模型路径")
