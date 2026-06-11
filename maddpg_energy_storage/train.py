"""
MADDPG共享储能系统训练主程序

实现论文中的场景：
- 分布式资源池的接入拥挤效应
- 纳什谈判解失效
- 公地悲剧2.0问题

训练目标：
- 最大化个体收益（峰谷套利）
- 最小化系统电压越限和线路过载
- 实现协调控制，避免公地悲剧
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import os
import json
from datetime import datetime
from typing import Dict

from environment import PowerGridEnvironment, TragedyOfCommonsEnv
from maddpg import MADDPGTrainer, device


def parse_args():
    """解析命令行参数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='MADDPG共享储能系统训练')
    
    # 环境参数
    parser.add_argument('--n_houses', type=int, default=10, help='用户数量')
    parser.add_argument('--time_steps', type=int, default=24, help='每日时间步数')
    parser.add_argument('--scenario', type=str, default='congestion', 
                       choices=['congestion', 'fairness', 'stability', 'combined'],
                       help='公地悲剧场景')
    
    # 训练参数
    parser.add_argument('--n_episodes', type=int, default=500, help='训练回合数')
    parser.add_argument('--max_steps', type=int, default=24, help='每回合最大步数')
    parser.add_argument('--batch_size', type=int, default=256, help='批次大小')
    parser.add_argument('--buffer_capacity', type=int, default=100000, help='回放池容量')
    parser.add_argument('--update_interval', type=int, default=100, help='更新间隔')
    
    # 算法参数
    parser.add_argument('--actor_lr', type=float, default=1e-4, help='Actor学习率')
    parser.add_argument('--critic_lr', type=float, default=1e-3, help='Critic学习率')
    parser.add_argument('--gamma', type=float, default=0.95, help='折扣因子')
    parser.add_argument('--tau', type=float, default=0.01, help='软更新参数')
    
    # 其他
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--save_dir', type=str, default='./results', help='保存目录')
    parser.add_argument('--eval_interval', type=int, default=10, help='评估间隔')
    parser.add_argument('--save_interval', type=int, default=500, help='保存间隔')
    
    return parser.parse_args()


def set_seed(seed: int):
    """设置随机种子"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def train(args):
    """
    训练MADDPG
    
    Args:
        args: 命令行参数
    """
    # 设置随机种子
    set_seed(args.seed)
    
    # 创建保存目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_dir = os.path.join(args.save_dir, f'{args.scenario}_{timestamp}')
    os.makedirs(save_dir, exist_ok=True)
    
    # 保存配置
    config = vars(args)
    config['device'] = str(device)
    with open(os.path.join(save_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=4)
    
    print("=" * 60)
    print("MADDPG共享储能系统训练")
    print("=" * 60)
    print(f"场景: {args.scenario}")
    print(f"用户数量: {args.n_houses}")
    print(f"训练回合数: {args.n_episodes}")
    print(f"保存目录: {save_dir}")
    print("=" * 60)
    
    # 创建环境
    if args.scenario == 'combined':
        env = TragedyOfCommonsEnv(
            n_houses=args.n_houses,
            scenario=args.scenario,
            time_steps=args.time_steps,
            seed=args.seed
        )
    else:
        env = PowerGridEnvironment(
            n_houses=args.n_houses,
            time_steps=args.time_steps,
            seed=args.seed
        )
    
    # 获取观测和动作维度
    obs_dim = 5  # [时间, 负荷, 光伏, SOC, 距离因子]
    action_dim = 1  # 储能动作（充放电）
    
    # 创建训练器
    trainer = MADDPGTrainer(
        n_agents=args.n_houses,
        obs_dim=obs_dim,
        action_dim=action_dim,
        buffer_capacity=args.buffer_capacity,
        batch_size=args.batch_size,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        gamma=args.gamma,
        tau=args.tau,
        update_interval=args.update_interval,
        save_dir=save_dir
    )
    
    # 训练
    history = trainer.train(
        env=env,
        n_episodes=args.n_episodes,
        max_steps_per_episode=args.max_steps,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval
    )
    
    # 保存训练历史
    with open(os.path.join(save_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=4)
    
    # 绘制训练曲线
    plot_training_curves(history, save_dir)
    
    print(f"\n训练完成! 结果保存在: {save_dir}")
    
    return trainer, history, env


def plot_training_curves(history: Dict, save_dir: str):
    """绘制训练曲线"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 回合奖励
    ax1 = axes[0, 0]
    rewards = history['episode_rewards']
    ax1.plot(rewards, alpha=0.3)
    if len(rewards) > 10:
        ax1.plot(np.convolve(rewards, np.ones(10)/10, mode='valid'), 'r-', linewidth=2)
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Total Reward')
    ax1.set_title('Episode Rewards')
    ax1.grid(True)
    
    # 回合长度
    ax2 = axes[0, 1]
    lengths = history['episode_lengths']
    ax2.plot(lengths)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Steps')
    ax2.set_title('Episode Length')
    ax2.grid(True)
    
    # Actor损失
    ax3 = axes[1, 0]
    if history['actor_losses']:
        ax3.plot(history['actor_losses'])
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Loss')
    ax3.set_title('Actor Loss')
    ax3.grid(True)
    
    # 违规次数
    ax4 = axes[1, 1]
    violations = history['violations']
    ax4.plot(violations, alpha=0.3)
    if len(violations) > 10:
        ax4.plot(np.convolve(violations, np.ones(10)/10, mode='valid'), 'r-', linewidth=2)
    ax4.set_xlabel('Episode')
    ax4.set_ylabel('Violations')
    ax4.set_title('System Violations (Voltage/Overload)')
    ax4.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=150)
    plt.close()
    
    print(f"训练曲线已保存到: {os.path.join(save_dir, 'training_curves.png')}")


def evaluate(trainer: MADDPGTrainer, env: PowerGridEnvironment, n_episodes: int = 10):
    """
    评估训练好的模型
    
    Args:
        trainer: 训练器
        env: 环境
        n_episodes: 评估回合数
    """
    print("\n" + "=" * 60)
    print("开始评估...")
    print("=" * 60)
    
    eval_rewards = []
    eval_violations = []
    eval_overloads = []
    
    for episode in range(n_episodes):
        obs = env.reset()
        episode_reward = 0
        violations = 0
        overloads = 0
        
        for step in range(env.time_steps):
            # 选择动作（不使用噪声）
            actions = []
            for i, agent in enumerate(trainer.agents):
                action = agent.select_action(obs[i], noise_weight=0.0)
                actions.append(action)
            actions = np.array(actions)
            
            # 执行
            next_obs, rewards, done, info = env.step(actions)
            
            episode_reward += np.sum(rewards)
            violations += info.get('voltage_violations', 0)
            overloads += info.get('line_overloads', 0)
            
            obs = next_obs
            if done:
                break
                
        eval_rewards.append(episode_reward)
        eval_violations.append(violations)
        eval_overloads.append(overloads)
        
        print(f"Episode {episode + 1}: Reward={episode_reward:.2f}, "
              f"Violations={violations}, Overloads={overloads}")
    
    print("\n评估统计:")
    print(f"平均奖励: {np.mean(eval_rewards):.2f} ± {np.std(eval_rewards):.2f}")
    print(f"平均违规: {np.mean(eval_violations):.2f} ± {np.std(eval_violations):.2f}")
    print(f"平均过载: {np.mean(eval_overloads):.2f} ± {np.std(eval_overloads):.2f}")
    
    return {
        'rewards': eval_rewards,
        'violations': eval_violations,
        'overloads': eval_overloads
    }


def compare_with_baselines(env: PowerGridEnvironment, n_days: int = 7):
    """
    与基线策略对比
    
    基线策略:
    1. 随机策略
    2. 贪婪策略（始终充电或放电）
    3. 固定SOC策略
    """
    print("\n" + "=" * 60)
    print("与基线策略对比")
    print("=" * 60)
    
    results = {}
    
    # 1. 随机策略
    print("\n1. 随机策略...")
    random_rewards = []
    for _ in range(n_days):
        obs = env.reset()
        total_reward = 0
        for _ in range(env.time_steps):
            actions = np.random.uniform(-1, 1, env.n_houses)
            obs, rewards, done, _ = env.step(actions)
            total_reward += np.sum(rewards)
        random_rewards.append(total_reward)
    results['random'] = np.mean(random_rewards)
    print(f"   平均奖励: {results['random']:.2f}")
    
    # 2. 贪婪策略（午间充电，晚间放电）
    print("\n2. 贪婪策略...")
    greedy_rewards = []
    for _ in range(n_days):
        obs = env.reset()
        total_reward = 0
        for t in range(env.time_steps):
            # 根据时间决定动作
            if 10 <= t <= 14:  # 午间充电
                actions = -0.5 * np.ones(env.n_houses)
            elif 18 <= t <= 21:  # 晚间放电
                actions = 0.5 * np.ones(env.n_houses)
            else:
                actions = np.zeros(env.n_houses)
            obs, rewards, done, _ = env.step(actions)
            total_reward += np.sum(rewards)
        greedy_rewards.append(total_reward)
    results['greedy'] = np.mean(greedy_rewards)
    print(f"   平均奖励: {results['greedy']:.2f}")
    
    # 3. 固定SOC策略（保持50%）
    print("\n3. 固定SOC策略...")
    fixed_soc_rewards = []
    for _ in range(n_days):
        obs = env.reset()
        total_reward = 0
        for _ in range(env.time_steps):
            # 根据当前SOC决定动作
            soc_error = 0.5 - env.soc_states  # 正值需要充电，负值需要放电
            actions = np.clip(soc_error, -1, 1)
            obs, rewards, done, _ = env.step(actions)
            total_reward += np.sum(rewards)
        fixed_soc_rewards.append(total_reward)
    results['fixed_soc'] = np.mean(fixed_soc_rewards)
    print(f"   平均奖励: {results['fixed_soc']:.2f}")
    
    return results


if __name__ == "__main__":
    args = parse_args()
    trainer, history, env = train(args)
    
    # 评估
    eval_results = evaluate(trainer, env)
    
    # 基线对比
    baseline_results = compare_with_baselines(env)
    
    print("\n" + "=" * 60)
    print("对比结果")
    print("=" * 60)
    print(f"MADDPG策略平均奖励: {np.mean(eval_results['rewards']):.2f}")
    for name, reward in baseline_results.items():
        print(f"{name}策略平均奖励: {reward:.2f}")
