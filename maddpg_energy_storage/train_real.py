"""
使用真实数据的MADDPG训练脚本

数据集：
1. Pecan Street - 家庭用户真实负荷和光伏数据
2. PJM - 电力市场节点边际电价
3. IEEE 33 Bus - 配电网拓扑

训练目标：
- 学习最优的储能充放电策略
- 实现峰谷套利收益最大化
- 避免电压越限和线路过载
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import os
import json
from datetime import datetime
from typing import Dict

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 设置默认字体
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号

from data_loader import RealDataEnvironment, PecanStreetLoader, PJMPriceLoader
from maddpg import MADDPGTrainer, device


def parse_args():
    """解析命令行参数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='MADDPG共享储能系统训练（真实数据）')
    
    # 环境参数
    parser.add_argument('--n_houses', type=int, default=10, help='用户数量（建议10-15）')
    parser.add_argument('--time_steps', type=int, default=96, help='每日时间步数(96=24h*4)')
    parser.add_argument('--use_real_topology', action='store_true', help='使用IEEE 33节点拓扑')
    parser.add_argument('--load_scale', type=float, default=3.0, help='负荷缩放因子（推荐2.5-3.5）')
    parser.add_argument('--pv_scale', type=float, default=1.2, help='光伏缩放因子')
    
    # 训练参数（优化：增加批次大小，减少更新频率以稳定训练）
    parser.add_argument('--n_episodes', type=int, default=1000, help='训练回合数')
    parser.add_argument('--batch_size', type=int, default=256, help='批次大小（增加到256提高稳定性）')
    parser.add_argument('--buffer_capacity', type=int, default=100000, help='回放池容量（增加到100000）')
    parser.add_argument('--update_interval', type=int, default=100, help='更新间隔（增加到100，减少更新频率）')
    
    # 算法参数（优化：进一步降低学习率，防止策略退化）
    parser.add_argument('--actor_lr', type=float, default=2e-5, help='Actor学习率（降低到2e-5防止震荡）')
    parser.add_argument('--critic_lr', type=float, default=5e-4, help='Critic学习率（降低到5e-4）')
    parser.add_argument('--gamma', type=float, default=0.95, help='折扣因子（适当降低，平衡短期和长期奖励）')
    parser.add_argument('--tau', type=float, default=0.01, help='软更新参数（适当提高）')
    
    # 探索策略参数（优化：更慢的噪声衰减，保持更长时间探索）
    parser.add_argument('--noise_scale', type=float, default=0.2, help='初始噪声缩放（适当提高）')
    parser.add_argument('--noise_decay', type=float, default=0.999, help='噪声衰减率（降低到0.999，更慢衰减）')
    parser.add_argument('--min_noise', type=float, default=0.05, help='最小噪声（提高到0.05，保持持续探索）')
    
    # 集中式协调器参数
    parser.add_argument('--use_coordinator', action='store_true', help='启用集中式协调器')
    parser.add_argument('--coordinator_weight', type=float, default=0.3, help='协调器权重')
    
    # 其他
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--data_dir', type=str, default='./raw', help='数据目录')
    parser.add_argument('--save_dir', type=str, default='./results_real', help='保存目录')
    parser.add_argument('--eval_interval', type=int, default=20, help='评估间隔（增加到20）')
    parser.add_argument('--save_interval', type=int, default=500, help='保存间隔')
    
    return parser.parse_args()


def set_seed(seed: int):
    """设置随机种子"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def visualize_real_data(data_dir: str, save_dir: str):
    """
    可视化真实数据
    
    Args:
        data_dir: 数据目录
        save_dir: 保存目录
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 设置中文字体 - 尝试多种常见中文字体
    import matplotlib.font_manager as fm
    font_list = ['SimHei', 'SimSun', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'DejaVu Sans']
    available_fonts = [f.name for f in fm.fontManager.ttflist]
    
    # 选择第一个可用的中文字体
    selected_font = 'DejaVu Sans'
    for font in font_list:
        if font in available_fonts:
            selected_font = font
            break
    
    plt.rcParams['font.sans-serif'] = [selected_font, 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 加载数据
    pecan = PecanStreetLoader(data_dir)
    pjm = PJMPriceLoader(data_dir)
    
    load_data = pecan.load()
    price_data = pjm.load()
    
    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. 家庭负荷分布
    ax1 = axes[0, 0]
    for i, household in enumerate(load_data['households'][:3]):
        ax1.plot(load_data['load_profile'][i, :96], label=household, alpha=0.7)
    ax1.set_xlabel('时间步 (15分钟间隔)')
    ax1.set_ylabel('功率 (kW)')
    ax1.set_title('家庭用户日负荷曲线')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 光伏出力分布
    ax2 = axes[0, 1]
    for i, household in enumerate(load_data['households'][:3]):
        ax2.plot(load_data['pv_profile'][i, :96], label=household, alpha=0.7)
    ax2.set_xlabel('时间步 (15分钟间隔)')
    ax2.set_ylabel('功率 (kW)')
    ax2.set_title('家庭用户日光伏出力曲线')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. PJM电价曲线
    ax3 = axes[1, 0]
    ax3.plot(price_data['lmp_profile'][:96], label='LMP', linewidth=2)
    ax3.fill_between(range(96), 
                     price_data['lmp_profile'][:96] - price_data['congestion_profile'][:96],
                     price_data['lmp_profile'][:96] + price_data['congestion_profile'][:96],
                     alpha=0.3, label='拥塞分量')
    ax3.set_xlabel('时间步 (15分钟间隔)')
    ax3.set_ylabel('价格 ($/MWh)')
    ax3.set_title('PJM节点边际电价')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. 综合分析：净负荷与电价关系
    ax4 = axes[1, 1]
    total_load = np.sum(load_data['load_profile'][:3], axis=0)
    total_pv = np.sum(load_data['pv_profile'][:3], axis=0)
    net_load = total_load - total_pv
    
    ax4_twin = ax4.twinx()
    ax4.bar(range(96), net_load[:96], alpha=0.5, label='净负荷', color='blue')
    ax4_twin.plot(price_data['lmp_profile'][:96], 'r-', linewidth=2, label='LMP')
    
    ax4.set_xlabel('时间步 (15分钟间隔)')
    ax4.set_ylabel('净负荷 (kW)', color='blue')
    ax4_twin.set_ylabel('电价 ($/MWh)', color='red')
    ax4.set_title('净负荷与电价关系')
    ax4.legend(loc='upper left')
    ax4_twin.legend(loc='upper right')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'real_data_analysis.png'), dpi=150)
    plt.close()
    
    print(f"真实数据可视化已保存到: {os.path.join(save_dir, 'real_data_analysis.png')}")


def train(args):
    """
    使用真实数据训练MADDPG
    
    Args:
        args: 命令行参数
    """
    # 设置随机种子
    set_seed(args.seed)
    
    # 创建保存目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_dir = os.path.join(args.save_dir, f'training_{timestamp}')
    os.makedirs(save_dir, exist_ok=True)
    
    # 保存配置
    config = vars(args)
    config['device'] = str(device)
    with open(os.path.join(save_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=4)
    
    print("=" * 60)
    print("MADDPG共享储能系统训练（真实数据）")
    print("=" * 60)
    print(f"数据目录: {args.data_dir}")
    print(f"用户数量: {args.n_houses}")
    print(f"时间步数: {args.time_steps}")
    print(f"负荷缩放: {args.load_scale}")
    print(f"光伏缩放: {args.pv_scale}")
    print(f"使用真实拓扑: {args.use_real_topology}")
    print(f"训练回合数: {args.n_episodes}")
    print(f"保存目录: {save_dir}")
    print("=" * 60)
    
    # 可视化真实数据
    print("\n可视化真实数据...")
    visualize_real_data(args.data_dir, save_dir)
    
    # 创建环境
    env = RealDataEnvironment(
        data_dir=args.data_dir,
        n_houses=args.n_houses,
        time_steps=args.time_steps,
        use_real_topology=args.use_real_topology,
        seed=args.seed,
        load_scale=args.load_scale,
        pv_scale=args.pv_scale
    )
    
    # 获取观测维度
    obs_dim = 6  # [时间, 负荷, 光伏, SOC, 电价, 温度]
    action_dim = 1  # 储能动作
    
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
        save_dir=save_dir,
        noise_scale=args.noise_scale,
        noise_decay=args.noise_decay,
        min_noise=args.min_noise
    )
    
    # 训练
    print("\n开始训练...")
    history = trainer.train(
        env=env,
        n_episodes=args.n_episodes,
        max_steps_per_episode=args.time_steps,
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
    # 设置中文字体 - 尝试多种常见中文字体
    import matplotlib.font_manager as fm
    font_list = ['SimHei', 'SimSun', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'DejaVu Sans']
    available_fonts = [f.name for f in fm.fontManager.ttflist]
    
    # 选择第一个可用的中文字体
    selected_font = 'DejaVu Sans'
    for font in font_list:
        if font in available_fonts:
            selected_font = font
            break
    
    plt.rcParams['font.sans-serif'] = [selected_font, 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 回合奖励
    ax1 = axes[0, 0]
    rewards = history['episode_rewards']
    ax1.plot(rewards, alpha=0.3)
    if len(rewards) > 10:
        window = 10
        ma = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax1.plot(np.arange(len(ma)) + window//2, ma, 'r-', linewidth=2, label=f'{window}-episode MA')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Total Reward')
    ax1.set_title('Episode Rewards')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 回合长度
    ax2 = axes[0, 1]
    lengths = history['episode_lengths']
    ax2.plot(lengths)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Steps')
    ax2.set_title('Episode Length')
    ax2.grid(True, alpha=0.3)
    
    # Actor损失
    ax3 = axes[1, 0]
    if history.get('actor_losses') and len(history['actor_losses']) > 0:
        ax3.plot(history['actor_losses'], alpha=0.5)
        # 添加移动平均线
        if len(history['actor_losses']) > 10:
            window = 10
            ma = np.convolve(history['actor_losses'], np.ones(window)/window, mode='valid')
            ax3.plot(np.arange(len(ma)) + window//2, ma, 'r-', linewidth=2, label='10-episode MA')
        ax3.set_xlim(0, len(history['actor_losses']))  # 修复X轴范围
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Loss')
    ax3.set_title('Actor Loss')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # 违规次数
    ax4 = axes[1, 1]
    violations = history['violations']
    ax4.plot(violations, alpha=0.3)
    if len(violations) > 10:
        window = 10
        ma = np.convolve(violations, np.ones(window)/window, mode='valid')
        ax4.plot(np.arange(len(ma)) + window//2, ma, 'r-', linewidth=2)
    ax4.set_xlabel('Episode')
    ax4.set_ylabel('Violations')
    ax4.set_title('System Violations')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=150)
    plt.close()
    
    print(f"训练曲线已保存到: {os.path.join(save_dir, 'training_curves.png')}")


def evaluate(trainer: MADDPGTrainer, env: RealDataEnvironment, n_episodes: int = 10):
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
    
    for episode in range(n_episodes):
        obs = env.reset()
        episode_reward = 0
        violations = 0
        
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
            
            obs = next_obs
            if done:
                break
                
        eval_rewards.append(episode_reward)
        eval_violations.append(violations)
        
        print(f"Episode {episode + 1}: Reward={episode_reward:.2f}, Violations={violations}")
    
    print("\n评估统计:")
    print(f"平均奖励: {np.mean(eval_rewards):.2f} ± {np.std(eval_rewards):.2f}")
    print(f"平均违规: {np.mean(eval_violations):.2f} ± {np.std(eval_violations):.2f}")
    
    return {
        'rewards': eval_rewards,
        'violations': eval_violations
    }


def compare_with_baselines(env: RealDataEnvironment, n_days: int = 7) -> Dict:
    """
    与基线策略对比
    
    基线策略:
    1. 随机策略
    2. 贪婪策略（低价充电，高价放电）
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
    results['Random'] = np.mean(random_rewards)
    print(f"   平均奖励: {results['Random']:.2f}")
    
    # 2. 贪婪策略（基于PJM电价）
    print("\n2. 贪婪策略（基于电价）...")
    greedy_rewards = []
    for _ in range(n_days):
        obs = env.reset()
        total_reward = 0
        for step in range(env.time_steps):
            # 获取当前电价
            current_lmp = env.lmp[env.current_time]
            
            # 高于平均价放电，低于平均价充电
            avg_lmp = np.mean(env.lmp)
            if current_lmp > avg_lmp:
                actions = 0.5 * np.ones(env.n_houses)  # 放电
            else:
                actions = -0.5 * np.ones(env.n_houses)  # 充电
                
            obs, rewards, done, _ = env.step(actions)
            total_reward += np.sum(rewards)
        greedy_rewards.append(total_reward)
    results['Greedy'] = np.mean(greedy_rewards)
    print(f"   平均奖励: {results['Greedy']:.2f}")
    
    # 3. 固定SOC策略
    print("\n3. 固定SOC策略...")
    fixed_soc_rewards = []
    for _ in range(n_days):
        obs = env.reset()
        total_reward = 0
        for _ in range(env.time_steps):
            soc_error = 0.5 - env.soc_states
            actions = np.clip(soc_error, -1, 1)
            obs, rewards, done, _ = env.step(actions)
            total_reward += np.sum(rewards)
        fixed_soc_rewards.append(total_reward)
    results['Fixed_SOC'] = np.mean(fixed_soc_rewards)
    print(f"   平均奖励: {results['Fixed_SOC']:.2f}")
    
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
