"""
公地悲剧2.0对比展示脚本

功能：
1. 展示无训练时各用户自私用电导致拥塞的情况
2. 展示经过MADDPG训练后各用户协调用电解决拥塞的情况
3. 生成对比报告和可视化图表
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import os
import json
from datetime import datetime

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 设置默认字体
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号

from data_loader import RealDataEnvironment
from maddpg import MADDPGTrainer, device


class SelfishAgent:
    """
    自私智能体 - 只考虑自身利益，不考虑系统拥塞
    
    策略：
    - 高电价时：尽可能放电（向电网售电）
    - 低电价时：尽可能充电（从电网购电）
    - 完全不考虑其他用户的行为
    """
    
    def __init__(self, agent_id: int, max_power: float):
        self.agent_id = agent_id
        self.max_power = max_power  # 最大充放电功率
        
    def select_action(self, obs: np.ndarray, **kwargs) -> float:
        """
        自私策略：只根据当前电价决定充放电
        
        Args:
            obs: 观测向量，包含电价信息
            
        Returns:
            action: 充放电动作 [-max_power, max_power]
        """
        # 假设观测中包含电价信息（第5个元素，索引为4）
        price = obs[4] * 100.0  # 反归一化回 $/MWh
        
        # 高电价时放电（售电赚钱）
        if price > 60:  # 高电价阈值
            return self.max_power  # 最大放电
        # 低电价时充电（低价购电）
        elif price < 40:  # 低电价阈值
            return -self.max_power  # 最大充电
        # 中等电价时维持
        else:
            return 0.0


def run_simulation(env, agents, use_noise=False, noise_weight=0.0):
    """
    运行一次模拟
    
    Args:
        env: 环境
        agents: 智能体列表
        use_noise: 是否使用噪声
        noise_weight: 噪声权重
        
    Returns:
        results: 模拟结果字典
    """
    obs = env.reset()
    done = False
    step = 0
    
    results = {
        'timesteps': [],
        'total_power': [],
        'individual_powers': [],
        'rewards': [],
        'soc_states': [],
        'violations': [],
        'congestion_events': 0,
        'total_reward': 0.0
    }
    
    while not done and step < env.time_steps:
        # 获取当前电价（用于自私策略展示）
        current_lmp = env.lmp[env.current_time]
        
        # 收集所有智能体的动作
        actions = []
        for i, agent in enumerate(agents):
            if hasattr(agent, 'select_action'):
                action = agent.select_action(obs[i], noise_weight=noise_weight)
            else:
                action = agent(obs[i])
            actions.append(action)
        actions = np.array(actions)
        
        # 执行动作
        next_obs, rewards, done, info = env.step(actions)
        
        # 记录数据
        results['timesteps'].append(step)
        results['total_power'].append(np.sum(obs[:, 1]))  # 总负荷
        results['individual_powers'].append(obs[:, 1].copy())
        results['rewards'].append(np.sum(rewards))
        results['soc_states'].append(env.soc_states.copy())
        results['violations'].append(info.get('line_overloads', 0))
        
        if info.get('line_overloads', 0) > 0:
            results['congestion_events'] += 1
        
        results['total_reward'] += np.sum(rewards)
        
        obs = next_obs
        step += 1
    
    return results


def plot_comparison(selfish_results, trained_results, save_dir='./results_comparison'):
    """
    绘制对比图表
    
    Args:
        selfish_results: 自私策略结果
        trained_results: 训练后策略结果
        save_dir: 保存目录
    """
    os.makedirs(save_dir, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. 总功率对比
    axes[0, 0].plot(selfish_results['timesteps'], selfish_results['total_power'], 
                    label='自私策略', color='red', alpha=0.7)
    axes[0, 0].plot(trained_results['timesteps'], trained_results['total_power'], 
                    label='MADDPG训练后', color='blue', alpha=0.7)
    axes[0, 0].axhline(y=30.0, color='black', linestyle='--', label='线路容量(30kW)')
    axes[0, 0].set_title('总功率对比')
    axes[0, 0].set_xlabel('时间步(15分钟)')
    axes[0, 0].set_ylabel('总功率(kW)')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # 2. 奖励对比
    axes[0, 1].plot(selfish_results['timesteps'], selfish_results['rewards'], 
                    label='自私策略', color='red', alpha=0.7)
    axes[0, 1].plot(trained_results['timesteps'], trained_results['rewards'], 
                    label='MADDPG训练后', color='blue', alpha=0.7)
    axes[0, 1].set_title('每步奖励对比')
    axes[0, 1].set_xlabel('时间步(15分钟)')
    axes[0, 1].set_ylabel('奖励')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # 3. 拥塞事件对比
    axes[1, 0].plot(selfish_results['timesteps'], selfish_results['violations'], 
                    label='自私策略', color='red', alpha=0.7)
    axes[1, 0].plot(trained_results['timesteps'], trained_results['violations'], 
                    label='MADDPG训练后', color='blue', alpha=0.7)
    axes[1, 0].set_title('拥塞事件对比')
    axes[1, 0].set_xlabel('时间步(15分钟)')
    axes[1, 0].set_ylabel('拥塞次数')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # 4. 平均SOC对比
    selfish_soc = np.mean(np.array(selfish_results['soc_states']), axis=1)
    trained_soc = np.mean(np.array(trained_results['soc_states']), axis=1)
    axes[1, 1].plot(selfish_results['timesteps'], selfish_soc, 
                    label='自私策略', color='red', alpha=0.7)
    axes[1, 1].plot(trained_results['timesteps'], trained_soc, 
                    label='MADDPG训练后', color='blue', alpha=0.7)
    axes[1, 1].axhline(y=0.5, color='black', linestyle='--', label='目标SOC')
    axes[1, 1].set_title('平均SOC对比')
    axes[1, 1].set_xlabel('时间步(15分钟)')
    axes[1, 1].set_ylabel('SOC')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/comparison_plot.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"对比图表已保存到: {save_dir}/comparison_plot.png")


def generate_report(selfish_results, trained_results, save_dir='./results_comparison'):
    """
    生成对比报告
    
    Args:
        selfish_results: 自私策略结果
        trained_results: 训练后策略结果
        save_dir: 保存目录
    """
    report = {
        'timestamp': datetime.now().isoformat(),
        'selfish_strategy': {
            'total_reward': selfish_results['total_reward'],
            'congestion_events': selfish_results['congestion_events'],
            'avg_power': np.mean(selfish_results['total_power']),
            'max_power': np.max(selfish_results['total_power']),
            'min_power': np.min(selfish_results['total_power'])
        },
        'trained_strategy': {
            'total_reward': trained_results['total_reward'],
            'congestion_events': trained_results['congestion_events'],
            'avg_power': np.mean(trained_results['total_power']),
            'max_power': np.max(trained_results['total_power']),
            'min_power': np.min(trained_results['total_power'])
        },
        'improvement': {
            'reward_improvement': (trained_results['total_reward'] - selfish_results['total_reward']) / abs(selfish_results['total_reward']) * 100,
            'congestion_reduction': (selfish_results['congestion_events'] - trained_results['congestion_events']) / max(selfish_results['congestion_events'], 1) * 100
        }
    }
    
    os.makedirs(save_dir, exist_ok=True)
    
    # 保存JSON报告
    with open(f'{save_dir}/comparison_report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    # 打印报告
    print("="*60)
    print("          公地悲剧2.0对比报告")
    print("="*60)
    print()
    print("【自私策略（无训练）】")
    print(f"  总奖励: {selfish_results['total_reward']:.2f}")
    print(f"  拥塞事件: {selfish_results['congestion_events']} 次")
    print(f"  平均功率: {np.mean(selfish_results['total_power']):.2f} kW")
    print(f"  最大功率: {np.max(selfish_results['total_power']):.2f} kW")
    print()
    print("【MADDPG训练后策略】")
    print(f"  总奖励: {trained_results['total_reward']:.2f}")
    print(f"  拥塞事件: {trained_results['congestion_events']} 次")
    print(f"  平均功率: {np.mean(trained_results['total_power']):.2f} kW")
    print(f"  最大功率: {np.max(trained_results['total_power']):.2f} kW")
    print()
    print("【改进效果】")
    print(f"  奖励提升: {report['improvement']['reward_improvement']:.2f}%")
    print(f"  拥塞减少: {report['improvement']['congestion_reduction']:.2f}%")
    print()
    print("="*60)
    
    return report


def main():
    """主函数"""
    # 参数设置
    n_houses = 15
    load_scale = 3.0
    model_path = './results_real/training_20260604_105707/maddpg_episode_500.pt'
    
    # 创建环境
    env = RealDataEnvironment(
        data_dir='./raw',
        n_houses=n_houses,
        load_scale=load_scale,
        pv_scale=1.5,
        use_real_topology=False
    )
    
    # 1. 创建自私智能体
    selfish_agents = []
    for i in range(n_houses):
        max_power = env.storage_power[i]
        agent = SelfishAgent(agent_id=i, max_power=max_power)
        selfish_agents.append(agent)
    
    # 2. 创建训练后的智能体（加载模型）
    # RealDataEnvironment 的观测维度为6，动作维度为1
    obs_dim = 6  # 时间、负荷、光伏、SOC、电价、温度
    action_dim = 1  # 充放电功率
    
    trained_trainer = MADDPGTrainer(
        n_agents=n_houses,
        obs_dim=obs_dim,
        action_dim=action_dim
    )
    
    try:
        trained_trainer.load_all(model_path)
        print(f"成功加载模型: {model_path}")
    except Exception as e:
        print(f"加载模型失败: {e}")
        print("使用随机初始化的智能体进行对比")
    
    trained_agents = trained_trainer.agents
    
    # 3. 运行模拟
    print("\n运行自私策略模拟...")
    selfish_results = run_simulation(env, selfish_agents)
    
    print("运行训练后策略模拟...")
    trained_results = run_simulation(env, trained_agents, use_noise=False)
    
    # 4. 生成对比图表和报告
    save_dir = f'./results_comparison/comparison_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    plot_comparison(selfish_results, trained_results, save_dir)
    generate_report(selfish_results, trained_results, save_dir)
    
    print(f"\n对比结果已保存到: {save_dir}")


if __name__ == '__main__':
    main()