"""
可视化与分析模块

功能：
1. 电网状态可视化
2. 智能体行为分析
3. 公地悲剧指标监控
4. 训练结果分析
5. 对比实验可视化
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import os
from typing import Dict, List, Tuple, Optional
import json

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class GridVisualizer:
    """电网状态可视化"""
    
    def __init__(self, env, save_dir: str = './visualizations'):
        """
        初始化可视化器
        
        Args:
            env: 电网环境
            save_dir: 保存目录
        """
        self.env = env
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
    def plot_voltage_profile(self, voltages: np.ndarray, save_name: str = 'voltage_profile.png'):
        """
        绘制电压分布
        
        Args:
            voltages: 电压数组
            save_name: 保存文件名
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        x = np.arange(len(voltages))
        colors = ['green' if self.env.V_lower <= v <= self.env.V_upper else 'red' 
                  for v in voltages]
        
        ax.bar(x, voltages, color=colors, alpha=0.7, edgecolor='black')
        ax.axhline(y=self.env.V_upper, color='r', linestyle='--', linewidth=2, label='上限 (1.07 pu)')
        ax.axhline(y=self.env.V_lower, color='r', linestyle='--', linewidth=2, label='下限 (0.93 pu)')
        ax.axhline(y=1.0, color='gray', linestyle='-', linewidth=1, alpha=0.5)
        
        ax.set_xlabel('用户编号')
        ax.set_ylabel('电压 (pu)')
        ax.set_title(f'电压分布 (t={self.env.current_time}h)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=150)
        plt.close()
        
    def plot_daily_curves(self, save_name: str = 'daily_curves.png'):
        """
        绘制典型日曲线
        
        包括：负荷曲线、光伏曲线、净负荷曲线
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        hours = np.arange(24)
        
        # 负荷曲线
        ax1 = axes[0, 0]
        total_load = np.array([
            np.sum(self.env.house_load_ratings * self.env.load_profile[t]) 
            for t in range(24)
        ]) / 1000
        ax1.fill_between(hours, total_load, alpha=0.3, color='blue')
        ax1.plot(hours, total_load, 'b-', linewidth=2, label='总负荷')
        ax1.set_xlabel('时间 (h)')
        ax1.set_ylabel('功率 (kW)')
        ax1.set_title('日负荷曲线')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # 光伏曲线
        ax2 = axes[0, 1]
        total_pv = np.array([
            np.sum(self.env.house_pv_ratings * self.env.pv_profile[t]) 
            for t in range(24)
        ]) / 1000
        ax2.fill_between(hours, total_pv, alpha=0.3, color='orange')
        ax2.plot(hours, total_pv, 'orange', linewidth=2, label='总光伏')
        ax2.set_xlabel('时间 (h)')
        ax2.set_ylabel('功率 (kW)')
        ax2.set_title('日光伏出力曲线')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # 净负荷曲线
        ax3 = axes[1, 0]
        net_load = total_load - total_pv
        colors = ['green' if x >= 0 else 'red' for x in net_load]
        ax3.bar(hours, net_load, color=colors, alpha=0.7)
        ax3.axhline(y=0, color='black', linewidth=1)
        ax3.set_xlabel('时间 (h)')
        ax3.set_ylabel('功率 (kW)')
        ax3.set_title('净负荷曲线（正=从电网取电，负=向电网送电）')
        ax3.grid(True, alpha=0.3)
        
        # 储能SOC曲线（示例）
        ax4 = axes[1, 1]
        for i in range(min(5, self.env.n_houses)):
            ax4.plot(hours, [0.5 + i * 0.1] * 24, '--', alpha=0.5, label=f'用户{i} SOC')
        ax4.set_xlabel('时间 (h)')
        ax4.set_ylabel('SOC')
        ax4.set_title('储能SOC分布（示例）')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=150)
        plt.close()
        
    def plot_power_flow(self, net_power: np.ndarray, save_name: str = 'power_flow.png'):
        """
        绘制功率流向示意图
        
        Args:
            net_power: 各用户净功率
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        n = len(net_power)
        x = np.arange(n)
        
        # 绘制变压器和用户
        ax.plot([-1, n], [0, 0], 'k-', linewidth=2)
        ax.plot([-1], [0], 'ks', markersize=15, label='变电站')
        
        for i, power in enumerate(net_power):
            color = 'green' if power < 0 else 'red'
            ax.plot([i], [0], 'o', markersize=10, color='blue')
            
            # 绘制功率箭头
            arrow_len = min(abs(power) / 1000, 2)
            if power > 0:  # 向电网送电
                ax.annotate('', xy=(i, arrow_len), xytext=(i, 0),
                           arrowprops=dict(arrowstyle='->', color='red', lw=2))
            else:  # 从电网取电
                ax.annotate('', xy=(i, -arrow_len), xytext=(i, 0),
                           arrowprops=dict(arrowstyle='->', color='green', lw=2))
        
        ax.set_xlim(-2, n + 1)
        ax.set_ylim(-3, 3)
        ax.set_xlabel('用户编号')
        ax.set_ylabel('功率流向')
        ax.set_title('配电网功率流向示意图')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=150)
        plt.close()


class TragedyAnalyzer:
    """公地悲剧分析器"""
    
    def __init__(self, save_dir: str = './analysis'):
        """
        初始化分析器
        
        Args:
            save_dir: 保存目录
        """
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.metrics_history = []
        
    def add_metrics(self, metrics: Dict):
        """添加指标记录"""
        self.metrics_history.append(metrics.copy())
        
    def plot_tragedy_metrics(self, save_name: str = 'tragedy_metrics.png'):
        """绘制公地悲剧指标"""
        if not self.metrics_history:
            print("没有指标数据")
            return
            
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        episodes = np.arange(len(self.metrics_history))
        
        # 效率损失
        ax1 = axes[0, 0]
        efficiency_loss = [m.get('efficiency_loss', 0) for m in self.metrics_history]
        ax1.plot(episodes, efficiency_loss, 'b-', linewidth=2)
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Efficiency Loss')
        ax1.set_title('效率损失')
        ax1.grid(True, alpha=0.3)
        
        # 公平性差距
        ax2 = axes[0, 1]
        fairness_gap = [m.get('fairness_gap', 0) for m in self.metrics_history]
        ax2.plot(episodes, fairness_gap, 'g-', linewidth=2)
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Fairness Gap')
        ax2.set_title('公平性差距')
        ax2.grid(True, alpha=0.3)
        
        # 稳定性指数
        ax3 = axes[1, 0]
        stability = [m.get('stability_index', 0) for m in self.metrics_history]
        ax3.plot(episodes, stability, 'r-', linewidth=2)
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Stability Index')
        ax3.set_title('系统稳定性指数')
        ax3.grid(True, alpha=0.3)
        
        # 协调失败次数
        ax4 = axes[1, 1]
        coord_failure = [m.get('coordination_failure', 0) for m in self.metrics_history]
        ax4.bar(episodes, coord_failure, alpha=0.7)
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Coordination Failures')
        ax4.set_title('协调失败次数')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=150)
        plt.close()
        
    def generate_report(self, save_name: str = 'tragedy_report.txt'):
        """生成公地悲剧分析报告"""
        if not self.metrics_history:
            return
            
        report = []
        report.append("=" * 60)
        report.append("公地悲剧2.0 分析报告")
        report.append("=" * 60)
        report.append("")
        
        # 计算统计
        efficiency_loss = [m.get('efficiency_loss', 0) for m in self.metrics_history]
        fairness_gap = [m.get('fairness_gap', 0) for m in self.metrics_history]
        stability = [m.get('stability_index', 0) for m in self.metrics_history]
        coord_failure = [m.get('coordination_failure', 0) for m in self.metrics_history]
        
        report.append("1. 效率损失统计")
        report.append(f"   - 最终效率损失: {efficiency_loss[-1]:.4f}")
        report.append(f"   - 平均效率损失: {np.mean(efficiency_loss):.4f}")
        report.append(f"   - 效率损失趋势: {'改善' if efficiency_loss[-1] < efficiency_loss[0] else '恶化'}")
        report.append("")
        
        report.append("2. 公平性差距统计")
        report.append(f"   - 最终公平性差距: {fairness_gap[-1]:.4f}")
        report.append(f"   - 平均公平性差距: {np.mean(fairness_gap):.4f}")
        report.append(f"   - 公平性趋势: {'改善' if fairness_gap[-1] < fairness_gap[0] else '恶化'}")
        report.append("")
        
        report.append("3. 系统稳定性统计")
        report.append(f"   - 最终稳定性指数: {stability[-1]:.4f}")
        report.append(f"   - 平均稳定性指数: {np.mean(stability):.4f}")
        report.append(f"   - 稳定性趋势: {'改善' if stability[-1] < stability[0] else '恶化'}")
        report.append("")
        
        report.append("4. 协调失败统计")
        report.append(f"   - 总协调失败次数: {sum(coord_failure)}")
        report.append(f"   - 平均每次Episode失败: {np.mean(coord_failure):.2f}")
        report.append("")
        
        # 公地悲剧判定
        report.append("5. 公地悲剧2.0 判定")
        if efficiency_loss[-1] > 0.5:
            report.append("   - 状态: 存在明显的效率损失公地悲剧")
        if fairness_gap[-1] > 0.3:
            report.append("   - 状态: 存在明显的公平性公地悲剧")
        if stability[-1] > 1.0:
            report.append("   - 状态: 存在明显的稳定性公地悲剧")
        if sum(coord_failure) / len(coord_failure) > 0.5:
            report.append("   - 状态: 协调机制失效")
            
        report.append("")
        report.append("=" * 60)
        
        report_text = '\n'.join(report)
        print(report_text)
        
        with open(os.path.join(self.save_dir, save_name), 'w', encoding='utf-8') as f:
            f.write(report_text)
            
        return report_text


class TrainingAnalyzer:
    """训练结果分析器"""
    
    def __init__(self, history: Dict, save_dir: str = './analysis'):
        """
        初始化分析器
        
        Args:
            history: 训练历史
            save_dir: 保存目录
        """
        self.history = history
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
    def plot_comprehensive_analysis(self, save_name: str = 'comprehensive_analysis.png'):
        """绘制综合分析图"""
        fig, axes = plt.subplots(3, 2, figsize=(14, 15))
        
        episodes = np.arange(len(self.history['episode_rewards']))
        
        # 1. 回合奖励（含移动平均）
        ax1 = axes[0, 0]
        rewards = np.array(self.history['episode_rewards'])
        ax1.plot(episodes, rewards, alpha=0.3, color='blue')
        if len(rewards) > 20:
            window = 20
            ma = np.convolve(rewards, np.ones(window)/window, mode='valid')
            ax1.plot(np.arange(len(ma)) + window//2, ma, 'r-', linewidth=2, label=f'{window}-episode MA')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Total Reward')
        ax1.set_title('回合奖励（含移动平均）')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 奖励分布
        ax2 = axes[0, 1]
        ax2.hist(rewards, bins=50, alpha=0.7, edgecolor='black')
        ax2.axvline(x=np.mean(rewards), color='r', linestyle='--', linewidth=2, label=f'Mean: {np.mean(rewards):.2f}')
        ax2.set_xlabel('Reward')
        ax2.set_ylabel('Frequency')
        ax2.set_title('奖励分布')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 违规次数
        ax3 = axes[1, 0]
        violations = np.array(self.history['violations'])
        ax3.plot(episodes, violations, alpha=0.5, color='orange')
        if len(violations) > 20:
            window = 20
            ma = np.convolve(violations, np.ones(window)/window, mode='valid')
            ax3.plot(np.arange(len(ma)) + window//2, ma, 'r-', linewidth=2)
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Violations')
        ax3.set_title('系统违规次数（含移动平均）')
        ax3.grid(True, alpha=0.3)
        
        # 4. 回合长度
        ax4 = axes[1, 1]
        lengths = np.array(self.history['episode_lengths'])
        ax4.plot(episodes, lengths, alpha=0.5, color='green')
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Steps')
        ax4.set_title('回合长度')
        ax4.grid(True, alpha=0.3)
        
        # 5. Actor损失
        ax5 = axes[2, 0]
        if self.history.get('actor_losses'):
            actor_losses = np.array(self.history['actor_losses'])
            ax5.plot(np.arange(len(actor_losses)), actor_losses, alpha=0.7, color='purple')
            ax5.set_xlabel('Episode')
            ax5.set_ylabel('Loss')
            ax5.set_title('Actor损失')
            ax5.grid(True, alpha=0.3)
        
        # 6. Critic损失
        ax6 = axes[2, 1]
        if self.history.get('critic_losses'):
            critic_losses = np.array(self.history['critic_losses'])
            ax6.plot(np.arange(len(critic_losses)), critic_losses, alpha=0.7, color='brown')
            ax6.set_xlabel('Episode')
            ax6.set_ylabel('Loss')
            ax6.set_title('Critic损失')
            ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=150)
        plt.close()
        
    def compare_strategies(self, baseline_results: Dict, maddpg_results: float, 
                          save_name: str = 'strategy_comparison.png'):
        """
        对比不同策略
        
        Args:
            baseline_results: 基线策略结果
            maddpg_results: MADDPG结果
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        strategies = list(baseline_results.keys()) + ['MADDPG']
        rewards = list(baseline_results.values()) + [maddpg_results]
        
        x = np.arange(len(strategies))
        colors = ['lightblue'] * len(baseline_results) + ['green']
        
        bars = ax.bar(x, rewards, color=colors, edgecolor='black', alpha=0.7)
        
        # 标注数值
        for bar, reward in zip(bars, rewards):
            height = bar.get_height()
            ax.annotate(f'{reward:.2f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=10)
        
        ax.set_xlabel('策略')
        ax.set_ylabel('平均奖励')
        ax.set_title('策略对比')
        ax.set_xticks(x)
        ax.set_xticklabels(strategies, rotation=15)
        ax.grid(True, alpha=0.3, axis='y')
        
        # 标注最佳策略
        best_idx = np.argmax(rewards)
        bars[best_idx].set_color('gold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=150)
        plt.close()


class AgentBehaviorAnalyzer:
    """智能体行为分析器"""
    
    def __init__(self, env, save_dir: str = './analysis'):
        """
        初始化分析器
        
        Args:
            env: 环境
            save_dir: 保存目录
        """
        self.env = env
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.behavior_history = []
        
    def record_behavior(self, obs: np.ndarray, actions: np.ndarray, rewards: np.ndarray):
        """记录智能体行为"""
        self.behavior_history.append({
            'obs': obs.copy(),
            'actions': actions.copy(),
            'rewards': rewards.copy()
        })
        
    def plot_agent_behaviors(self, agent_id: int, save_name: str = None):
        """
        绘制指定智能体的行为
        
        Args:
            agent_id: 智能体ID
            save_name: 保存文件名
        """
        if not self.behavior_history:
            print("没有行为数据")
            return
            
        if save_name is None:
            save_name = f'agent_{agent_id}_behavior.png'
            
        # 提取数据
        n_steps = len(self.behavior_history)
        times = []
        loads = []
        pvs = []
        socs = []
        actions = []
        rewards = []
        
        for step, data in enumerate(self.behavior_history):
            times.append(step)
            loads.append(data['obs'][agent_id, 1])
            pvs.append(data['obs'][agent_id, 2])
            socs.append(data['obs'][agent_id, 3])
            actions.append(data['actions'][agent_id])
            rewards.append(data['rewards'][agent_id])
        
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        
        # 观测
        ax1 = axes[0]
        ax1.plot(times, loads, 'b-', label='负荷', linewidth=2)
        ax1.plot(times, pvs, 'orange', label='光伏', linewidth=2)
        ax1.set_xlabel('时间步')
        ax1.set_ylabel('功率 (pu)')
        ax1.set_title(f'智能体 {agent_id} 观测（负荷和光伏）')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # SOC和动作
        ax2 = axes[1]
        ax2.plot(times, socs, 'g-', label='SOC', linewidth=2)
        ax2_twin = ax2.twinx()
        ax2_twin.plot(times, actions, 'r-', label='动作', linewidth=2)
        ax2.set_xlabel('时间步')
        ax2.set_ylabel('SOC', color='green')
        ax2_twin.set_ylabel('动作', color='red')
        ax2.set_title(f'智能体 {agent_id} 储能状态和动作')
        ax2.legend(loc='upper left')
        ax2_twin.legend(loc='upper right')
        ax2.grid(True, alpha=0.3)
        
        # 奖励
        ax3 = axes[2]
        ax3.bar(times, rewards, alpha=0.7, color='purple')
        ax3.axhline(y=0, color='black', linewidth=1)
        ax3.set_xlabel('时间步')
        ax3.set_ylabel('奖励')
        ax3.set_title(f'智能体 {agent_id} 奖励')
        ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=150)
        plt.close()
        
    def plot_coordination_analysis(self, save_name: str = 'coordination_analysis.png'):
        """
        绘制协调分析图
        
        分析多个智能体之间的协调行为
        """
        if not self.behavior_history:
            print("没有行为数据")
            return
            
        n_steps = len(self.behavior_history)
        n_agents = self.env.n_houses
        
        # 提取所有动作
        all_actions = np.array([step['actions'] for step in self.behavior_history])
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. 动作热力图
        ax1 = axes[0, 0]
        im = ax1.imshow(all_actions.T, aspect='auto', cmap='RdYlGn', vmin=-1, vmax=1)
        ax1.set_xlabel('时间步')
        ax1.set_ylabel('智能体')
        ax1.set_title('动作热力图（绿=充电，红=放电）')
        plt.colorbar(im, ax=ax1)
        
        # 2. 动作相关系数
        ax2 = axes[0, 1]
        if n_agents <= 20:
            corr_matrix = np.corrcoef(all_actions.T)
            im = ax2.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
            ax2.set_title('动作相关系数矩阵')
            plt.colorbar(im, ax=ax2)
        else:
            # 采样显示
            sample_idx = np.random.choice(n_agents, 20, replace=False)
            sample_actions = all_actions[:, sample_idx]
            corr_matrix = np.corrcoef(sample_actions.T)
            im = ax2.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
            ax2.set_title('动作相关系数矩阵（采样20个智能体）')
            plt.colorbar(im, ax=ax2)
            
        # 3. 动作一致性
        ax3 = axes[1, 0]
        # 计算同时充电/放电的比例
        charge_ratio = np.mean(all_actions < -0.1, axis=1)
        discharge_ratio = np.mean(all_actions > 0.1, axis=1)
        idle_ratio = np.mean(np.abs(all_actions) <= 0.1, axis=1)
        
        ax3.fill_between(range(n_steps), 0, charge_ratio, alpha=0.7, label='充电', color='green')
        ax3.fill_between(range(n_steps), charge_ratio, charge_ratio + idle_ratio, 
                        alpha=0.7, label='空闲', color='gray')
        ax3.fill_between(range(n_steps), charge_ratio + idle_ratio, 1, 
                        alpha=0.7, label='放电', color='red')
        ax3.set_xlabel('时间步')
        ax3.set_ylabel('比例')
        ax3.set_title('智能体动作状态分布')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 总动作强度
        ax4 = axes[1, 1]
        total_action = np.sum(np.abs(all_actions), axis=1)
        ax4.plot(range(n_steps), total_action, 'b-', linewidth=2)
        ax4.fill_between(range(n_steps), 0, total_action, alpha=0.3)
        ax4.set_xlabel('时间步')
        ax4.set_ylabel('总动作强度')
        ax4.set_title('系统总动作强度')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=150)
        plt.close()


def load_and_analyze(results_dir: str):
    """
    加载结果并分析
    
    Args:
        results_dir: 结果目录
    """
    # 加载配置
    with open(os.path.join(results_dir, 'config.json'), 'r') as f:
        config = json.load(f)
        
    # 加载训练历史
    with open(os.path.join(results_dir, 'training_history.json'), 'r') as f:
        history = json.load(f)
        
    # 创建分析器
    analyzer = TrainingAnalyzer(history, results_dir)
    
    # 生成分析图
    analyzer.plot_comprehensive_analysis()
    
    print(f"分析完成，结果保存在: {results_dir}")


if __name__ == "__main__":
    # 测试可视化
    from environment import PowerGridEnvironment
    
    env = PowerGridEnvironment(n_houses=5)
    env.reset()
    
    viz = GridVisualizer(env)
    viz.plot_daily_curves()
    
    print("可视化测试完成")
