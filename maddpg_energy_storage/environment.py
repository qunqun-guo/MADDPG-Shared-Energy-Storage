"""
电网环境模拟模块
模拟分布式能源接入的物理特性，包括：
- 电压越限效应
- 线路/变压器过载
- 功率潮流计算
- 公地悲剧2.0场景
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt

class PowerGridEnvironment:
    """
    模拟配电网环境，支持分布式能源接入场景
    
    网络结构：辐射状配电网，从变电站到各用户
    传统设计为单向潮流，分布式电源接入后产生双向潮流
    """
    
    def __init__(
        self,
        n_houses: int = 10,
        line_resistance: float = 0.5,  # R (ohm)
        line_reactance: float = 0.3,   # X (ohm)
        base_voltage: float = 220.0,   # 额定电压 (V)
        base_power: float = 10e3,     # 基准功率 (W)
        max_line_current: float = 100, # 最大线路电流 (A)
        voltage_upper_limit: float = 1.07,  # 电压上限 (pu)
        voltage_lower_limit: float = 0.93,  # 电压下限 (pu)
        time_steps: int = 24,          # 每日时间步数
        seed: int = 42
    ):
        """
        初始化电网环境
        
        Args:
            n_houses: 用户数量
            line_resistance: 线路电阻(每段)
            line_reactance: 线路电抗(每段)
            base_voltage: 额定相电压(V)
            base_power: 基准功率(W)
            max_line_current: 线路最大允许电流(A)
            voltage_upper_limit: 电压上限标幺值
            voltage_lower_limit: 电压下限标幺值
            time_steps: 每日时间步数（每小时一步）
            seed: 随机种子
        """
        self.n_houses = n_houses
        self.R = line_resistance
        self.X = line_reactance
        self.V_base = base_voltage
        self.S_base = base_power
        self.I_max = max_line_current
        self.V_upper = voltage_upper_limit
        self.V_lower = voltage_lower_limit
        self.time_steps = time_steps
        
        np.random.seed(seed)
        
        # 初始化用户设备参数
        self._init_houses()
        
        # 初始化每日负荷和光伏曲线
        self._init_load_pv_profiles()
        
        # 初始化储能参数
        self._init_storage_params()
        
        # 当前状态
        self.current_time = 0
        self.soc_states = np.zeros(n_houses)  # 各用户储能荷电状态
        self.cumulative_violations = 0  # 累计违规次数
        self.cumulative_overload = 0.0  # 累计过载量
        
    def _init_houses(self):
        """初始化各用户的设备参数"""
        # 用户的额定负荷 (W)
        self.house_load_ratings = np.random.uniform(2e3, 5e3, self.n_houses)
        # 用户的光伏装机容量 (W)
        self.house_pv_ratings = np.random.uniform(3e3, 8e3, self.n_houses)
        # 用户的储能容量 (Wh)
        self.house_storage_capacity = np.random.uniform(5e3, 15e3, self.n_houses)
        # 用户的储能最大充放电功率 (W)
        self.house_storage_power = np.random.uniform(2e3, 5e3, self.n_houses)
        # 储能效率
        self.storage_efficiency = 0.95
        # 线缆长度(距离变电站的距离，标幺值)
        self.line_lengths = np.linspace(0.1, 0.9, self.n_houses)
        
    def _init_load_pv_profiles(self):
        """
        初始化典型日负荷曲线和光伏出力曲线
        基于实际电网的典型负荷曲线
        """
        # 24小时负荷系数 (相对于额定负荷)
        # 典型工商业负荷曲线
        self.load_profile = np.array([
            0.3, 0.25, 0.22, 0.2, 0.22, 0.3,   # 0-5时: 深夜低谷
            0.5, 0.7, 0.85, 0.9, 0.95, 0.9,    # 6-11时: 上午工作高峰
            0.85, 0.9, 0.95, 0.9, 0.85, 0.8,   # 12-17时: 下午工作时段
            0.7, 0.65, 0.6, 0.55, 0.45, 0.35   # 18-23时: 晚间逐渐下降
        ])
        
        # 24小时光伏出力系数 (相对于装机容量)
        # 典型光伏出力曲线
        self.pv_profile = np.array([
            0.0, 0.0, 0.0, 0.0, 0.0, 0.1,   # 0-5时: 无光伏
            0.2, 0.5, 0.75, 0.9, 0.95, 1.0, # 6-11时: 光伏逐渐增加
            0.98, 0.95, 0.85, 0.7, 0.4, 0.1, # 12-17时: 光伏逐渐减少
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0     # 18-23时: 无光伏
        ])
        
        # 添加随机性
        self.load_noise = 0.1  # 负荷±10%随机波动
        self.pv_noise = 0.15   # 光伏±15%随机波动
        
    def _init_storage_params(self):
        """初始化储能参数"""
        # 储能运行范围
        self.soc_min = 0.2  # 最低荷电状态 20%
        self.soc_max = 0.95 # 最高荷电状态 95%
        
    def reset(self) -> np.ndarray:
        """
        重置环境，返回初始观测
        
        Returns:
            obs: 各智能体的观测 [n_houses, obs_dim]
                  包括: [当前时间, 负荷需求, 光伏出力, SOC状态, 距离因子]
        """
        self.current_time = 0
        self.soc_states = np.random.uniform(
            self.soc_min, self.soc_max, self.n_houses
        )
        self.cumulative_violations = 0
        self.cumulative_overload = 0.0
        
        return self._get_observations()
    
    def _get_observations(self) -> np.ndarray:
        """
        获取所有智能体的观测
        
        Returns:
            obs: shape [n_houses, obs_dim]
        """
        observations = np.zeros((self.n_houses, 5))
        
        # 当前时间 (归一化)
        observations[:, 0] = self.current_time / self.time_steps
        
        # 各用户的负荷需求
        load_factor = self.load_profile[self.current_time]
        load_noise = 1 + np.random.uniform(
            -self.load_noise, self.load_noise, self.n_houses
        )
        observations[:, 1] = (self.house_load_ratings * load_factor * load_noise) / self.S_base
        
        # 各用户的光伏出力
        pv_factor = self.pv_profile[self.current_time]
        pv_noise = 1 + np.random.uniform(
            -self.pv_noise, self.pv_noise, self.n_houses
        )
        observations[:, 2] = (self.house_pv_ratings * pv_factor * pv_noise) / self.S_base
        
        # 储能荷电状态
        observations[:, 3] = self.soc_states
        
        # 距离因子（影响电压抬升）
        observations[:, 4] = self.line_lengths
        
        return observations
    
    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool, Dict]:
        """
        执行动作，获取奖励和下一状态
        
        Args:
            actions: 各智能体的储能动作 [n_houses]
                     正值=放电, 负值=充电 (相对于最大功率的标幺值)
        
        Returns:
            obs_next: 下一观测
            rewards: 各智能体的奖励
            done: 是否结束
            info: 额外信息
        """
        # 限制动作范围 [-1, 1]
        actions = np.clip(actions, -1, 1)
        
        # 计算实际充放电功率
        storage_power = actions * self.house_storage_power
        
        # 计算当前时刻的净负荷（考虑光伏和储能）
        load_power = self.house_load_ratings * self.load_profile[self.current_time]
        pv_power = self.house_pv_ratings * self.pv_profile[self.current_time]
        
        # 净注入功率 (正值为向电网送电，负值为从电网取电)
        net_power = pv_power - load_power + storage_power
        
        # 更新储能状态
        self._update_storage_states(actions)
        
        # 计算电压分布
        voltages = self._calculate_voltages(net_power)
        
        # 计算线路电流
        line_currents = self._calculate_line_currents(net_power)
        
        # 计算奖励
        rewards, info = self._calculate_rewards(voltages, line_currents, net_power, actions)
        
        # 推进时间
        self.current_time = (self.current_time + 1) % self.time_steps
        
        # 获取下一观测
        obs_next = self._get_observations()
        
        # 检查是否结束（每个episode为一天）
        done = self.current_time == 0
        
        return obs_next, rewards, done, info
    
    def _update_storage_states(self, actions: np.ndarray):
        """更新储能荷电状态"""
        dt = 1.0  # 1小时
        
        for i in range(self.n_houses):
            power = actions[i] * self.house_storage_power[i]
            
            if power >= 0:  # 放电
                energy_change = power * dt * self.storage_efficiency  # Wh
            else:  # 充电
                energy_change = power * dt / self.storage_efficiency  # Wh
            
            # 更新SOC
            self.soc_states[i] += energy_change / self.house_storage_capacity[i]
            
            # 限制SOC范围
            self.soc_states[i] = np.clip(
                self.soc_states[i], self.soc_min, self.soc_max
            )
    
    def _calculate_voltages(self, net_power: np.ndarray) -> np.ndarray:
        """
        计算各节点的电压分布
        
        基于配电网的简化潮流模型：
        电压降落 ΔU ≈ (P*R + Q*X) / U
        
        传统辐射状网络：电压沿线路降低
        接入分布式电源后：末端电压可能抬升甚至超过限值
        """
        V = np.zeros(self.n_houses + 1)  # 包含变电站节点
        V[0] = 1.0  # 变电站电压标幺值
        
        # 假设功率因数为0.95
        pf = 0.95
        cos_phi = pf
        
        # 简化计算：从变电站到各用户
        # 累积电压降落
        for i in range(self.n_houses):
            # 第i个用户对电压的影响
            # 功率流从用户注入电网时(P<0相对于传统方向)，电压升高
            P_i = net_power[i] / self.S_base  # 标幺值
            Q_i = P_i * np.sqrt(1 - cos_phi**2) / cos_phi  # 假设无功与有功同比例
            
            # 电压降落 (简化模型)
            length = self.line_lengths[i]
            delta_V = (P_i * self.R + Q_i * self.X) * length / V[i]
            V[i+1] = V[i] - delta_V
            
        # 检查电压越限
        voltage_violations = np.sum(
            (V[1:] > self.V_upper) | (V[1:] < self.V_lower)
        )
        self.cumulative_violations += voltage_violations
        
        return V[1:]  # 返回用户侧电压
    
    def _calculate_line_currents(self, net_power: np.ndarray) -> np.ndarray:
        """
        计算线路电流
        
        过载原因：
        1. 多光伏同时大发，反向功率流汇聚到"咽喉要道"
        2. 傍晚光伏骤降，所有负荷同时从电网取电
        """
        # 假设功率因数为0.95
        pf = 0.95
        cos_phi = pf
        
        # 累积电流 (从变电站到末端)
        I_cumulative = np.zeros(self.n_houses)
        
        for i in range(self.n_houses):
            # 流经第i段线路的功率
            P_i = net_power[i] / self.S_base  # 标幺值
            S_i = P_i / cos_phi if cos_phi != 0 else P_i
            
            # 电流标幺值 I = S / V
            I_base = self.S_base / (np.sqrt(3) * self.V_base)
            I_actual = S_i * I_base
            
            # 累积（考虑所有上游用户）
            if i == 0:
                I_cumulative[i] = abs(I_actual)
            else:
                I_cumulative[i] = I_cumulative[i-1] + abs(I_actual)
        
        # 检查过载
        overload_amount = np.sum(np.maximum(0, I_cumulative - self.I_max))
        self.cumulative_overload += overload_amount
        
        return I_cumulative
    
    def _calculate_rewards(
        self,
        voltages: np.ndarray,
        line_currents: np.ndarray,
        net_power: np.ndarray,
        actions: np.ndarray
    ) -> Tuple[np.ndarray, Dict]:
        """
        计算奖励
        
        奖励设计考虑：
        1. 个体利益：峰谷套利收益
        2. 系统安全：电压越限惩罚、线路过载惩罚
        3. 公平性：避免少数用户过度占用资源
        4. 公地悲剧避免：协调激励
        """
        rewards = np.zeros(self.n_houses)
        info = {
            'voltage_violations': 0,
            'line_overloads': 0,
            'individual_rewards': np.zeros(self.n_houses),
            'system_violation_cost': 0.0
        }
        
        # 1. 基础奖励：基于用户的净功率交换
        # 从电网购电价格: 0.6元/kWh, 售电价格: 0.4元/kWh
        buy_price = 0.6
        sell_price = 0.4
        
        for i in range(self.n_houses):
            net_kW = net_power[i] / 1000  # 转换为kW
            if net_power[i] < 0:  # 从电网购电
                individual_reward = net_kW * buy_price  # 负值，成本
            else:  # 向电网售电
                individual_reward = net_kW * sell_price  # 正值，收益
            
            rewards[i] += individual_reward
            info['individual_rewards'][i] = individual_reward
        
        # 2. 电压越限惩罚 (公地悲剧：影响邻居)
        voltage_violation_mask = (voltages > self.V_upper) | (voltages < self.V_lower)
        voltage_violation_count = np.sum(voltage_violation_mask)
        
        if voltage_violation_count > 0:
            # 均摊惩罚到所有"肇事者"（电压抬升的用户）
            # 光伏发电且放电的用户更可能是原因
            violator_mask = (net_power > 0) | (actions > 0)
            violator_count = np.sum(violator_mask)
            violation_penalty = 0
            if violator_count > 0:
                violation_penalty = -2.0 * voltage_violation_count / violator_count
                for i in range(self.n_houses):
                    if violator_mask[i]:
                        rewards[i] += violation_penalty
            info['voltage_violations'] = voltage_violation_count
            info['system_violation_cost'] += abs(violation_penalty) * violator_count
        
        # 3. 线路过载惩罚 (公地悲剧：抢占公共资源)
        overload_mask = line_currents > self.I_max
        overload_amount = np.sum(np.maximum(0, line_currents - self.I_max))
        
        if overload_amount > 0:
            # 按功率比例分摊惩罚
            total_power = np.sum(np.abs(net_power))
            if total_power > 0:
                overload_penalty = -3.0 * overload_amount / self.I_max
                for i in range(self.n_houses):
                    power_ratio = np.abs(net_power[i]) / total_power
                    rewards[i] += overload_penalty * power_ratio
            info['line_overloads'] = np.sum(overload_mask)
        
        # 4. SOC维持奖励 (鼓励保持合理储能状态)
        for i in range(self.n_houses):
            soc_penalty = -0.1 * (self.soc_states[i] - 0.5)**2
            rewards[i] += soc_penalty
        
        # 5. 协同激励 (鼓励整体协调)
        # 如果系统整体电压和电流都在安全范围内，给予正奖励
        if voltage_violation_count == 0 and overload_amount == 0:
            coordination_bonus = 0.5
            rewards += coordination_bonus
        
        return rewards, info
    
    def get_state_summary(self) -> Dict:
        """获取当前状态摘要"""
        net_power = self.house_pv_ratings * self.pv_profile[self.current_time] - \
                    self.house_load_ratings * self.load_profile[self.current_time]
        
        return {
            'time': self.current_time,
            'total_pv_generation': np.sum(self.house_pv_ratings * self.pv_profile[self.current_time]),
            'total_load': np.sum(self.house_load_ratings * self.load_profile[self.current_time]),
            'net_power': np.sum(net_power),
            'avg_soc': np.mean(self.soc_states),
            'cumulative_violations': self.cumulative_violations,
            'cumulative_overload': self.cumulative_overload
        }
    
    def render(self):
        """可视化当前状态"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # 电压分布
        ax1 = axes[0, 0]
        voltages = self._calculate_voltages(
            self.house_pv_ratings * self.pv_profile[self.current_time] - \
            self.house_load_ratings * self.load_profile[self.current_time]
        )
        ax1.bar(range(self.n_houses), voltages)
        ax1.axhline(y=self.V_upper, color='r', linestyle='--', label='上限')
        ax1.axhline(y=self.V_lower, color='r', linestyle='--', label='下限')
        ax1.set_xlabel('用户编号')
        ax1.set_ylabel('电压 (pu)')
        ax1.set_title(f'电压分布 (t={self.current_time}h)')
        ax1.legend()
        
        # 功率分布
        ax2 = axes[0, 1]
        x = np.arange(self.n_houses)
        width = 0.35
        load_power = self.house_load_ratings * self.load_profile[self.current_time]
        pv_power = self.house_pv_ratings * self.pv_profile[self.current_time]
        ax2.bar(x - width/2, load_power/1000, width, label='负荷')
        ax2.bar(x + width/2, pv_power/1000, width, label='光伏')
        ax2.set_xlabel('用户编号')
        ax2.set_ylabel('功率 (kW)')
        ax2.set_title('负荷与光伏出力')
        ax2.legend()
        
        # SOC状态
        ax3 = axes[1, 0]
        ax3.bar(range(self.n_houses), self.soc_states)
        ax3.axhline(y=self.soc_min, color='r', linestyle='--', label='最小SOC')
        ax3.axhline(y=self.soc_max, color='r', linestyle='--', label='最大SOC')
        ax3.set_xlabel('用户编号')
        ax3.set_ylabel('SOC')
        ax3.set_title('储能荷电状态')
        ax3.legend()
        
        # 日负荷曲线
        ax4 = axes[1, 1]
        hours = range(24)
        total_load = np.array([np.sum(self.house_load_ratings * self.load_profile[t]) for t in range(24)]) / 1000
        total_pv = np.array([np.sum(self.house_pv_ratings * self.pv_profile[t]) for t in range(24)]) / 1000
        ax4.plot(hours, total_load, 'b-', label='总负荷', linewidth=2)
        ax4.plot(hours, total_pv, 'g-', label='总光伏', linewidth=2)
        ax4.axvline(x=self.current_time, color='r', linestyle='--', label='当前时刻')
        ax4.set_xlabel('时间 (h)')
        ax4.set_ylabel('功率 (kW)')
        ax4.set_title('日负荷与光伏曲线')
        ax4.legend()
        
        plt.tight_layout()
        plt.savefig(f'grid_state_t{self.current_time}.png')
        plt.close()
        
        return fig


class TragedyOfCommonsEnv(PowerGridEnvironment):
    """
    公地悲剧2.0专用环境
    
    模拟论文中描述的各种公地悲剧场景：
    1. 灵活性公共资源透支
    2. 网络容量公地争抢
    3. 数据与通信公地拥塞
    4. 公平性公地侵蚀
    """
    
    def __init__(self, n_houses: int = 10, scenario: str = 'congestion', **kwargs):
        """
        初始化公地悲剧环境
        
        Args:
            n_houses: 用户数量
            scenario: 场景类型
                     'congestion': 网络拥塞场景（默认）
                     'fairness': 公平性场景
                     'stability': 系统稳定性场景
                     'combined': 综合场景
        """
        super().__init__(n_houses=n_houses, **kwargs)
        self.scenario = scenario
        
        # 公地悲剧指标
        self.tragedy_metrics = {
            'efficiency_loss': 0.0,
            'fairness_gap': 0.0,
            'stability_index': 0.0,
            'coordination_failure': 0.0
        }
        
    def reset(self) -> np.ndarray:
        """重置环境"""
        obs = super().reset()
        
        # 重置公地悲剧指标
        for key in self.tragedy_metrics:
            self.tragedy_metrics[key] = 0.0
            
        return obs
    
    def _calculate_rewards(
        self,
        voltages: np.ndarray,
        line_currents: np.ndarray,
        net_power: np.ndarray,
        actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        计算奖励，包含公地悲剧惩罚
        """
        rewards, info = super()._calculate_rewards(
            voltages, line_currents, net_power, actions
        )
        
        # 额外计算公地悲剧指标
        self._update_tragedy_metrics(voltages, line_currents, net_power, actions)
        
        # 根据场景添加额外奖励/惩罚
        if self.scenario == 'congestion':
            # 网络拥塞场景：惩罚高渗透率用户
            rewards = self._apply_congestion_penalty(rewards, net_power)
        elif self.scenario == 'fairness':
            # 公平性场景：惩罚资源过度占用
            rewards = self._apply_fairness_penalty(rewards, actions, net_power)
        elif self.scenario == 'stability':
            # 稳定性场景：惩罚功率波动
            rewards = self._apply_stability_penalty(rewards, actions, net_power)
        elif self.scenario == 'combined':
            # 综合场景：应用所有惩罚
            rewards = self._apply_congestion_penalty(rewards, net_power)
            rewards = self._apply_fairness_penalty(rewards, actions, net_power)
            rewards = self._apply_stability_penalty(rewards, actions, net_power)
            
        return rewards, info
    
    def _update_tragedy_metrics(
        self,
        voltages: np.ndarray,
        line_currents: np.ndarray,
        net_power: np.ndarray,
        actions: np.ndarray
    ):
        """更新公地悲剧指标"""
        # 效率损失：过载和电压越限造成的损失
        voltage_violation_count = np.sum((voltages > self.V_upper) | (voltages < self.V_lower))
        overload_count = np.sum(line_currents > self.I_max)
        
        self.tragedy_metrics['efficiency_loss'] += (voltage_violation_count + overload_count) * 0.1
        
        # 公平性差距：用户间的收益差异
        individual_rewards = self._get_individual_rewards(voltages, line_currents, net_power, actions)
        if len(individual_rewards) > 1:
            self.tragedy_metrics['fairness_gap'] += np.std(individual_rewards)
        
        # 稳定性指数：系统功率波动
        power_variance = np.var(net_power)
        self.tragedy_metrics['stability_index'] += power_variance
        
        # 协调失败次数
        if voltage_violation_count > 0 or overload_count > 0:
            self.tragedy_metrics['coordination_failure'] += 1
    
    def _get_individual_rewards(
        self,
        voltages: np.ndarray,
        line_currents: np.ndarray,
        net_power: np.ndarray,
        actions: np.ndarray
    ) -> np.ndarray:
        """计算个体奖励（用于公平性计算）"""
        rewards = np.zeros(self.n_houses)
        buy_price = 0.6
        sell_price = 0.4
        
        for i in range(self.n_houses):
            net_kW = net_power[i] / 1000
            if net_power[i] < 0:
                rewards[i] = net_kW * buy_price
            else:
                rewards[i] = net_kW * sell_price
                
        return rewards
    
    def _apply_congestion_penalty(self, rewards: np.ndarray, net_power: np.ndarray) -> np.ndarray:
        """
        应用网络拥塞惩罚
        
        论文描述：当海量分布式电源接入，同一个台区或馈线上
        "自发自用、余量上网"，导致反向功率流，线路过载
        """
        # 计算系统总渗透率
        total_pv = np.sum(self.house_pv_ratings * self.pv_profile[self.current_time])
        total_load = np.sum(self.house_load_ratings * self.load_profile[self.current_time])
        penetration = total_pv / total_load if total_load > 0 else 0
        
        # 高渗透率时增加惩罚
        if penetration > 1.5:
            congestion_factor = (penetration - 1.5) * 0.5
            for i in range(self.n_houses):
                # 发电侧用户承担更多责任
                if net_power[i] > 0:
                    rewards[i] -= congestion_factor * abs(net_power[i]) / 1000
        
        return rewards
    
    def _apply_fairness_penalty(
        self,
        rewards: np.ndarray,
        actions: np.ndarray,
        net_power: np.ndarray
    ) -> np.ndarray:
        """
        应用公平性惩罚
        
        论文描述：经济条件好的用户安装光伏加储能，实现高度自给，
        大幅减少甚至不再支付电网容量和维护费用
        """
        # 计算每个用户的电网依赖度
        grid_dependency = np.abs(net_power) / self.house_load_ratings
        
        # 电网依赖度低的用户（高度自给）应该承担更多公共成本
        fairness_bonus = np.zeros(self.n_houses)
        for i in range(self.n_houses):
            if grid_dependency[i] < 0.3:  # 高度自给
                fairness_bonus[i] = -0.2  # 惩罚
            elif grid_dependency[i] > 0.8:  # 高度依赖电网
                fairness_bonus[i] = 0.1   # 奖励（贡献公共成本）
                
        return rewards + fairness_bonus
    
    def _apply_stability_penalty(
        self,
        rewards: np.ndarray,
        actions: np.ndarray,
        net_power: np.ndarray
    ) -> np.ndarray:
        """
        应用系统稳定性惩罚
        
        论文描述：传统同步发电机被大量无惯性的光伏、风电替代，
        系统整体抗扰动能力下降，频率和电压失稳风险增加
        """
        # 检测同时充放电行为（可能导致系统不稳定）
        simultaneously_active = np.sum(np.abs(actions) > 0.1)
        
        if simultaneously_active > self.n_houses * 0.8:
            # 大多数用户同时操作储能，对系统稳定性造成压力
            stability_penalty = -0.15 * simultaneously_active / self.n_houses
            rewards += stability_penalty
            
        return rewards
    
    def get_tragedy_report(self) -> Dict:
        """获取公地悲剧分析报告"""
        return {
            'scenario': self.scenario,
            'metrics': self.tragedy_metrics.copy(),
            'total_violations': self.cumulative_violations,
            'total_overload': self.cumulative_overload,
            'avg_efficiency': 1.0 - self.tragedy_metrics['efficiency_loss'] / max(1, self.current_time),
            'fairness_score': 1.0 / (1.0 + self.tragedy_metrics['fairness_gap']),
            'stability_score': 1.0 / (1.0 + self.tragedy_metrics['stability_index'])
        }


if __name__ == "__main__":
    # 测试环境
    env = PowerGridEnvironment(n_houses=5)
    obs = env.reset()
    print(f"观测维度: {obs.shape}")
    print(f"动作空间: [-1, 1]")
    print(f"状态摘要: {env.get_state_summary()}")
    
    # 测试一步
    actions = np.random.uniform(-0.5, 0.5, env.n_houses)
    obs_next, rewards, done, info = env.step(actions)
    print(f"奖励: {rewards}")
    print(f"完成: {done}")
