"""
数据加载模块

加载并处理真实数据集：
1. IEEE 33节点配电网拓扑数据
2. Pecan Street家庭用户负荷数据
3. PJM电力市场价格数据
"""

import numpy as np
import pandas as pd
import os
from typing import Dict, List, Tuple, Optional
from datetime import datetime


class DataLoader:
    """数据加载器基类"""
    
    def __init__(self, data_dir: str = './raw'):
        """
        初始化数据加载器
        
        Args:
            data_dir: 数据文件目录
        """
        self.data_dir = data_dir
        
    def load(self) -> Dict:
        """加载并返回数据"""
        raise NotImplementedError


class IEEE33BusLoader(DataLoader):
    """
    IEEE 33节点配电网数据加载器
    
    数据来源：IEEE 33节点标准测试系统
    """
    
    def __init__(self, data_dir: str = './raw'):
        super().__init__(data_dir)
        self.file_path = os.path.join(data_dir, 'ieee_33bus_data.csv')
        
    def load(self) -> Dict:
        """
        加载IEEE 33节点数据
        
        Returns:
            data: {
                'nodes': DataFrame,  # 节点信息
                'n_nodes': int,       # 节点数量
                'source_node': int,  # 电源节点ID
                'load_nodes': List,  # 负荷节点列表
                'line_resistance': float,  # 线路电阻(每段)
                'line_reactance': float    # 线路电抗(每段)
            }
        """
        df = pd.read_csv(self.file_path)
        
        # 解析节点类型
        source_nodes = df[df['type'] == 'source']['node_id'].tolist()
        load_nodes = df[df['type'] == 'load']['node_id'].tolist()
        
        # 假设node_1为电源节点
        source_node = 'node_1'
        
        # IEEE 33节点标准参数
        # 基准值：S_base = 10MVA, V_base = 12.66kV
        line_resistance = 0.58  # ohm/km (假设线路电阻)
        line_reactance = 0.35  # ohm/km (假设线路电抗)
        
        # 构建节点到索引的映射
        node_to_idx = {node: idx for idx, node in enumerate(df['node_id'].tolist())}
        
        return {
            'nodes': df,
            'n_nodes': len(df),
            'source_node': source_node,
            'source_idx': node_to_idx[source_node],
            'load_nodes': load_nodes,
            'load_node_indices': [node_to_idx[n] for n in load_nodes],
            'node_to_idx': node_to_idx,
            'idx_to_node': {v: k for k, v in node_to_idx.items()},
            'loads': df[df['type'] == 'load']['load_kw'].values,  # kW
            'line_resistance': line_resistance,
            'line_reactance': line_reactance
        }


class PecanStreetLoader(DataLoader):
    """
    Pecan Street家庭用户负荷数据加载器
    
    数据来源：Pecan Street Project
    https://www.pecanstreet.org/
    """
    
    def __init__(self, data_dir: str = './raw'):
        super().__init__(data_dir)
        self.file_path = os.path.join(data_dir, 'pecan_street_load.csv')
        
    def load(self, household_ids: Optional[List[str]] = None, n_households: Optional[int] = None) -> Dict:
        """
        加载Pecan Street负荷数据
        
        Args:
            household_ids: 指定要加载的家庭ID列表，None表示加载所有
            n_households: 需要的家庭数量，如果超过实际数据则进行数据增强
            
        Returns:
            data: {
                'df': DataFrame,           # 原始数据
                'households': List,       # 家庭列表
                'n_households': int,      # 家庭数量
                'n_timesteps': int,       # 时间步数
                'load_profile': np.array, # 负荷曲线 [n_households, n_timesteps] kW
                'pv_profile': np.array,   # 光伏曲线 [n_households, n_timesteps] kW
                'temperature': np.array,  # 温度曲线 [n_timesteps]
                'timestamps': List        # 时间戳列表
            }
        """
        df = pd.read_csv(self.file_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # 按时间排序
        df = df.sort_values('timestamp')
        
        # 筛选家庭
        if household_ids is not None:
            df = df[df['household_id'].isin(household_ids)]
        
        households = df['household_id'].unique().tolist()
        
        # 创建时间索引
        df['time_idx'] = pd.factorize(df['timestamp'])[0]
        
        # 获取唯一时间步
        timestamps = sorted(df['timestamp'].unique())
        n_timesteps = len(timestamps)
        
        # 构建负荷和光伏矩阵
        original_n_households = len(households)
        load_profile = np.zeros((original_n_households, n_timesteps))
        pv_profile = np.zeros((original_n_households, n_timesteps))
        temperature = np.zeros(n_timesteps)
        
        for i, household in enumerate(households):
            h_df = df[df['household_id'] == household]
            for j, ts in enumerate(timestamps):
                ts_data = h_df[h_df['timestamp'] == ts]
                if len(ts_data) > 0:
                    load_profile[i, j] = ts_data['load_kw'].values[0]
                    pv_profile[i, j] = ts_data['pv_kw'].values[0]
                    
        # 温度取平均值
        for j, ts in enumerate(timestamps):
            ts_data = df[df['timestamp'] == ts]
            temperature[j] = ts_data['temperature'].mean()
        
        # 数据增强：如果需要更多家庭，通过扰动现有数据生成
        if n_households is not None and n_households > original_n_households:
            additional_households = n_households - original_n_households
            print(f"数据增强：从{original_n_households}个家庭生成{additional_households}个合成家庭")
            
            # 创建扩展后的数组
            extended_load = np.zeros((n_households, n_timesteps))
            extended_pv = np.zeros((n_households, n_timesteps))
            extended_households = households.copy()
            
            # 复制原始数据
            extended_load[:original_n_households] = load_profile
            extended_pv[:original_n_households] = pv_profile
            
            # 通过扰动生成合成家庭
            np.random.seed(42)
            for i in range(additional_households):
                # 随机选择一个原始家庭作为基础
                base_idx = np.random.randint(original_n_households)
                
                # 添加随机扰动（保持统计特性）
                load_noise = np.random.normal(0, 0.1, n_timesteps)  # 10%噪声
                pv_noise = np.random.normal(0, 0.15, n_timesteps)   # 15%噪声
                
                # 应用扰动并确保非负
                extended_load[original_n_households + i] = np.maximum(0, 
                    load_profile[base_idx] * (1 + load_noise))
                extended_pv[original_n_households + i] = np.maximum(0, 
                    pv_profile[base_idx] * (1 + pv_noise))
                
                extended_households.append(f"house_{100 + i}")
            
            load_profile = extended_load
            pv_profile = extended_pv
            households = extended_households
            original_n_households = n_households
            
        return {
            'df': df,
            'households': households,
            'n_households': original_n_households,
            'n_timesteps': n_timesteps,
            'load_profile': load_profile,
            'pv_profile': pv_profile,
            'temperature': temperature,
            'timestamps': timestamps,
            'time_interval': 15  # 分钟
        }
    
    def get_daily_profile(self, household_id: str, day: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取指定家庭某一天的负荷和光伏曲线
        
        Args:
            household_id: 家庭ID
            day: 天数索引 (0-based)
            
        Returns:
            load_curve: 日负荷曲线 [96] (15分钟间隔)
            pv_curve: 日光伏曲线 [96]
        """
        data = self.load()
        h_idx = data['households'].index(household_id)
        
        # 每天96个时间步(24*4)
        day_load = data['load_profile'][h_idx, day*96:(day+1)*96]
        day_pv = data['pv_profile'][h_idx, day*96:(day+1)*96]
        
        return day_load, day_pv


class PJMPriceLoader(DataLoader):
    """
    PJM电力市场价格数据加载器
    
    数据来源：PJM Interconnection
    https://www.pjm.com/
    """
    
    def __init__(self, data_dir: str = './raw'):
        super().__init__(data_dir)
        self.file_path = os.path.join(data_dir, 'pjm_price_data.csv')
        
    def load(self, node: str = 'NODE_A') -> Dict:
        """
        加载PJM价格数据
        
        Args:
            node: 节点名称
            
        Returns:
            data: {
                'df': DataFrame,           # 原始数据
                'nodes': List,             # 节点列表
                'lmp_profile': np.array,    # 电价曲线 [$/MWh]
                'congestion_profile': np.array,  # 拥塞费用曲线
                'loss_profile': np.array,   # 网损费用曲线
                'timestamps': List          # 时间戳列表
            }
        """
        df = pd.read_csv(self.file_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # 筛选节点
        if node:
            df = df[df['node'] == node]
            
        # 按时间排序
        df = df.sort_values('timestamp')
        
        nodes = df['node'].unique().tolist()
        timestamps = sorted(df['timestamp'].unique())
        n_timesteps = len(timestamps)
        
        # 构建价格曲线
        lmp_profile = np.zeros(n_timesteps)
        congestion_profile = np.zeros(n_timesteps)
        loss_profile = np.zeros(n_timesteps)
        
        for j, ts in enumerate(timestamps):
            ts_data = df[df['timestamp'] == ts]
            if len(ts_data) > 0:
                lmp_profile[j] = ts_data['lmp'].values[0]
                congestion_profile[j] = ts_data['congestion'].values[0]
                loss_profile[j] = ts_data['loss'].values[0]
                
        return {
            'df': df,
            'nodes': nodes,
            'selected_node': node,
            'lmp_profile': lmp_profile,
            'congestion_profile': congestion_profile,
            'loss_profile': loss_profile,
            'timestamps': timestamps,
            'time_interval': 15  # 分钟
        }
    
    def get_buy_sell_prices(self, buy_markup: float = 0.0, sell_discount: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取购电和售电价格
        
        Args:
            buy_markup: 购电加价 [$/MWh]
            sell_discount: 售电折扣 [$/MWh]
            
        Returns:
            buy_price: 购电价格曲线 [$/MWh]
            sell_price: 售电价格曲线 [$/MWh]
        """
        data = self.load()
        lmp = data['lmp_profile']
        
        buy_price = lmp + buy_markup + data['congestion_profile'] + data['loss_profile']
        sell_price = lmp - sell_discount
        
        return buy_price, sell_price


class RealDataEnvironment:
    """
    基于真实数据的电网环境
    
    整合所有数据源，为MADDPG训练提供真实环境模拟
    """
    
    def __init__(
        self,
        data_dir: str = './raw',
        n_houses: int = 3,
        time_steps: int = 96,
        use_real_topology: bool = True,
        seed: int = 42,
        load_scale: float = 1.0,  # 负荷缩放因子，用于触发拥塞
        pv_scale: float = 1.0     # 光伏缩放因子
    ):
        """
        初始化真实数据环境
        
        Args:
            data_dir: 数据目录
            n_houses: 用户数量（支持数据增强）
            time_steps: 每回合时间步数 (默认96 = 24小时*4)
            use_real_topology: 是否使用真实配电网拓扑
            seed: 随机种子
            load_scale: 负荷缩放因子，大于1会增加负荷以触发拥塞
            pv_scale: 光伏缩放因子
        """
        self.data_dir = data_dir
        self.n_houses = n_houses
        self.time_steps = time_steps
        self.use_real_topology = use_real_topology
        self.load_scale = load_scale
        self.pv_scale = pv_scale
        np.random.seed(seed)
        
        # 加载数据
        self._load_data()
        
        # 初始化环境参数
        self._init_environment()
        
    def _load_data(self):
        """加载所有数据源"""
        # 加载Pecan Street负荷数据（支持数据增强）
        self.load_loader = PecanStreetLoader(self.data_dir)
        load_data = self.load_loader.load(n_households=self.n_houses)
        
        # 使用数据增强后的完整数据
        self.n_houses = load_data['n_households']
        self.households = load_data['households']
        self.load_profile = load_data['load_profile'] * self.load_scale  # 应用负荷缩放
        self.pv_profile = load_data['pv_profile'] * self.pv_scale        # 应用光伏缩放
        self.temperature = load_data['temperature']
        
        # 加载PJM价格数据
        self.price_loader = PJMPriceLoader(self.data_dir)
        price_data = self.price_loader.load()
        self.lmp = price_data['lmp_profile']
        self.congestion = price_data['congestion_profile']
        self.loss = price_data['loss_profile']
        
        # 加载IEEE 33节点拓扑
        if self.use_real_topology:
            self.bus_loader = IEEE33BusLoader(self.data_dir)
            self.bus_data = self.bus_loader.load()
        else:
            self.bus_data = None
            
    def _init_environment(self):
        """初始化环境参数"""
        # 储能参数
        self.storage_capacity = np.random.uniform(10, 20, self.n_houses)  # kWh
        self.storage_power = np.random.uniform(3, 7, self.n_houses)   # kW
        self.storage_efficiency = 0.95
        self.soc_min = 0.2
        self.soc_max = 0.95
        
        # 配电网参数
        if self.bus_data:
            self.base_voltage = 12.66  # kV (IEEE 33节点基准电压)
            self.base_power = 10e3     # kVA
            self.line_resistance = self.bus_data['line_resistance']
            self.line_reactance = self.bus_data['line_reactance']
        else:
            self.base_voltage = 0.22  # kV (低压)
            self.base_power = 10     # kVA
            self.line_resistance = 0.5
            self.line_reactance = 0.3
            
        # 电压限制
        self.voltage_upper = 1.07  # pu
        self.voltage_lower = 0.93  # pu
        
        # 线路容量限制（降低至30kW以触发拥塞）
        self.max_line_capacity = 30.0  # kW
        self.max_line_current = 100  # A
        
        # 当前状态
        self.current_time = 0
        self.soc_states = np.random.uniform(0.3, 0.8, self.n_houses)
        
        # 统计
        self.cumulative_violations = 0
        self.cumulative_overload = 0.0
        
    def reset(self) -> np.ndarray:
        """重置环境"""
        self.current_time = 0
        self.soc_states = np.random.uniform(0.3, 0.8, self.n_houses)
        self.cumulative_violations = 0
        self.cumulative_overload = 0.0
        
        return self._get_observations()
    
    def _get_observations(self) -> np.ndarray:
        """获取观测"""
        observations = np.zeros((self.n_houses, 6))
        
        # 时间 (归一化)
        observations[:, 0] = self.current_time / self.time_steps
        
        # 负荷 (kW -> pu)
        observations[:, 1] = self.load_profile[:, self.current_time] / self.base_power
        
        # 光伏 (kW -> pu)
        observations[:, 2] = self.pv_profile[:, self.current_time] / self.base_power
        
        # SOC
        observations[:, 3] = self.soc_states
        
        # 当前电价 ($/MWh -> 归一化，假设范围0-100)
        observations[:, 4] = self.lmp[self.current_time] / 100.0
        
        # 温度 (归一化，假设范围-10到45度)
        observations[:, 5] = (self.temperature[self.current_time] - 17.5) / 27.5
        
        return observations
    
    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool, Dict]:
        """
        执行动作
        
        Args:
            actions: 储能动作 [n_houses]，正值=放电，负值=充电
            
        Returns:
            obs_next: 下一观测
            rewards: 奖励
            done: 是否结束
            info: 额外信息
        """
        # 限制动作范围
        actions = np.clip(actions, -1, 1)
        
        # 展平动作数组（从 [n_agents, action_dim] 转为 [n_agents]）
        actions = actions.flatten()
        
        # 计算实际充放电功率
        storage_power = actions * self.storage_power  # kW
        
        # 获取当前负荷和光伏
        load_power = self.load_profile[:, self.current_time]  # kW
        pv_power = self.pv_profile[:, self.current_time]       # kW
        
        # 净功率
        net_power = pv_power - load_power + storage_power  # kW
        
        # 更新SOC
        self._update_soc(actions)
        
        # 获取电价
        current_lmp = self.lmp[self.current_time]  # $/MWh
        
        # 计算奖励
        rewards, info = self._calculate_rewards(net_power, storage_power, current_lmp)
        
        # 推进时间
        self.current_time = (self.current_time + 1) % self.time_steps
        
        # 检查结束
        done = (self.current_time == 0)
        
        return self._get_observations(), rewards, done, info
    
    def _update_soc(self, actions: np.ndarray):
        """更新储能SOC"""
        dt = 0.25  # 15分钟 = 0.25小时
        
        for i in range(self.n_houses):
            power = actions[i] * self.storage_power[i]  # kW
            
            if power >= 0:  # 放电
                energy_change = power * dt * self.storage_efficiency  # kWh
            else:  # 充电
                energy_change = power * dt / self.storage_efficiency  # kWh
                
            self.soc_states[i] += energy_change / self.storage_capacity[i]
            self.soc_states[i] = np.clip(self.soc_states[i], self.soc_min, self.soc_max)
    
    def _calculate_rewards(
        self,
        net_power: np.ndarray,
        storage_power: np.ndarray,
        lmp: float
    ) -> Tuple[np.ndarray, Dict]:
        """
        计算奖励 - 优化版（增强全局协调信号）
        
        核心设计原则：
        1. 最大化峰谷套利收益（主要信号）
        2. 惩罚过度充放电（约束）
        3. 惩罚系统拥塞（公地悲剧触发）
        4. 奖励全局协调（新增：鼓励分散用电）
        5. 基于潮流计算的电压和线路约束惩罚
        """
        rewards = np.zeros(self.n_houses)
        info = {
            'voltage_violations': 0,
            'line_overloads': 0,
            'individual_rewards': np.zeros(self.n_houses),
            'system_cost': 0.0,
            'congestion_penalty': 0.0,
            'soc_penalty': 0.0,
            'voltage_penalty': 0.0,
            'coordination_bonus': 0.0,
            'power_factor': 0.0
        }
        
        # 转换电价单位：$/MWh -> $/kWh，并放大100倍以增强信号
        buy_price = (lmp + self.congestion[self.current_time]) / 10  # 放大100倍
        sell_price = lmp * 0.9 / 10  # 放大100倍
        
        # 计算基础收益（峰谷套利）- 适度增强经济信号
        total_economic_reward = 0.0
        for i in range(self.n_houses):
            net_kW = net_power[i]
            
            if net_kW < 0:  # 从电网购电（消耗）
                rewards[i] = net_kW * buy_price * 2.0  # 适度增强（2倍）
            else:  # 向电网售电（收益）
                rewards[i] = net_kW * sell_price * 2.0  # 适度增强（2倍）
            
            info['individual_rewards'][i] = rewards[i]
            total_economic_reward += rewards[i]
        
        info['economic_reward'] = total_economic_reward
        
        # ===== 潮流计算 =====
        total_power = np.sum(net_power)
        pf = 0.9
        voltage = 0.22
        total_current = abs(total_power) / (voltage * pf * np.sqrt(3))
        
        r_eq = 0.1
        x_eq = 0.05
        voltage_drop_pu = (r_eq * total_current * pf + x_eq * total_current * np.sqrt(1-pf**2)) / (voltage * 1000)
        load_voltage_pu = 1.0 - voltage_drop_pu
        
        # 电压越限惩罚
        voltage_penalty = 0.0
        if load_voltage_pu > self.voltage_upper:
            voltage_penalty = -10.0 * (load_voltage_pu - self.voltage_upper) / (1.1 - self.voltage_upper)
            info['voltage_violations'] += 1
        elif load_voltage_pu < self.voltage_lower:
            voltage_penalty = -10.0 * (self.voltage_lower - load_voltage_pu) / (self.voltage_lower - 0.85)
            info['voltage_violations'] += 1
        
        # 电压越限惩罚（降低权重）
        voltage_penalty = 0.0
        if load_voltage_pu > self.voltage_upper:
            voltage_penalty = -3.0 * (load_voltage_pu - self.voltage_upper) / (1.1 - self.voltage_upper)
            info['voltage_violations'] += 1
        elif load_voltage_pu < self.voltage_lower:
            voltage_penalty = -3.0 * (self.voltage_lower - load_voltage_pu) / (self.voltage_lower - 0.85)
            info['voltage_violations'] += 1
        
        rewards += voltage_penalty
        info['voltage_penalty'] = voltage_penalty
        
        # ===== 拥塞惩罚（优化：增强惩罚力度，提前预警）=====
        max_capacity = self.max_line_capacity  # 30kW
        overload_ratio = total_power / max_capacity
        
        congestion_penalty = 0.0
        # 提前预警：当超过80%容量时开始施加惩罚
        if overload_ratio > 0.8:
            # 使用平方惩罚，惩罚随过载程度递增
            excess_ratio = overload_ratio - 0.8
            congestion_penalty = -50.0 * (excess_ratio ** 2)
            
            rewards += congestion_penalty
            info['congestion_penalty'] = congestion_penalty
            if overload_ratio > 1.0:
                info['line_overloads'] += 1
        
        # ===== 全局协调奖励（显著增强）=====
        coordination_bonus = 0.0
        safe_range = 0.7  # 容量的70%作为安全阈值
        
        if overload_ratio < safe_range:
            # 显著增强分散用电奖励
            coordination_bonus = 50.0 * (1 - overload_ratio / safe_range)
            rewards += coordination_bonus
        elif overload_ratio < 0.9:
            # 接近容量但未超载时给予小幅奖励
            coordination_bonus = 20.0 * (1 - overload_ratio)
            rewards += coordination_bonus
        
        # ===== 群体协调奖励（新增）=====
        # 当所有智能体行为协调一致时给予额外奖励
        # 计算充放电行为的一致性
        positive_actions = np.sum(storage_power > 0)
        negative_actions = np.sum(storage_power < 0)
        # 如果大多数智能体采取相同方向的动作（协调充放电），给予奖励
        if positive_actions > 0.7 * self.n_houses or negative_actions > 0.7 * self.n_houses:
            coordination_bonus += 10.0
            rewards += 10.0
        
        info['coordination_bonus'] = coordination_bonus
        
        # 功率因数奖励
        info['power_factor'] = pf
        
        # SOC维持惩罚
        soc_penalty_sum = 0.0
        for i in range(self.n_houses):
            # 增强SOC惩罚
            soc_deviation = abs(self.soc_states[i] - 0.5)
            if soc_deviation > 0.3:
                soc_penalty = -5.0 * (soc_deviation - 0.3)
            else:
                soc_penalty = -2.0 * soc_deviation**2
            rewards[i] += soc_penalty
            soc_penalty_sum += soc_penalty
        
        info['soc_penalty'] = soc_penalty_sum
        
        # 储能动作惩罚
        for i in range(self.n_houses):
            action_penalty = -0.05 * abs(storage_power[i]) / self.storage_power[i]
            rewards[i] += action_penalty
        
        return rewards, info
    
    def get_state_summary(self) -> Dict:
        """获取状态摘要"""
        return {
            'time': self.current_time,
            'total_load': np.sum(self.load_profile[:, self.current_time]),
            'total_pv': np.sum(self.pv_profile[:, self.current_time]),
            'avg_soc': np.mean(self.soc_states),
            'current_lmp': self.lmp[self.current_time],
            'cumulative_violations': self.cumulative_violations,
            'cumulative_overload': self.cumulative_overload
        }


if __name__ == "__main__":
    # 测试数据加载
    print("测试数据加载...")
    
    # 加载Pecan Street数据
    pecan = PecanStreetLoader()
    load_data = pecan.load()
    print(f"Pecan Street: {load_data['n_households']} 个家庭, "
          f"{load_data['n_timesteps']} 个时间步")
    
    # 加载PJM价格数据
    pjm = PJMPriceLoader()
    price_data = pjm.load()
    print(f"PJM价格: {len(price_data['nodes'])} 个节点, "
          f"LMP范围: {price_data['lmp_profile'].min():.2f} - "
          f"{price_data['lmp_profile'].max():.2f} $/MWh")
    
    # 加载IEEE 33节点
    ieee = IEEE33BusLoader()
    bus_data = ieee.load()
    print(f"IEEE 33节点: {bus_data['n_nodes']} 个节点, "
          f"负荷节点: {len(bus_data['load_nodes'])}")
    
    # 测试真实数据环境
    print("\n测试真实数据环境...")
    env = RealDataEnvironment(n_houses=3, time_steps=96)
    obs = env.reset()
    print(f"观测形状: {obs.shape}")
    
    actions = np.random.uniform(-0.5, 0.5, 3)
    next_obs, rewards, done, info = env.step(actions)
    print(f"奖励: {rewards}")
    print(f"状态摘要: {env.get_state_summary()}")
    
    print("\n数据加载测试完成!")
