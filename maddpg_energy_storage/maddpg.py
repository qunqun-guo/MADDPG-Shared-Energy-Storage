"""
MADDPG (Multi-Agent Deep Deterministic Policy Gradient) 算法实现

基于论文中的描述：
- 集中式训练：训练时使用全局信息和中心化Critic
- 分布式执行：执行时每个智能体只依赖自己的局部观测

算法核心：
- Actor-Critic架构
- 确定性策略
- 中心化Critic + 去中心化Actor
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import List, Dict, Tuple, Optional
import copy
import os

# 检查CUDA可用性并设置设备
if torch.cuda.is_available():
    # 优先使用CUDA 12.8
    cuda_version = torch.version.cuda
    print(f"CUDA版本: {cuda_version}")
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"使用设备: {device}")


class OUNoise:
    """
    Ornstein-Uhlenbeck噪声，用于时序相关的探索
    
    论文描述：在探索策略时为每个确定性策略添加时序相关的探索噪声
    """
    
    def __init__(self, size: int, mu: float = 0.0, theta: float = 0.15, sigma: float = 0.2):
        """
        初始化OU噪声
        
        Args:
            size: 噪声维度
            mu: 噪声均值
            theta: 回归速率
            sigma: 噪声强度
        """
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.size = size
        self.state = np.ones(size) * self.mu
        
    def reset(self):
        """重置噪声状态"""
        self.state = np.ones(self.size) * self.mu
        
    def sample(self) -> np.ndarray:
        """采样噪声"""
        dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(self.size)
        self.state += dx
        return self.state


class ReplayBuffer:
    """
    经验回放池
    
    存储元组 (obs, actions, rewards, next_obs, dones)
    用于离策略学习
    """
    
    def __init__(self, capacity: int, n_agents: int, obs_dim: int, action_dim: int):
        """
        初始化经验回放池
        
        Args:
            capacity: 容量
            n_agents: 智能体数量
            obs_dim: 观测维度
            action_dim: 动作维度
        """
        self.capacity = capacity
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.buffer = []
        self.position = 0
        
    def push(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        dones: np.ndarray
    ):
        """
        添加经验到回放池
        
        Args:
            obs: 所有智能体的观测 [n_agents, obs_dim]
            actions: 所有智能体的动作 [n_agents, action_dim]
            rewards: 所有智能体的奖励 [n_agents]
            next_obs: 下一观测 [n_agents, obs_dim]
            dones: 终止标志 [n_agents]
        """
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
            
        self.buffer[self.position] = (obs, actions, rewards, next_obs, dones)
        self.position = (self.position + 1) % self.capacity
        
    def sample(self, batch_size: int) -> Tuple:
        """
        采样 batch_size 批经验
        
        Returns:
            obs: [batch_size, n_agents, obs_dim]
            actions: [batch_size, n_agents, action_dim]
            rewards: [batch_size, n_agents]
            next_obs: [batch_size, n_agents, obs_dim]
            dones: [batch_size, n_agents]
        """
        batch = np.random.choice(len(self.buffer), batch_size, replace=False)
        
        obs_batch = []
        actions_batch = []
        rewards_batch = []
        next_obs_batch = []
        dones_batch = []
        
        for idx in batch:
            obs, actions, rewards, next_obs, dones = self.buffer[idx]
            obs_batch.append(obs)
            actions_batch.append(actions)
            rewards_batch.append(rewards)
            next_obs_batch.append(next_obs)
            dones_batch.append(dones)
            
        return (
            np.array(obs_batch),
            np.array(actions_batch),
            np.array(rewards_batch),
            np.array(next_obs_batch),
            np.array(dones_batch)
        )
    
    def __len__(self):
        return len(self.buffer)


class ActorNetwork(nn.Module):
    """
    执行者网络 (Actor Network)
    
    输入：局部观测
    输出：确定性动作
    """
    
    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: List[int] = [256, 256]):
        """
        初始化Actor网络
        
        Args:
            obs_dim: 观测维度
            action_dim: 动作维度
            hidden_dims: 隐藏层维度
        """
        super(ActorNetwork, self).__init__()
        
        layers = []
        input_dim = obs_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
            
        self.feature_layer = nn.Sequential(*layers)
        self.output_layer = nn.Linear(input_dim, action_dim)
        self.output_layer.weight.data.uniform_(-3e-3, 3e-3)
        self.output_layer.bias.data.uniform_(-3e-3, 3e-3)
        
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            obs: 观测 [batch_size, obs_dim] 或 [obs_dim]
            
        Returns:
            action: 动作 [batch_size, action_dim] 或 [action_dim]
        """
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
            
        x = self.feature_layer(obs)
        action = torch.tanh(self.output_layer(x))
        
        if action.shape[0] == 1:
            action = action.squeeze(0)
            
        return action


class CriticNetwork(nn.Module):
    """
    批判者网络 (Critic Network)
    
    输入：全局状态 + 所有智能体的联合动作
    输出：状态-动作价值Q值
    
    论文描述：Critic拥有"上帝视角"，可以观察到所有智能体的联合动作和全局状态信息
    """
    
    def __init__(self, obs_dim: int, action_dim: int, n_agents: int, hidden_dims: List[int] = [256, 256]):
        """
        初始化Critic网络
        
        Args:
            obs_dim: 单个智能体的观测维度
            action_dim: 单个智能体的动作维度
            n_agents: 智能体数量
            hidden_dims: 隐藏层维度
        """
        super(CriticNetwork, self).__init__()
        
        # 全局观测维度 = 单个观测维度 * 智能体数量
        global_obs_dim = obs_dim * n_agents
        # 全局动作维度 = 单个动作维度 * 智能体数量
        global_action_dim = action_dim * n_agents
        
        layers = []
        input_dim = global_obs_dim + global_action_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
            
        self.feature_layer = nn.Sequential(*layers)
        self.output_layer = nn.Linear(input_dim, 1)
        self.output_layer.weight.data.uniform_(-3e-3, 3e-3)
        self.output_layer.bias.data.uniform_(-3e-3, 3e-3)
        
    def forward(self, global_obs: torch.Tensor, global_actions: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            global_obs: 全局观测 [batch_size, n_agents * obs_dim]
            global_actions: 全局动作 [batch_size, n_agents * action_dim]
            
        Returns:
            q_value: Q值 [batch_size, 1]
        """
        if global_obs.dim() == 1:
            global_obs = global_obs.unsqueeze(0)
            global_actions = global_actions.unsqueeze(0)
            
        x = torch.cat([global_obs, global_actions], dim=-1)
        x = self.feature_layer(x)
        q_value = self.output_layer(x)
        
        return q_value


class MADDPGAgent:
    """
    MADDPG智能体
    
    为每个智能体维护：
    - Actor网络 (执行)
    - Target Actor网络 (稳定学习)
    - Critic网络 (中心化评估)
    - Target Critic网络 (计算TD目标)
    """
    
    def __init__(
        self,
        agent_id: int,
        obs_dim: int,
        action_dim: int,
        n_agents: int,
        actor_lr: float = 1e-4,
        critic_lr: float = 1e-3,
        gamma: float = 0.95,
        tau: float = 0.01,
        hidden_dims: List[int] = [256, 256]
    ):
        """
        初始化MADDPG智能体
        
        Args:
            agent_id: 智能体ID
            obs_dim: 观测维度
            action_dim: 动作维度
            n_agents: 总智能体数量
            actor_lr: Actor学习率
            critic_lr: Critic学习率
            gamma: 折扣因子
            tau: 软更新参数
            hidden_dims: 隐藏层维度
        """
        self.agent_id = agent_id
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_agents = n_agents
        self.gamma = gamma
        self.tau = tau
        
        # 创建网络
        self.actor = ActorNetwork(obs_dim, action_dim, hidden_dims).to(device)
        self.target_actor = ActorNetwork(obs_dim, action_dim, hidden_dims).to(device)
        self.critic = CriticNetwork(obs_dim, action_dim, n_agents, hidden_dims).to(device)
        self.target_critic = CriticNetwork(obs_dim, action_dim, n_agents, hidden_dims).to(device)
        
        # 复制参数到目标网络
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())
        
        # 优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)
        
        # 噪声
        self.noise = OUNoise(action_dim)
        
    def select_action(self, obs: np.ndarray, noise_weight: float = 0.1) -> np.ndarray:
        """
        选择动作（分布式执行）
        
        Args:
            obs: 局部观测 [obs_dim]
            noise_weight: 噪声权重
            
        Returns:
            action: 动作 [action_dim]
        """
        obs_tensor = torch.FloatTensor(obs).to(device)
        action = self.actor(obs_tensor).cpu().detach().numpy()
        
        # 添加探索噪声
        noise = self.noise.sample() * noise_weight
        action = np.clip(action + noise, -1, 1)
        
        return action
    
    def update(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        global_obs: np.ndarray,
        global_actions: np.ndarray,
        next_global_obs: np.ndarray,
        next_global_actions: np.ndarray,
        dones: np.ndarray
    ) -> Dict[str, float]:
        """
        更新网络
        
        Args:
            obs: 当前观测
            action: 当前动作
            reward: 奖励
            next_obs: 下一观测
            global_obs: 全局观测
            global_actions: 全局动作
            next_global_obs: 下一全局观测
            next_global_actions: 下一全局动作
            dones: 终止标志
            
        Returns:
            loss_dict: 损失字典
        """
        # 转换为张量
        obs_tensor = torch.FloatTensor(obs).to(device)
        action_tensor = torch.FloatTensor(action).to(device)
        reward_tensor = torch.FloatTensor(reward).to(device)  # 直接转换为张量
        next_obs_tensor = torch.FloatTensor(next_obs).to(device)
        global_obs_tensor = torch.FloatTensor(global_obs).to(device)
        global_actions_tensor = torch.FloatTensor(global_actions).to(device)
        next_global_obs_tensor = torch.FloatTensor(next_global_obs).to(device)
        next_global_actions_tensor = torch.FloatTensor(next_global_actions).to(device)
        dones_tensor = torch.FloatTensor(dones).to(device)
        
        # ========== 更新Critic ==========
        # 计算目标Q值
        with torch.no_grad():
            # 目标动作（从目标Actor得到）
            next_actions = self.target_actor(next_obs_tensor)
            
            # 构建下一全局动作（所有智能体的下一动作）
            # 这里需要从next_global_actions中替换当前智能体的动作
            next_global_actions_for_critic = next_global_actions_tensor.clone()
            start_idx = self.agent_id * self.action_dim
            end_idx = start_idx + self.action_dim
            next_global_actions_for_critic[:, start_idx:end_idx] = next_actions
            
            target_q = self.target_critic(next_global_obs_tensor, next_global_actions_for_critic)
            target_q = reward_tensor.unsqueeze(1) + (1 - dones_tensor.unsqueeze(1)) * self.gamma * target_q
            
        # 当前Q值
        current_q = self.critic(global_obs_tensor, global_actions_tensor)
        
        # Critic损失
        critic_loss = F.mse_loss(current_q, target_q)
        
        # 更新Critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.2)  # 降低裁剪阈值
        self.critic_optimizer.step()
        
        # ========== 更新Actor ==========
        # 使用本地观测计算策略梯度
        policy_action = self.actor(obs_tensor)
        
        # 构建当前全局动作
        current_global_actions = global_actions_tensor.clone()
        current_global_actions[:, start_idx:end_idx] = policy_action
        
        # Actor损失（最大化Critic评价）
        actor_loss = -self.critic(global_obs_tensor, current_global_actions).mean()
        
        # 更新Actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.2)  # 降低裁剪阈值
        self.actor_optimizer.step()
        
        return {
            'actor_loss': actor_loss.item(),
            'critic_loss': critic_loss.item()
        }
    
    def soft_update(self):
        """软更新目标网络"""
        for target_param, param in zip(
            self.target_actor.parameters(),
            self.actor.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
            
        for target_param, param in zip(
            self.target_critic.parameters(),
            self.critic.parameters()
        ):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'target_actor': self.target_actor.state_dict(),
            'target_critic': self.target_critic.state_dict()
        }, path)
        
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.target_actor.load_state_dict(checkpoint['target_actor'])
        self.target_critic.load_state_dict(checkpoint['target_critic'])


class CentralizedCoordinator:
    """
    集中式协调器
    
    为多智能体系统提供全局协调信号，帮助解决公地悲剧问题
    
    功能：
    1. 收集所有智能体的状态
    2. 检测潜在的拥塞风险
    3. 生成协调信号指导智能体行为
    4. 实现公平分配策略
    """
    
    def __init__(self, n_agents: int, max_capacity: float = 30.0):
        """
        初始化协调器
        
        Args:
            n_agents: 智能体数量
            max_capacity: 系统最大容量（kW）
        """
        self.n_agents = n_agents
        self.max_capacity = max_capacity
        self.coordination_history = []
        
    def get_coordination_signal(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        soc_states: np.ndarray
    ) -> np.ndarray:
        """
        获取协调信号
        
        Args:
            observations: 所有智能体的观测
            actions: 所有智能体的动作
            soc_states: 所有智能体的SOC状态
            
        Returns:
            coordination_signals: 协调信号数组，每个智能体一个信号
        """
        # 计算当前总功率需求
        total_power_demand = np.sum(actions)
        
        # 计算平均SOC
        avg_soc = np.mean(soc_states)
        
        # 计算拥塞风险
        congestion_risk = total_power_demand / self.max_capacity
        
        # 生成协调信号
        coordination_signals = np.zeros(self.n_agents)
        
        if congestion_risk > 0.8:
            # 高拥塞风险：需要协调
            # 1. 识别哪些智能体可以调整
            for i in range(self.n_agents):
                # 如果智能体SOC较高且正在放电，建议减少放电
                if soc_states[i] > 0.6 and actions[i] > 0:
                    coordination_signals[i] = -0.3  # 减少放电
                # 如果智能体SOC较低且正在充电，建议减少充电
                elif soc_states[i] < 0.4 and actions[i] < 0:
                    coordination_signals[i] = 0.3   # 减少充电
                    
        elif congestion_risk < 0.5:
            # 低拥塞风险：鼓励优化
            for i in range(self.n_agents):
                # 如果SOC较低，鼓励充电
                if soc_states[i] < 0.3:
                    coordination_signals[i] = -0.2  # 鼓励充电
                # 如果SOC较高，鼓励放电
                elif soc_states[i] > 0.7:
                    coordination_signals[i] = 0.2   # 鼓励放电
                    
        # 记录历史
        self.coordination_history.append({
            'congestion_risk': congestion_risk,
            'avg_soc': avg_soc,
            'total_power': total_power_demand
        })
        
        return coordination_signals
    
    def reset(self):
        """重置协调器状态"""
        self.coordination_history = []


class MADDPGTrainer:
    """
    MADDPG训练器
    
    管理所有智能体的训练过程
    """
    
    def __init__(
        self,
        n_agents: int,
        obs_dim: int,
        action_dim: int,
        buffer_capacity: int = 100000,
        batch_size: int = 256,
        actor_lr: float = 2e-5,  # 降低学习率防止震荡
        critic_lr: float = 5e-4,  # 降低学习率
        gamma: float = 0.95,
        tau: float = 0.01,
        update_interval: int = 100,  # 增加更新间隔提高稳定性
        save_dir: str = './checkpoints',
        noise_scale: float = 0.2,  # 适当提高初始噪声
        noise_decay: float = 0.999,  # 更慢的噪声衰减
        min_noise: float = 0.05  # 保持较高的最小噪声以维持探索
    ):
        """
        初始化训练器
        
        Args:
            n_agents: 智能体数量
            obs_dim: 观测维度
            action_dim: 动作维度
            buffer_capacity: 经验回放池容量
            batch_size: 批次大小
            actor_lr: Actor学习率
            critic_lr: Critic学习率
            gamma: 折扣因子
            tau: 软更新参数
            update_interval: 更新间隔（步数）
            save_dir: 保存目录
            noise_scale: 初始噪声缩放因子
            noise_decay: 噪声衰减率
            min_noise: 最小噪声（保持持续探索）
        """
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.batch_size = batch_size
        self.update_interval = update_interval
        self.save_dir = save_dir
        self.noise_scale = noise_scale
        self.noise_decay = noise_decay
        self.min_noise = min_noise
        self.current_noise_scale = noise_scale
        
        # 创建经验回放池
        self.replay_buffer = ReplayBuffer(
            buffer_capacity, n_agents, obs_dim, action_dim
        )
        
        # 创建智能体
        self.agents = []
        for i in range(n_agents):
            agent = MADDPGAgent(
                agent_id=i,
                obs_dim=obs_dim,
                action_dim=action_dim,
                n_agents=n_agents,
                actor_lr=actor_lr,
                critic_lr=critic_lr,
                gamma=gamma,
                tau=tau
            )
            self.agents.append(agent)
            
        # 训练统计
        self.total_steps = 0
        self.episode_count = 0
        self.training_history = {
            'episode_rewards': [],
            'episode_lengths': [],
            'actor_losses': [],
            'critic_losses': [],
            'violations': [],
            'tragedy_metrics': []
        }
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
    def add_experience(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        dones: np.ndarray
    ):
        """添加经验到回放池"""
        self.replay_buffer.push(obs, actions, rewards, next_obs, dones)
        
    def train_step(self) -> Dict[str, float]:
        """
        执行一次训练步骤
        
        Returns:
            loss_dict: 损失统计
        """
        self.total_steps += 1  # 每次调用都增加，确保更新间隔正常工作
        
        if len(self.replay_buffer) < self.batch_size:
            return {}
            
        # 采样经验
        obs_batch, actions_batch, rewards_batch, next_obs_batch, dones_batch = \
            self.replay_buffer.sample(self.batch_size)
            
        # 转换形状
        # obs_batch: [batch_size, n_agents, obs_dim]
        # actions_batch: [batch_size, n_agents, action_dim]
        # rewards_batch: [batch_size, n_agents]
        # next_obs_batch: [batch_size, n_agents, obs_dim]
        # dones_batch: [batch_size, n_agents]
        
        # 构建全局观测和动作
        global_obs = obs_batch.reshape(self.batch_size, -1)
        global_actions = actions_batch.reshape(self.batch_size, -1)
        next_global_obs = next_obs_batch.reshape(self.batch_size, -1)
        
        # 构建下一全局动作（初始化为零）
        next_global_actions = np.zeros((self.batch_size, self.n_agents * self.action_dim))
        
        # 更新每个智能体
        loss_dict = {'actor_loss': 0, 'critic_loss': 0}
        
        # 首先计算所有智能体的下一动作
        for i, agent in enumerate(self.agents):
            next_obs_i = next_obs_batch[:, i, :]  # [batch_size, obs_dim]
            with torch.no_grad():
                next_obs_tensor = torch.FloatTensor(next_obs_i).to(device)
                next_policy_actions = agent.target_actor(next_obs_tensor).cpu().numpy()
                next_global_actions[:, i * self.action_dim:(i + 1) * self.action_dim] = next_policy_actions
        
        for i, agent in enumerate(self.agents):
            # 获取当前智能体的观测和动作
            obs_i = obs_batch[:, i, :]  # [batch_size, obs_dim]
            action_i = actions_batch[:, i, :]  # [batch_size, action_dim]
            reward_i = rewards_batch[:, i]  # [batch_size]
            next_obs_i = next_obs_batch[:, i, :]  # [batch_size, obs_dim]
            done_i = dones_batch  # [batch_size] - done是全局的，不是每个智能体单独的
            
            # 构建当前智能体执行的动作（用于Critic）
            actions_for_critic = actions_batch.copy()
            # 使用Actor的动作替换
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs_i).to(device)
                policy_actions = agent.actor(obs_tensor).cpu().numpy()
                actions_for_critic[:, i, :] = policy_actions
                
            global_actions_for_critic = actions_for_critic.reshape(self.batch_size, -1)
            
            # 更新智能体（使用批量数据）
            losses = agent.update(
                obs_i,  # [batch_size, obs_dim]
                action_i,  # [batch_size, action_dim]
                reward_i,  # [batch_size]
                next_obs_i,  # [batch_size, obs_dim]
                global_obs,  # [batch_size, n_agents * obs_dim]
                global_actions_for_critic,  # [batch_size, n_agents * action_dim]
                next_global_obs,  # [batch_size, n_agents * obs_dim]
                next_global_actions,  # [batch_size, n_agents * action_dim]
                done_i  # [batch_size]
            )
            
            loss_dict['actor_loss'] += losses.get('actor_loss', 0)
            loss_dict['critic_loss'] += losses.get('critic_loss', 0)
            
        # 软更新目标网络
        for agent in self.agents:
            agent.soft_update()
            
        self.total_steps += 1
        
        return loss_dict
    
    def train(
        self,
        env,
        n_episodes: int,
        max_steps_per_episode: int = 100,
        eval_interval: int = 10,
        save_interval: int = 500
    ) -> Dict:
        """
        训练循环
        
        Args:
            env: 环境
            n_episodes: 训练回合数
            max_steps_per_episode: 每回合最大步数
            eval_interval: 评估间隔
            save_interval: 保存间隔
            
        Returns:
            training_history: 训练历史
        """
        print("开始训练...")
        print(f"智能体数量: {self.n_agents}")
        print(f"每回合最大步数: {max_steps_per_episode}")
        print(f"初始噪声缩放: {self.noise_scale}")
        print(f"噪声衰减率: {self.noise_decay}")
        print("-" * 50)
        
        for episode in range(n_episodes):
            # 重置环境
            obs = env.reset()
            episode_reward = 0
            episode_losses = []
            violation_count = 0
            
            for step in range(max_steps_per_episode):
                # 选择动作（使用衰减的噪声）
                actions = []
                for i, agent in enumerate(self.agents):
                    action = agent.select_action(obs[i], noise_weight=self.current_noise_scale)
                    actions.append(action)
                actions = np.array(actions)
                
                # 执行动作
                next_obs, rewards, done, info = env.step(actions)
                
                # 添加经验
                done_float = float(done) if isinstance(done, bool) else done.astype(float)
                self.add_experience(obs, actions, rewards, next_obs, done_float)
                
                # 训练：每update_interval步更新一次（基于当前回合步数）
                if step % self.update_interval == 0 and len(self.replay_buffer) >= self.batch_size:
                    losses = self.train_step()
                    episode_losses.append(losses)
                
                # 更新
                obs = next_obs
                episode_reward += np.sum(rewards)
                violation_count += info.get('voltage_violations', 0) + info.get('line_overloads', 0)
                
                if done:
                    break
                    
            # 记录统计
            self.episode_count += 1
            self.training_history['episode_rewards'].append(episode_reward)
            self.training_history['episode_lengths'].append(step + 1)
            self.training_history['violations'].append(violation_count)
            
            if episode_losses:
                avg_actor_loss = np.mean([l.get('actor_loss', 0) for l in episode_losses])
                avg_critic_loss = np.mean([l.get('critic_loss', 0) for l in episode_losses])
                self.training_history['actor_losses'].append(avg_actor_loss)
                self.training_history['critic_losses'].append(avg_critic_loss)
            
            # 打印进度
            if (episode + 1) % eval_interval == 0:
                avg_reward = np.mean(self.training_history['episode_rewards'][-eval_interval:])
                avg_violations = np.mean(self.training_history['violations'][-eval_interval:])
                print(f"Episode {episode + 1}/{n_episodes} | "
                      f"Avg Reward: {avg_reward:.2f} | "
                      f"Avg Violations: {avg_violations:.2f} | "
                      f"Steps: {self.total_steps}")
                
            # 保存模型
            if (episode + 1) % save_interval == 0:
                self.save_all(f"{self.save_dir}/maddpg_episode_{episode + 1}.pt")
            
            # 噪声衰减（使用最小噪声限制）
            self.current_noise_scale = max(self.min_noise, self.current_noise_scale * self.noise_decay)
            
        print("训练完成!")
        return self.training_history
    
    def save_all(self, path: str):
        """保存所有智能体"""
        for i, agent in enumerate(self.agents):
            agent_path = path.replace('.pt', f'_agent_{i}.pt')
            agent.save(agent_path)
        print(f"模型已保存到 {path}")
        
    def load_all(self, path: str):
        """加载所有智能体"""
        for i, agent in enumerate(self.agents):
            agent_path = path.replace('.pt', f'_agent_{i}.pt')
            if os.path.exists(agent_path):
                agent.load(agent_path)
        print(f"模型已加载")


def test_maddpg():
    """测试MADDPG实现"""
    from environment import PowerGridEnvironment
    
    # 创建环境
    env = PowerGridEnvironment(n_houses=3, time_steps=24)
    
    # 创建训练器
    trainer = MADDPGTrainer(
        n_agents=3,
        obs_dim=5,
        action_dim=1,
        buffer_capacity=1000,
        batch_size=32
    )
    
    # 测试数据
    obs = env.reset()
    print(f"观测形状: {obs.shape}")
    
    # 选择动作
    actions = []
    for i, agent in enumerate(trainer.agents):
        action = agent.select_action(obs[i])
        actions.append(action)
    actions = np.array(actions)
    print(f"动作形状: {actions.shape}")
    
    # 执行一步
    next_obs, rewards, done, info = env.step(actions)
    print(f"奖励: {rewards}")
    
    # 添加经验
    trainer.add_experience(obs, actions, rewards, next_obs, done.astype(float))
    
    print("MADDPG测试通过!")


if __name__ == "__main__":
    test_maddpg()
