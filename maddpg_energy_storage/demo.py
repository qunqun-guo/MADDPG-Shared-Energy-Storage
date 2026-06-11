"""
简单演示脚本

无需训练即可运行，展示：
1. 环境工作原理
2. 公地悲剧现象
3. MADDPG智能体基本行为
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(__file__))

from environment import PowerGridEnvironment, TragedyOfCommonsEnv
from maddpg import MADDPGAgent


def demo_environment():
    """演示环境工作原理"""
    print("=" * 60)
    print("演示1: 电网环境工作原理")
    print("=" * 60)
    
    # 创建环境
    env = PowerGridEnvironment(n_houses=5, time_steps=24)
    
    # 重置环境
    obs = env.reset()
    print(f"\n初始观测形状: {obs.shape}")
    print(f"观测维度说明: [时间, 负荷, 光伏, SOC, 距离因子]")
    print(f"\n初始状态:")
    print(f"  - 当前时间: {env.current_time}h")
    print(f"  - 储能SOC: {env.soc_states}")
    
    # 模拟一步
    actions = np.random.uniform(-0.5, 0.5, env.n_houses)
    next_obs, rewards, done, info = env.step(actions)
    
    print(f"\n执行动作后:")
    print(f"  - 奖励: {rewards}")
    print(f"  - 电压违规数: {info.get('voltage_violations', 0)}")
    print(f"  - 线路过载数: {info.get('line_overloads', 0)}")
    
    # 绘制日负荷曲线
    print("\n绘制日负荷和光伏曲线...")
    
    hours = np.arange(24)
    total_load = np.array([
        np.sum(env.house_load_ratings * env.load_profile[t]) 
        for t in range(24)
    ]) / 1000
    
    total_pv = np.array([
        np.sum(env.house_pv_ratings * env.pv_profile[t]) 
        for t in range(24)
    ]) / 1000
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # 负荷曲线
    ax1.fill_between(hours, total_load, alpha=0.3, color='blue')
    ax1.plot(hours, total_load, 'b-', linewidth=2)
    ax1.set_xlabel('时间 (h)')
    ax1.set_ylabel('功率 (kW)')
    ax1.set_title('日负荷曲线')
    ax1.grid(True, alpha=0.3)
    
    # 光伏曲线
    ax2.fill_between(hours, total_pv, alpha=0.3, color='orange')
    ax2.plot(hours, total_pv, 'orange', linewidth=2)
    ax2.set_xlabel('时间 (h)')
    ax2.set_ylabel('功率 (kW)')
    ax2.set_title('日光伏出力曲线')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('demo_load_pv.png')
    print("已保存: demo_load_pv.png")
    plt.close()


def demo_tragedy_of_commons():
    """演示公地悲剧现象"""
    print("\n" + "=" * 60)
    print("演示2: 公地悲剧2.0现象")
    print("=" * 60)
    
    # 创建高渗透率场景
    env = TragedyOfCommonsEnv(
        n_houses=10,
        scenario='congestion',
        time_steps=24,
        seed=123
    )
    
    # 模拟"无协调"的情况 - 所有用户同时做出贪婪决策
    print("\n模拟场景: 所有用户同时贪婪充放电（无协调）")
    
    obs = env.reset()
    total_violations = 0
    total_overloads = 0
    
    for t in range(24):
        # 贪婪策略：午间充电，晚间放电
        if 10 <= t <= 14:
            actions = -0.8 * np.ones(env.n_houses)  # 午间充电
        elif 18 <= t <= 21:
            actions = 0.8 * np.ones(env.n_houses)   # 晚间放电
        else:
            actions = np.zeros(env.n_houses)
        
        obs, rewards, done, info = env.step(actions)
        total_violations += info.get('voltage_violations', 0)
        total_overloads += info.get('line_overloads', 0)
        
        if t in [12, 19]:  # 记录关键时间点
            print(f"  时间 {t}h: 奖励={np.sum(rewards):.2f}, "
                  f"电压违规={info.get('voltage_violations', 0)}, "
                  f"过载={info.get('line_overloads', 0)}")
    
    print(f"\n累计结果:")
    print(f"  - 总电压违规次数: {total_violations}")
    print(f"  - 总线路过载次数: {total_overloads}")
    print(f"  - 公地悲剧指标: {env.get_tragedy_report()}")
    
    # 绘制电压分布
    print("\n绘制电压越限情况...")
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # 模拟不同渗透率下的电压
    penetrations = [1.0, 1.5, 2.0, 2.5]
    x = np.arange(env.n_houses)
    width = 0.2
    
    for i, pen in enumerate(penetrations):
        # 简化电压计算
        base_voltage = 1.0 - 0.05 * x / env.n_houses
        voltage_increase = 0.05 * pen * (1 - x / env.n_houses)
        voltages = base_voltage + voltage_increase
        
        offset = width * i
        ax.bar(x + offset, voltages, width, label=f'渗透率 {pen}')
    
    ax.axhline(y=env.V_upper, color='r', linestyle='--', linewidth=2, label='电压上限')
    ax.axhline(y=env.V_lower, color='r', linestyle='--', linewidth=2, label='电压下限')
    ax.set_xlabel('用户编号')
    ax.set_ylabel('电压 (pu)')
    ax.set_title('不同光伏渗透率下的电压分布')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('demo_voltage_tragedy.png')
    print("已保存: demo_voltage_tragedy.png")
    plt.close()


def demo_maddpg_agent():
    """演示MADDPG智能体"""
    print("\n" + "=" * 60)
    print("演示3: MADDPG智能体基本行为")
    print("=" * 60)
    
    # 创建环境
    env = PowerGridEnvironment(n_houses=3, time_steps=24)
    obs = env.reset()
    
    # 创建智能体
    agents = []
    for i in range(3):
        agent = MADDPGAgent(
            agent_id=i,
            obs_dim=5,
            action_dim=1,
            n_agents=3
        )
        agents.append(agent)
    
    print(f"\n创建了 {len(agents)} 个MADDPG智能体")
    print(f"每个智能体包含: Actor, Target Actor, Critic, Target Critic")
    
    # 测试选择动作
    print("\n测试动作选择:")
    all_actions = []
    for i, agent in enumerate(agents):
        action = agent.select_action(obs[i], noise_weight=0.1)
        all_actions.append(action)
        print(f"  智能体 {i}: 动作={action[0]:.3f}")
    
    # 模拟几步
    print("\n模拟多步交互:")
    for step in range(5):
        actions = [agent.select_action(obs[i], noise_weight=0.1) for i, agent in enumerate(agents)]
        actions = np.array(actions).flatten()
        
        obs, rewards, done, info = env.step(actions)
        
        print(f"  Step {step + 1}: 动作={actions}, 奖励={np.sum(rewards):.2f}")
        
        if done:
            break
    
    print("\n智能体网络结构:")
    print(f"  Actor输入维度: 5 (观测)")
    print(f"  Actor输出维度: 1 (动作)")
    print(f"  Critic输入维度: 5*3 + 1*3 = 18 (全局观测+全局动作)")


def demo_nash_bargaining_failure():
    """演示纳什谈判解失效"""
    print("\n" + "=" * 60)
    print("演示4: 纳什谈判解失效场景")
    print("=" * 60)
    
    print("""
    纳什谈判解失效的几种情况:
    
    1. 合作剩余的物理不可行性
       - 两个储能用户同时放电调峰，可能导致线路过载
       - "1+1 < 2" 的情况
    
    2. 威胁点失稳
       - 用户的不合作点(自私的峰谷套利)本身会改变电网状态
       - 影响其他用户的威胁点
    
    3. 信息不对称
       - 用户有私有信息，可能虚报以提高分配份额
       - 导致谈判收敛到无效解
    
    4. 搭便车问题
       - 未参与谈判的用户也能从系统稳定中获益
       - 削弱了合作动机
    
    5. 从合作博弈退化为非合作博弈
       - 资源密集接入时，博弈变为零和博弈
       - 线路容量饱和时，多发电意味着他人少发电
    """)


def run_demo():
    """运行所有演示"""
    print("\n" + "=" * 60)
    print("MADDPG共享储能系统 - 简单演示")
    print("=" * 60)
    print("""
    本演示展示:
    1. 电网环境的工作原理
    2. 公地悲剧2.0现象
    3. MADDPG智能体的基本行为
    4. 纳什谈判解失效的场景
    """)
    
    try:
        demo_environment()
        demo_tragedy_of_commons()
        demo_maddpg_agent()
        demo_nash_bargaining_failure()
        
        print("\n" + "=" * 60)
        print("演示完成!")
        print("=" * 60)
        print("""
        生成的文件:
        - demo_load_pv.png: 日负荷和光伏曲线
        - demo_voltage_tragedy.png: 公地悲剧电压越限图
        
        运行完整训练:
        python train.py --n_episodes 500 --n_houses 10
        
        查看帮助:
        python train.py --help
        """)
        
    except Exception as e:
        print(f"\n演示过程出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    run_demo()
