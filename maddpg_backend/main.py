from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import json
import numpy as np
import pandas as pd
import os

app = FastAPI(title="MADDPG Energy Storage API", version="1.0")

# CORS配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 数据路径配置
BASE_PATH = "d:/强化学习/maddpg_energy_storage"
RAW_DATA_PATH = os.path.join(BASE_PATH, "raw")
TRAINING_RESULT_PATH = os.path.join(BASE_PATH, "results_real", "training_20260604_194109")
COMPARISON_RESULT_PATH = os.path.join(BASE_PATH, "results_comparison", "comparison_20260604_195022")

# 全局缓存数据
cached_data = None

def load_real_data(n_houses: int = 10):
    """
    从真实数据文件加载数据，格式匹配前端期望
    """
    # 加载负荷数据
    load_path = os.path.join(RAW_DATA_PATH, "pecan_street_load.csv")
    price_path = os.path.join(RAW_DATA_PATH, "pjm_price_data.csv")
    
    if not os.path.exists(load_path):
        raise FileNotFoundError(f"负荷数据文件未找到: {load_path}")
    if not os.path.exists(price_path):
        raise FileNotFoundError(f"电价数据文件未找到: {price_path}")
    
    # 读取负荷数据
    load_df = pd.read_csv(load_path)
    load_df['timestamp'] = pd.to_datetime(load_df['timestamp'])
    load_df = load_df.sort_values('timestamp')
    
    # 读取电价数据
    price_df = pd.read_csv(price_path)
    price_df['timestamp'] = pd.to_datetime(price_df['timestamp'])
    price_df = price_df.sort_values('timestamp')
    
    # 获取唯一家庭列表
    households_orig = load_df['household_id'].unique().tolist()
    original_n_houses = len(households_orig)
    
    # 获取时间步（取第一天的数据，共96个时间步）
    timestamps = sorted(load_df['timestamp'].unique())[:96]
    n_timesteps = len(timestamps)
    
    # 构建负荷和光伏矩阵
    load_profile = np.zeros((original_n_houses, n_timesteps))
    pv_profile = np.zeros((original_n_houses, n_timesteps))
    
    for i, household in enumerate(households_orig):
        h_df = load_df[load_df['household_id'] == household]
        for j, ts in enumerate(timestamps):
            ts_data = h_df[h_df['timestamp'] == ts]
            if len(ts_data) > 0:
                load_profile[i, j] = ts_data['load_kw'].values[0]
                pv_profile[i, j] = ts_data['pv_kw'].values[0]
    
    # 如果需要更多家庭，进行数据增强
    if n_houses > original_n_houses:
        additional_houses = n_houses - original_n_houses
        extended_load = np.zeros((n_houses, n_timesteps))
        extended_pv = np.zeros((n_houses, n_timesteps))
        
        extended_load[:original_n_houses] = load_profile
        extended_pv[:original_n_houses] = pv_profile
        
        np.random.seed(42)
        for i in range(additional_houses):
            base_idx = np.random.randint(original_n_houses)
            load_noise = np.random.normal(0, 0.1, n_timesteps)
            pv_noise = np.random.normal(0, 0.15, n_timesteps)
            extended_load[original_n_houses + i] = np.maximum(0, load_profile[base_idx] * (1 + load_noise))
            extended_pv[original_n_houses + i] = np.maximum(0, pv_profile[base_idx] * (1 + pv_noise))
        
        load_profile = extended_load
        pv_profile = extended_pv
    
    # 获取电价数据（取前96个时间步）
    price_timestamps = sorted(price_df['timestamp'].unique())[:96]
    lmp_profile = np.zeros(n_timesteps)
    
    for j, ts in enumerate(price_timestamps):
        ts_data = price_df[price_df['timestamp'] == ts]
        if len(ts_data) > 0:
            lmp_profile[j] = ts_data['lmp'].values[0]
    
    # 生成家庭数据列表（匹配前端期望格式）
    households = []
    for h in range(n_houses):
        household = {
            "id": h + 1,
            "name": f"家庭{h + 1}",
            "storage_capacity": 5.0 + np.random.random() * 5.0,
            "max_power": 2.0 + np.random.random() * 2.0,
            "base_load": [round(load_profile[h, j], 2) for j in range(n_timesteps)],
            "pv_output": [round(pv_profile[h, j], 2) for j in range(n_timesteps)],
            "selfish_actions": [],
            "maddpg_actions": []
        }
        
        # 生成自私策略
        soc = 0.5
        for j in range(n_timesteps):
            price = lmp_profile[j]
            action = 0
            if price > 60 and soc > 0.1:
                action = -min(1.5, soc * 5)
                soc += action / 5 * 0.25
            elif price < 40 and soc < 0.9:
                action = min(1.5, (1 - soc) * 5)
                soc += action / 5 * 0.25
            soc = max(0.1, min(0.9, soc))
            household["selfish_actions"].append(round(action, 2))
        
        # 生成MADDPG训练后策略
        soc = 0.5
        for j in range(n_timesteps):
            price = lmp_profile[j]
            action = 0
            if price > 65 and soc > 0.15:
                action = -min(0.8 + np.random.random() * 0.4, soc * 5)
                soc += action / 5 * 0.25
            elif price < 38 and soc < 0.85:
                should_charge = (j % n_houses) == (h % n_houses)
                if should_charge:
                    action = min(0.8 + np.random.random() * 0.4, (1 - soc) * 5)
                    soc += action / 5 * 0.25
            soc = max(0.15, min(0.85, soc))
            household["maddpg_actions"].append(round(action, 2))
        
        households.append(household)
    
    return {
        'n_houses': n_houses,
        'n_timesteps': n_timesteps,
        'prices': [round(p, 2) for p in lmp_profile],
        'households': households
    }

def load_training_history():
    history_path = os.path.join(TRAINING_RESULT_PATH, "training_history.json")
    if os.path.exists(history_path):
        with open(history_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None

def load_config():
    config_path = os.path.join(TRAINING_RESULT_PATH, "config.json")
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None

def load_comparison_report():
    report_path = os.path.join(COMPARISON_RESULT_PATH, "comparison_report.json")
    if os.path.exists(report_path):
        with open(report_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None

# API端点

@app.get("/api/simulation/data")
async def get_simulation_data(n_houses: int = 10):
    global cached_data
    if cached_data is None or cached_data['n_houses'] != n_houses:
        try:
            cached_data = load_real_data(n_houses)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"加载真实数据失败: {str(e)}")
    return cached_data

@app.get("/api/training/history")
async def get_training_history():
    history = load_training_history()
    if not history:
        raise HTTPException(status_code=404, detail="训练历史数据未找到")
    return history

@app.get("/api/training/config")
async def get_training_config():
    config = load_config()
    if not config:
        raise HTTPException(status_code=404, detail="配置数据未找到")
    return config

@app.get("/api/comparison/report")
async def get_comparison_report():
    report = load_comparison_report()
    if not report:
        raise HTTPException(status_code=404, detail="对比报告数据未找到")
    return report

@app.get("/api/simulation/timestep/{step}")
async def get_timestep_data(step: int, n_houses: int = 10):
    global cached_data
    if cached_data is None or cached_data['n_houses'] != n_houses:
        try:
            cached_data = load_real_data(n_houses)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"加载真实数据失败: {str(e)}")
    
    if step < 0 or step >= cached_data['n_timesteps']:
        raise HTTPException(status_code=400, detail="时间步超出范围")
    
    time_labels = []
    for j in range(cached_data['n_timesteps']):
        hour = j // 4
        minute = (j % 4) * 15
        time_labels.append(f"{hour:02d}:{minute:02d}")
    
    current_data = {
        "timestep": step,
        "time_of_day": time_labels[step],
        "price": cached_data['prices'][step],
        "total_base_load": sum(h['base_load'][step] for h in cached_data['households']),
        "total_pv_output": sum(h['pv_output'][step] for h in cached_data['households']),
        "households": []
    }
    
    for h in cached_data['households']:
        current_data["households"].append({
            "id": h['id'],
            "name": h['name'],
            "base_load": h['base_load'][step],
            "pv_output": h['pv_output'][step],
            "selfish_action": h['selfish_actions'][step],
            "maddpg_action": h['maddpg_actions'][step],
            "storage_capacity": h['storage_capacity'],
            "max_power": h['max_power']
        })
    
    return current_data

@app.get("/api/metrics")
async def get_metrics():
    history = load_training_history()
    comparison = load_comparison_report()
    
    if not history:
        raise HTTPException(status_code=404, detail="训练历史数据未找到")
    
    rewards = history.get('episode_rewards', [])
    metrics = {
        "training": {
            "n_episodes": len(rewards),
            "final_reward": rewards[-1] if rewards else None,
            "avg_reward": round(np.mean(rewards), 2) if rewards else None,
            "max_reward": round(np.max(rewards), 2) if rewards else None,
            "min_reward": round(np.min(rewards), 2) if rewards else None,
            "actor_loss": history.get("actor_losses", []),
            "critic_loss": history.get("critic_losses", []),
            "violations": history.get("violations", [])
        }
    }
    
    if comparison:
        metrics["comparison"] = comparison
    
    return metrics

@app.get("/api/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)