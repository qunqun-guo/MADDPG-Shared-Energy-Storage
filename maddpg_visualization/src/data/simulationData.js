// 模拟数据生成器
export const generateSimulationData = () => {
  const n_houses = 10;
  const time_steps = 96; // 24小时 * 4 (15分钟间隔)
  
  // 生成一天的时间标签
  const timeLabels = [];
  for (let i = 0; i < time_steps; i++) {
    const hour = Math.floor(i / 4);
    const minute = (i % 4) * 15;
    timeLabels.push(`${hour.toString().padStart(2, '0')}:${minute.toString().padStart(2, '0')}`);
  }

  // 生成电价曲线（峰谷电价）
  const priceData = [];
  for (let i = 0; i < time_steps; i++) {
    const hour = Math.floor(i / 4);
    let price;
    // 高峰时段 (10:00-12:00, 18:00-22:00)
    if ((hour >= 10 && hour <= 12) || (hour >= 18 && hour <= 22)) {
      price = 70 + Math.random() * 20; // 高电价 70-90 $/MWh
    } 
    // 低谷时段 (0:00-6:00)
    else if (hour >= 0 && hour <= 6) {
      price = 25 + Math.random() * 15; // 低电价 25-40 $/MWh
    }
    // 平段
    else {
      price = 45 + Math.random() * 15; // 中等电价 45-60 $/MWh
    }
    priceData.push(Math.round(price * 100) / 100);
  }

  // 生成各家庭的基础负荷数据
  const baseLoadData = [];
  for (let h = 0; h < n_houses; h++) {
    const houseData = [];
    for (let i = 0; i < time_steps; i++) {
      const hour = Math.floor(i / 4);
      let baseLoad;
      // 用电高峰
      if ((hour >= 7 && hour <= 9) || (hour >= 18 && hour <= 21)) {
        baseLoad = 2.5 + Math.random() * 1.5; // 2.5-4.0 kW
      }
      // 用电低谷
      else if (hour >= 0 && hour <= 5) {
        baseLoad = 0.5 + Math.random() * 0.5; // 0.5-1.0 kW
      }
      // 平段
      else {
        baseLoad = 1.0 + Math.random() * 1.0; // 1.0-2.0 kW
      }
      houseData.push(Math.round(baseLoad * 100) / 100);
    }
    baseLoadData.push(houseData);
  }

  // 生成光伏出力数据
  const pvData = [];
  for (let h = 0; h < n_houses; h++) {
    const houseData = [];
    for (let i = 0; i < time_steps; i++) {
      const hour = Math.floor(i / 4);
      let pvOutput = 0;
      // 白天有光伏出力 (8:00-18:00)
      if (hour >= 8 && hour <= 17) {
        const midday = 12;
        const intensity = Math.sin((hour - 8) * Math.PI / 10); // 正弦曲线
        pvOutput = intensity * (3.0 + Math.random() * 1.0); // 0-4 kW
      }
      houseData.push(Math.round(pvOutput * 100) / 100);
    }
    pvData.push(houseData);
  }

  // 生成自私策略的充放电数据
  const selfishStorageData = [];
  for (let h = 0; h < n_houses; h++) {
    const houseData = [];
    let soc = 0.5; // 初始SOC 50%
    for (let i = 0; i < time_steps; i++) {
      const price = priceData[i];
      let action = 0;
      
      // 自私策略：高电价放电，低电价充电
      if (price > 60 && soc > 0.1) {
        action = -Math.min(1.5, soc * 5); // 放电，最大1.5kW
        soc += action / 5 * 0.25; // 15分钟 = 0.25小时
      } else if (price < 40 && soc < 0.9) {
        action = Math.min(1.5, (1 - soc) * 5); // 充电，最大1.5kW
        soc += action / 5 * 0.25;
      }
      
      soc = Math.max(0.1, Math.min(0.9, soc));
      houseData.push(Math.round(action * 100) / 100);
    }
    selfishStorageData.push(houseData);
  }

  // 生成MADDPG训练后的充放电数据（协调策略）
  const trainedStorageData = [];
  for (let h = 0; h < n_houses; h++) {
    const houseData = [];
    let soc = 0.5;
    for (let i = 0; i < time_steps; i++) {
      const price = priceData[i];
      let action = 0;
      
      // 训练后策略：考虑系统约束的协调充放电
      if (price > 65 && soc > 0.15) {
        action = -Math.min(0.8 + Math.random() * 0.4, soc * 5); // 分散放电
        soc += action / 5 * 0.25;
      } else if (price < 38 && soc < 0.85) {
        // 错开充电时间
        const offset = h * 0.05;
        const shouldCharge = (i % n_houses) === (h % n_houses);
        if (shouldCharge) {
          action = Math.min(0.8 + Math.random() * 0.4, (1 - soc) * 5);
          soc += action / 5 * 0.25;
        }
      }
      
      soc = Math.max(0.15, Math.min(0.85, soc));
      houseData.push(Math.round(action * 100) / 100);
    }
    trainedStorageData.push(houseData);
  }

  return {
    n_houses,
    time_steps,
    timeLabels,
    priceData,
    baseLoadData,
    pvData,
    selfishStorageData,
    trainedStorageData
  };
};

// 计算净功率（负荷 - 光伏 + 储能）
export const calculateNetPower = (baseLoad, pv, storage) => {
  return baseLoad.map((load, idx) => {
    return Math.round((load - pv[idx] + storage[idx]) * 100) / 100;
  });
};

// 计算SOC曲线
export const calculateSOC = (storageActions) => {
  const soc = [0.5];
  let currentSoc = 0.5;
  for (let i = 0; i < storageActions.length; i++) {
    currentSoc += storageActions[i] / 5 * 0.25; // 储能容量5kWh，15分钟
    currentSoc = Math.max(0.1, Math.min(0.9, currentSoc));
    soc.push(Math.round(currentSoc * 100) / 100);
  }
  return soc;
};

// 计算总功率
export const calculateTotalPower = (houseData) => {
  const total = [];
  for (let i = 0; i < houseData[0].length; i++) {
    let sum = 0;
    for (let h = 0; h < houseData.length; h++) {
      sum += houseData[h][i];
    }
    total.push(Math.round(sum * 100) / 100);
  }
  return total;
};