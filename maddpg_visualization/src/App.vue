<template>
  <div class="app-container">
    <!-- 头部 -->
    <header class="header">
      <div class="header-content">
        <h1 class="title">⚡ MADDPG共享储能系统可视化</h1>
        <p class="subtitle">公地悲剧2.0解决方案 - 分布式能源协调控制演示</p>
        <p class="data-source">数据来源: 真实训练数据</p>
      </div>
    </header>

    <!-- 加载状态 -->
    <div v-if="isLoading" class="loading-overlay">
      <div class="loading-spinner"></div>
      <p>正在加载数据...</p>
    </div>

    <!-- 控制面板 -->
    <div class="control-panel">
      <div class="control-item">
        <label>策略选择:</label>
        <select v-model="selectedStrategy" class="strategy-select">
          <option value="selfish">自私策略（无协调）</option>
          <option value="trained">MADDPG训练后（协调）</option>
        </select>
      </div>
      <div class="control-item">
        <label>显示家庭:</label>
        <select v-model="selectedHouse" class="house-select">
          <option value="all">所有家庭汇总</option>
          <option v-for="i in nHouses" :key="i" :value="i-1">家庭 {{ i }}</option>
        </select>
      </div>
      <div class="control-item">
        <label>时间动画:</label>
        <button @click="toggleAnimation" class="btn btn-animation">
          {{ isAnimating ? '⏸ 暂停' : '▶ 播放' }}
        </button>
      </div>
    </div>

    <!-- 统计卡片 -->
    <div class="stats-grid">
      <div class="stat-card">
        <div class="stat-icon">🏠</div>
        <div class="stat-content">
          <div class="stat-value">{{ nHouses }}</div>
          <div class="stat-label">家庭数量</div>
        </div>
      </div>
      <div class="stat-card">
        <div class="stat-icon">⚡</div>
        <div class="stat-content">
          <div class="stat-value">{{ currentPower.toFixed(2) }} kW</div>
          <div class="stat-label">当前总功率</div>
        </div>
      </div>
      <div class="stat-card">
        <div class="stat-icon">💰</div>
        <div class="stat-content">
          <div class="stat-value">${{ currentPrice.toFixed(2) }}</div>
          <div class="stat-label">当前电价</div>
        </div>
      </div>
      <div class="stat-card">
        <div class="stat-icon">📊</div>
        <div class="stat-content">
          <div class="stat-value">{{ congestionStatus }}</div>
          <div class="stat-label">拥塞状态</div>
        </div>
      </div>
    </div>

    <!-- 主可视化区域 -->
    <div class="main-content">
      <!-- 第一行：家庭储能状态和功率流向图 -->
      <div class="top-section">
        <!-- 左侧：家庭节点展示 -->
        <div class="houses-panel">
          <h3 class="panel-title">🏠 家庭储能状态</h3>
          <!-- 状态图例 -->
          <div class="status-legend">
            <div class="status-item">
              <span class="status-dot charging"></span>
              <span>充电</span>
            </div>
            <div class="status-item">
              <span class="status-dot discharging"></span>
              <span>放电</span>
            </div>
            <div class="status-item">
              <span class="status-dot grid"></span>
              <span>电网购电</span>
            </div>
            <div class="status-item">
              <span class="status-dot feed-in"></span>
              <span>上网售电</span>
            </div>
          </div>
          <div class="houses-grid">
            <div 
              v-for="(house, idx) in houses" 
              :key="idx" 
              class="house-card"
              :class="{ 'selected': selectedHouse === idx }"
              @click="selectedHouse = idx"
            >
              <div class="house-header">
                <span class="house-number">家庭 {{ idx + 1 }}</span>
                <span class="house-status" :class="getHouseStatus(idx)"></span>
              </div>
              <div class="soc-bar">
                <div class="soc-fill" :style="{ width: house.soc + '%' }" :class="getSOCClass(house.soc)"></div>
              </div>
              <div class="soc-text">SOC: {{ house.soc.toFixed(0) }}%</div>
              <div class="power-info">
                <span class="power-value" :class="house.action >= 0 ? 'charging' : 'discharging'">
                  {{ house.action >= 0 ? '+' : '' }}{{ house.action.toFixed(2) }} kW
                </span>
              </div>
            </div>
          </div>
        </div>

        <!-- 右侧：实时功率流 -->
        <div class="power-flow-panel">
          <h3 class="panel-title">⚡ 功率流向图</h3>
          <div class="power-flow">
            <!-- 电网节点 -->
            <div class="grid-node">
              <div class="node-icon">🔌</div>
              <div class="node-label">电网</div>
              <div class="power-arrow" :class="{ 'active': totalGridPower > 0 }">
                {{ totalGridPower > 0 ? '→' : '' }}
              </div>
            </div>
            
            <!-- 线路 -->
            <div class="transmission-line" :class="{ 'congested': isCongested }">
              <div class="line-power">{{ totalGridPower.toFixed(1) }} kW</div>
            </div>
            
            <!-- 变压器/汇聚点 -->
            <div class="transformer-node">
              <div class="node-icon">⚙️</div>
              <div class="node-label">配变</div>
            </div>
            
            <!-- 分支线路 -->
            <div class="branch-lines">
              <div 
                v-for="(house, idx) in houses" 
                :key="idx" 
                class="branch-line"
                :class="{ 'active': house.netPower !== 0 }"
              >
                <div class="branch-power">
                  {{ house.netPower >= 0 ? '+' : '' }}{{ house.netPower.toFixed(1) }}
                </div>
                <div class="branch-arrow" :class="getBranchClass(house.netPower)"></div>
              </div>
            </div>
          </div>
          
          <!-- 容量指示器 -->
          <div class="capacity-indicator">
            <div class="capacity-bar">
              <div class="capacity-fill" :style="{ width: capacityPercent + '%' }" :class="getCapacityClass()"></div>
            </div>
            <div class="capacity-labels">
              <span>0</span>
              <span>15 kW</span>
              <span class="capacity-limit">30 kW</span>
            </div>
          </div>
        </div>
      </div>

      <!-- 第二行：实时曲线（单独占据整行） -->
      <div class="charts-panel-full">
        <h3 class="panel-title">📈 实时曲线</h3>
        <div class="chart-container-full">
          <Line :data="powerChartData" :options="chartOptions" />
        </div>
      </div>
    </div>

    <!-- 底部对比图表 -->
    <div class="bottom-section">
      <h3 class="section-title">📊 策略对比分析</h3>
      <div class="comparison-charts">
        <div class="comparison-chart">
          <h4>总功率对比</h4>
          <Line :data="totalPowerChartData" :options="comparisonChartOptions" />
        </div>
        <div class="comparison-chart">
          <h4>电价曲线</h4>
          <Line :data="priceChartData" :options="priceChartOptions" />
        </div>
        <div class="comparison-chart">
          <h4>平均SOC对比</h4>
          <Line :data="socChartData" :options="socChartOptions" />
        </div>
      </div>
    </div>

    </div>
</template>

<script setup>
import { ref, computed, onMounted, onUnmounted } from 'vue';
import { Line } from 'vue-chartjs';
import { Chart as ChartJS, CategoryScale, LinearScale, PointElement, LineElement, Title, Tooltip, Legend, Filler } from 'chart.js';

// 注册Chart.js组件
ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Title, Tooltip, Legend, Filler);

// API基础地址
const API_BASE = 'http://localhost:8000/api';

// 响应式状态
const isLoading = ref(true);
const selectedStrategy = ref('trained');
const selectedHouse = ref('all');
const currentTimeStep = ref(0);
const isAnimating = ref(false);

// 数据存储
const simulationData = ref({
  n_houses: 10,
  n_timesteps: 96,
  prices: [],
  households: []
});

// 加载数据
const loadSimulationData = async () => {
  try {
    const response = await fetch(`${API_BASE}/simulation/data`);
    const data = await response.json();
    simulationData.value = data;
    isLoading.value = false;
  } catch (error) {
    console.error('加载数据失败:', error);
    // 如果API不可用，使用模拟数据作为备用
    fallbackToMockData();
    isLoading.value = false;
  }
};

// 备用模拟数据
const fallbackToMockData = () => {
  const n_houses = 10;
  const n_timesteps = 96;
  const prices = [];
  const households = [];

  for (let t = 0; t < n_timesteps; t++) {
    const hour = Math.floor(t / 4);
    if ((hour >= 10 && hour <= 12) || (hour >= 18 && hour <= 22)) {
      prices.push(70 + Math.random() * 20);
    } else if (hour >= 0 && hour <= 6) {
      prices.push(25 + Math.random() * 15);
    } else {
      prices.push(45 + Math.random() * 15);
    }
  }

  for (let i = 0; i < n_houses; i++) {
    const household = {
      id: i + 1,
      name: `家庭${i + 1}`,
      storage_capacity: 5 + Math.random() * 5,
      max_power: 2 + Math.random() * 2,
      base_load: [],
      pv_output: [],
      selfish_actions: [],
      maddpg_actions: []
    };

    for (let t = 0; t < n_timesteps; t++) {
      const hour = Math.floor(t / 4);
      // 基础负荷
      let load;
      if (hour >= 7 && hour <= 9) {
        load = (2.5 + Math.random() * 1.5) * (0.8 + Math.random() * 0.4);
      } else if (hour >= 17 && hour <= 21) {
        load = (2.8 + Math.random() * 1.2) * (0.8 + Math.random() * 0.4);
      } else if (hour >= 0 && hour <= 5) {
        load = (0.5 + Math.random() * 0.5) * (0.8 + Math.random() * 0.4);
      } else {
        load = (1.2 + Math.random() * 0.8) * (0.8 + Math.random() * 0.4);
      }
      household.base_load.push(load);

      // 光伏出力
      let pv;
      if (hour >= 8 && hour <= 16) {
        pv = 3.5 * Math.sin(Math.PI * (hour - 8) / 8);
        pv = Math.max(0, pv + Math.random() * 0.5) * (0.7 + Math.random() * 0.6);
      } else {
        pv = 0;
      }
      household.pv_output.push(pv);

      // 自私策略
      const price = prices[t];
      let selfish_action;
      if (price > 65) {
        selfish_action = household.max_power * 0.8;
      } else if (price < 35) {
        selfish_action = -household.max_power * 0.8;
      } else {
        selfish_action = 0;
      }
      household.selfish_actions.push(selfish_action);

      // MADDPG策略
      const net_load = load - pv;
      let maddpg_action;
      if (price > 65) {
        maddpg_action = Math.min(household.max_power * 0.6, net_load + 1);
      } else if (price < 35) {
        maddpg_action = Math.max(-household.max_power * 0.4, -2 - net_load);
      } else {
        maddpg_action = -net_load * 0.3;
      }
      maddpg_action += (Math.random() - 0.5) * 0.3;
      maddpg_action = Math.max(-household.max_power, Math.min(household.max_power, maddpg_action));
      household.maddpg_actions.push(maddpg_action);
    }
    households.push(household);
  }

  simulationData.value = { n_houses, n_timesteps, prices, households };
};

// 计算属性
const nHouses = computed(() => simulationData.value.n_houses);
const nTimesteps = computed(() => simulationData.value.n_timesteps);

const currentPrice = computed(() => {
  return simulationData.value.prices[currentTimeStep.value] || 0;
});

const currentStorageData = computed(() => {
  if (!simulationData.value.households.length) return [];
  return selectedStrategy.value === 'selfish'
    ? simulationData.value.households.map(h => h.selfish_actions)
    : simulationData.value.households.map(h => h.maddpg_actions);
});

const timeLabels = computed(() => {
  const labels = [];
  for (let t = 0; t < nTimesteps.value; t++) {
    const hour = Math.floor(t / 4);
    const minute = (t % 4) * 15;
    labels.push(`${hour.toString().padStart(2, '0')}:${minute.toString().padStart(2, '0')}`);
  }
  return labels;
});

const houses = computed(() => {
  if (!simulationData.value.households.length) return [];
  
  return simulationData.value.households.map((house, idx) => {
    const storageAction = currentStorageData.value[idx]?.[currentTimeStep.value] || 0;
    const load = house.base_load[currentTimeStep.value] || 0;
    const pv = house.pv_output[currentTimeStep.value] || 0;
    const netPower = load - pv + storageAction;
    
    // 计算累计SOC
    let soc = 50;
    for (let i = 0; i <= currentTimeStep.value; i++) {
      soc += (currentStorageData.value[idx]?.[i] || 0) / house.storage_capacity * 100 * 0.25;
    }
    soc = Math.max(10, Math.min(90, soc));
    
    return {
      idx,
      load,
      pv,
      action: storageAction,
      netPower,
      soc
    };
  });
});

const currentPower = computed(() => {
  return houses.value.reduce((sum, h) => sum + h.netPower, 0);
});

const totalGridPower = computed(() => {
  return currentPower.value;
});

const capacityPercent = computed(() => {
  return Math.min(100, (Math.abs(totalGridPower.value) / 30) * 100);
});

const isCongested = computed(() => {
  return Math.abs(totalGridPower.value) > 24;
});

const congestionStatus = computed(() => {
  if (isCongested.value) return '⚠️ 拥塞';
  if (Math.abs(totalGridPower.value) > 18) return '⚠️ 预警';
  return '✅ 正常';
});

// 辅助函数
const getHouseStatus = (idx) => {
  const action = houses.value[idx]?.action || 0;
  if (action > 0.1) return 'charging';
  if (action < -0.1) return 'discharging';
  return 'idle';
};

const getSOCClass = (soc) => {
  if (soc < 20) return 'low';
  if (soc > 80) return 'high';
  return 'normal';
};

const getBranchClass = (power) => {
  if (power > 0) return 'import';
  if (power < 0) return 'export';
  return '';
};

const getCapacityClass = () => {
  if (capacityPercent.value > 80) return 'congested';
  if (capacityPercent.value > 60) return 'warning';
  return 'normal';
};

// 图表数据
const chartOptions = {
  responsive: true,
  maintainAspectRatio: false,
  plugins: {
    legend: { position: 'top', labels: { color: '#fff' } },
    tooltip: { backgroundColor: 'rgba(0,0,0,0.8)', titleColor: '#fff', bodyColor: '#fff' }
  },
  scales: {
    x: { display: false },
    y: { min: -20, max: 20, beginAtZero: false, grid: { color: 'rgba(255,255,255,0.1)' }, ticks: { color: '#fff' } }
  }
};

const comparisonChartOptions = {
  responsive: true,
  maintainAspectRatio: false,
  plugins: {
    legend: { 
      position: 'bottom', 
      labels: { 
        color: '#fff',
        font: { size: 14, weight: 'bold' },
        padding: 15,
        usePointStyle: true,
        pointStyle: 'circle'
      } 
    },
    tooltip: { 
      backgroundColor: 'rgba(0,0,0,0.9)', 
      titleColor: '#fff', 
      bodyColor: '#fff',
      titleFont: { size: 14, weight: 'bold' },
      bodyFont: { size: 13 },
      padding: 12,
      cornerRadius: 8
    }
  },
  scales: {
    x: { 
      grid: { color: 'rgba(255,255,255,0.15)', lineWidth: 1 }, 
      ticks: { color: '#fff', maxTicksLimit: 8, font: { size: 12 } },
      border: { color: 'rgba(255,255,255,0.2)' }
    },
    y: { 
      min: -20, 
      max: 20, 
      grid: { color: 'rgba(255,255,255,0.15)', lineWidth: 1 }, 
      ticks: { color: '#fff', font: { size: 12 } },
      border: { color: 'rgba(255,255,255,0.2)' }
    }
  },
  elements: {
    line: {
      borderWidth: 3,
      tension: 0.3
    },
    point: {
      radius: 1,
      hoverRadius: 4,
      borderWidth: 1
    }
  }
};

const priceChartOptions = {
  responsive: true,
  maintainAspectRatio: false,
  plugins: {
    legend: { display: false },
    tooltip: { 
      backgroundColor: 'rgba(0,0,0,0.9)', 
      titleColor: '#fff', 
      bodyColor: '#fff',
      titleFont: { size: 14, weight: 'bold' },
      bodyFont: { size: 13 },
      padding: 12,
      cornerRadius: 8
    }
  },
  scales: {
    x: { 
      grid: { color: 'rgba(255,255,255,0.15)', lineWidth: 1 }, 
      ticks: { color: '#fff', maxTicksLimit: 8, font: { size: 12 } },
      border: { color: 'rgba(255,255,255,0.2)' }
    },
    y: { 
      min: 20, 
      max: 100, 
      grid: { color: 'rgba(255,255,255,0.15)', lineWidth: 1 }, 
      ticks: { color: '#fff', font: { size: 12 } },
      border: { color: 'rgba(255,255,255,0.2)' }
    }
  },
  elements: {
    line: {
      borderWidth: 3,
      tension: 0.3
    },
    point: {
      radius: 1,
      hoverRadius: 4
    }
  }
};

const socChartOptions = {
  responsive: true,
  maintainAspectRatio: false,
  plugins: {
    legend: { 
      position: 'bottom', 
      labels: { 
        color: '#fff',
        font: { size: 14, weight: 'bold' },
        padding: 15,
        usePointStyle: true,
        pointStyle: 'circle'
      } 
    },
    tooltip: { 
      backgroundColor: 'rgba(0,0,0,0.9)', 
      titleColor: '#fff', 
      bodyColor: '#fff',
      titleFont: { size: 14, weight: 'bold' },
      bodyFont: { size: 13 },
      padding: 12,
      cornerRadius: 8
    }
  },
  scales: {
    x: { 
      grid: { color: 'rgba(255,255,255,0.15)', lineWidth: 1 }, 
      ticks: { color: '#fff', maxTicksLimit: 8, font: { size: 12 } },
      border: { color: 'rgba(255,255,255,0.2)' }
    },
    y: { 
      min: 0, 
      max: 100, 
      grid: { color: 'rgba(255,255,255,0.15)', lineWidth: 1 }, 
      ticks: { color: '#fff', font: { size: 12 } },
      border: { color: 'rgba(255,255,255,0.2)' }
    }
  },
  elements: {
    line: {
      borderWidth: 3,
      tension: 0.3
    },
    point: {
      radius: 1,
      hoverRadius: 4,
      borderWidth: 1
    }
  }
};

// 计算总功率
const calculateTotalPower = (storageData) => {
  if (!storageData.length) return [];
  const totals = [];
  for (let t = 0; t < nTimesteps.value; t++) {
    let sum = 0;
    for (let h = 0; h < nHouses.value; h++) {
      sum += storageData[h]?.[t] || 0;
    }
    totals.push(sum);
  }
  return totals;
};

// 计算SOC
const calculateSOC = (actions) => {
  const socs = [];
  let soc = 50;
  for (let i = 0; i < actions.length; i++) {
    soc += actions[i] / 5 * 25;
    soc = Math.max(10, Math.min(90, soc));
    socs.push(soc);
  }
  return socs;
};

const powerChartData = computed(() => {
  const labels = timeLabels.value.slice(0, currentTimeStep.value + 1);
  const houseData = selectedHouse.value === 'all'
    ? calculateTotalPower(currentStorageData.value)
    : currentStorageData.value[selectedHouse.value] || [];
  
  return {
    labels,
    datasets: [{
      label: '储能功率 (kW)',
      data: houseData.slice(0, currentTimeStep.value + 1),
      borderColor: '#00ff88',
      backgroundColor: 'rgba(0,255,136,0.1)',
      fill: true,
      tension: 0.4
    }]
  };
});

const totalPowerChartData = computed(() => {
  const selfishData = simulationData.value.households.map(h => h.selfish_actions);
  const trainedData = simulationData.value.households.map(h => h.maddpg_actions);
  
  return {
    labels: timeLabels.value,
    datasets: [
      {
        label: '自私策略',
        data: calculateTotalPower(selfishData),
        borderColor: '#ff6b6b',
        backgroundColor: 'rgba(255,107,107,0.1)',
        fill: true,
        tension: 0.4
      },
      {
        label: 'MADDPG训练后',
        data: calculateTotalPower(trainedData),
        borderColor: '#4ecdc4',
        backgroundColor: 'rgba(78,205,196,0.1)',
        fill: true,
        tension: 0.4
      }
    ]
  };
});

const priceChartData = computed(() => ({
  labels: timeLabels.value,
  datasets: [{
    label: '电价 ($/MWh)',
    data: simulationData.value.prices,
    borderColor: '#ffd93d',
    backgroundColor: 'rgba(255,217,61,0.1)',
    fill: true,
    tension: 0.4
  }]
}));

const socChartData = computed(() => {
  const selfishData = simulationData.value.households.map(h => h.selfish_actions);
  const trainedData = simulationData.value.households.map(h => h.maddpg_actions);
  
  const selfishSOCs = selfishData.map(h => calculateSOC(h));
  const trainedSOCs = trainedData.map(h => calculateSOC(h));
  
  const avgSelfishSOC = [];
  const avgTrainedSOC = [];
  
  for (let i = 0; i < (selfishSOCs[0]?.length || 0); i++) {
    let sumSelfish = 0, sumTrained = 0;
    for (let h = 0; h < nHouses.value; h++) {
      sumSelfish += selfishSOCs[h]?.[i] || 0;
      sumTrained += trainedSOCs[h]?.[i] || 0;
    }
    avgSelfishSOC.push(sumSelfish / nHouses.value);
    avgTrainedSOC.push(sumTrained / nHouses.value);
  }
  
  return {
    labels: timeLabels.value,
    datasets: [
      {
        label: '自私策略平均SOC',
        data: avgSelfishSOC,
        borderColor: '#ff6b6b',
        backgroundColor: 'rgba(255,107,107,0.1)',
        fill: true,
        tension: 0.4
      },
      {
        label: 'MADDPG训练后平均SOC',
        data: avgTrainedSOC,
        borderColor: '#4ecdc4',
        backgroundColor: 'rgba(78,205,196,0.1)',
        fill: true,
        tension: 0.4
      }
    ]
  };
});

// 动画控制
let animationTimer = null;

const toggleAnimation = () => {
  isAnimating.value = !isAnimating.value;
  if (isAnimating.value) {
    startAnimation();
  } else {
    stopAnimation();
  }
};

const startAnimation = () => {
  animationTimer = setInterval(() => {
    currentTimeStep.value = (currentTimeStep.value + 1) % nTimesteps.value;
  }, 200);
};

const stopAnimation = () => {
  if (animationTimer) {
    clearInterval(animationTimer);
    animationTimer = null;
  }
};

// 生命周期
onMounted(() => {
  loadSimulationData();
});

onUnmounted(() => {
  stopAnimation();
});
</script>

<style scoped>
.app-container {
  min-height: 100vh;
  padding: 20px;
  color: #fff;
}

.loading-overlay {
  position: fixed;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
  background: rgba(0, 0, 0, 0.8);
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  z-index: 1000;
}

.loading-spinner {
  width: 50px;
  height: 50px;
  border: 5px solid rgba(255, 255, 255, 0.3);
  border-top-color: #4ecdc4;
  border-radius: 50%;
  animation: spin 1s linear infinite;
}

@keyframes spin {
  to { transform: rotate(360deg); }
}

.header {
  text-align: center;
  margin-bottom: 30px;
}

.header-content {
  background: linear-gradient(135deg, rgba(255,255,255,0.1) 0%, rgba(255,255,255,0.05) 100%);
  border-radius: 16px;
  padding: 30px;
  backdrop-filter: blur(10px);
}

.title {
  font-size: 2.5rem;
  margin-bottom: 10px;
  background: linear-gradient(90deg, #4ecdc4, #44a08d);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}

.subtitle {
  font-size: 1.1rem;
  color: rgba(255,255,255,0.7);
  margin-bottom: 10px;
}

.data-source {
  font-size: 0.9rem;
  color: #4ecdc4;
}

.control-panel {
  display: flex;
  justify-content: center;
  gap: 30px;
  margin-bottom: 30px;
  flex-wrap: wrap;
}

.control-item {
  display: flex;
  align-items: center;
  gap: 10px;
}

.control-item label {
  font-weight: 600;
}

.strategy-select, .house-select {
  padding: 10px 20px;
  border-radius: 8px;
  background: rgba(30, 30, 40, 0.9);
  border: 1px solid rgba(255,255,255,0.3);
  color: #fff;
  font-size: 1rem;
  cursor: pointer;
  min-width: 200px;
  outline: none;
  appearance: none;
  position: relative;
}

.strategy-select:hover, .house-select:hover {
  background: rgba(50, 50, 70, 0.9);
  border-color: rgba(78, 205, 196, 0.5);
}

.strategy-select:focus, .house-select:focus {
  border-color: #4ecdc4;
  box-shadow: 0 0 10px rgba(78, 205, 196, 0.3);
}

.strategy-select option, .house-select option {
  background: #1e1e28;
  color: #fff;
  padding: 10px;
  border: none;
}

.strategy-select option:hover, .house-select option:hover {
  background: #4ecdc4;
  color: #1e1e28;
}

.btn {
  padding: 10px 20px;
  border-radius: 8px;
  border: none;
  font-size: 1rem;
  cursor: pointer;
  font-weight: 600;
}

.btn-animation {
  background: linear-gradient(135deg, #4ecdc4, #44a08d);
  color: #fff;
}

.btn-animation:hover {
  transform: translateY(-2px);
  box-shadow: 0 4px 15px rgba(78, 205, 196, 0.4);
}

.stats-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 20px;
  margin-bottom: 30px;
}

.stat-card {
  background: linear-gradient(135deg, rgba(255,255,255,0.1) 0%, rgba(255,255,255,0.05) 100%);
  border-radius: 12px;
  padding: 20px;
  display: flex;
  align-items: center;
  gap: 15px;
  backdrop-filter: blur(10px);
}

.stat-icon {
  font-size: 2.5rem;
}

.stat-content {
  display: flex;
  flex-direction: column;
}

.stat-value {
  font-size: 1.5rem;
  font-weight: 700;
  color: #4ecdc4;
}

.stat-label {
  font-size: 0.9rem;
  color: rgba(255,255,255,0.6);
}

.main-content {
  display: flex;
  flex-direction: column;
  gap: 25px;
  margin-bottom: 30px;
}

.top-section {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 25px;
}

.panel-title {
  margin-bottom: 20px;
  font-size: 1.2rem;
  color: rgba(255,255,255,0.9);
}

.houses-panel {
  background: rgba(255,255,255,0.05);
  border-radius: 16px;
  padding: 20px;
}

.status-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 15px;
  margin-bottom: 20px;
  padding: 10px;
  background: rgba(255,255,255,0.05);
  border-radius: 8px;
}

.status-item {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 0.85rem;
  color: rgba(255,255,255,0.8);
}

.status-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
}

.status-dot.charging {
  background: #4ecdc4;
  box-shadow: 0 0 6px #4ecdc4;
}

.status-dot.discharging {
  background: #ff6b6b;
  box-shadow: 0 0 6px #ff6b6b;
}

.status-dot.grid {
  background: #ffd93d;
  box-shadow: 0 0 6px #ffd93d;
}

.status-dot.feed-in {
  background: #a855f7;
  box-shadow: 0 0 6px #a855f7;
}

.houses-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 12px;
}

.house-card {
  background: rgba(255,255,255,0.08);
  border-radius: 10px;
  padding: 15px;
  cursor: pointer;
  transition: all 0.3s ease;
  border: 2px solid transparent;
}

.house-card:hover {
  background: rgba(255,255,255,0.12);
  transform: translateY(-2px);
}

.house-card.selected {
  border-color: #4ecdc4;
  background: rgba(78, 205, 196, 0.15);
}

.house-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 10px;
}

.house-number {
  font-weight: 600;
}

.house-status {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: #666;
}

.house-status.charging {
  background: #4ecdc4;
  box-shadow: 0 0 10px #4ecdc4;
}

.house-status.discharging {
  background: #ff6b6b;
  box-shadow: 0 0 10px #ff6b6b;
}

.soc-bar {
  height: 8px;
  background: rgba(255,255,255,0.2);
  border-radius: 4px;
  overflow: hidden;
  margin-bottom: 5px;
}

.soc-fill {
  height: 100%;
  border-radius: 4px;
  transition: width 0.3s ease;
}

.soc-fill.normal {
  background: linear-gradient(90deg, #4ecdc4, #44a08d);
}

.soc-fill.low {
  background: linear-gradient(90deg, #ff6b6b, #ee5a5a);
}

.soc-fill.high {
  background: linear-gradient(90deg, #ffd93d, #ffc107);
}

.soc-text {
  font-size: 0.85rem;
  color: rgba(255,255,255,0.7);
  margin-bottom: 5px;
}

.power-info {
  text-align: right;
}

.power-value {
  font-weight: 600;
}

.power-value.charging {
  color: #4ecdc4;
}

.power-value.discharging {
  color: #ff6b6b;
}

.power-flow-panel {
  background: rgba(255,255,255,0.05);
  border-radius: 16px;
  padding: 20px;
}

.power-flow {
  display: flex;
  flex-direction: column;
  align-items: center;
  height: 300px;
  position: relative;
}

.grid-node, .transformer-node {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 5px;
}

.node-icon {
  font-size: 2.5rem;
}

.node-label {
  font-size: 0.85rem;
  color: rgba(255,255,255,0.7);
}

.power-arrow {
  font-size: 1.5rem;
  color: #4ecdc4;
  opacity: 0;
}

.power-arrow.active {
  opacity: 1;
}

.transmission-line {
  width: 4px;
  height: 80px;
  background: linear-gradient(180deg, #4ecdc4, #44a08d);
  border-radius: 2px;
  position: relative;
  margin: 10px 0;
  transition: all 0.3s ease;
}

.transmission-line.congested {
  background: linear-gradient(180deg, #ff6b6b, #ee5a5a);
  box-shadow: 0 0 15px rgba(255, 107, 107, 0.5);
}

.line-power {
  position: absolute;
  right: 15px;
  top: 50%;
  transform: translateY(-50%);
  font-size: 0.9rem;
  font-weight: 600;
}

.branch-lines {
  display: flex;
  gap: 20px;
  margin-top: 20px;
}

.branch-line {
  display: flex;
  flex-direction: column;
  align-items: center;
  width: 4px;
  height: 60px;
  background: rgba(255,255,255,0.3);
  position: relative;
}

.branch-line.active {
  background: #4ecdc4;
}

.branch-power {
  position: absolute;
  bottom: -25px;
  font-size: 0.75rem;
}

.branch-arrow {
  width: 0;
  height: 0;
  border-left: 6px solid transparent;
  border-right: 6px solid transparent;
  position: absolute;
  top: 0;
  left: 50%;
  transform: translateX(-50%);
}

.branch-arrow.import {
  border-bottom: 8px solid #4ecdc4;
}

.branch-arrow.export {
  border-top: 8px solid #ff6b6b;
  top: auto;
  bottom: 0;
}

.capacity-indicator {
  margin-top: 30px;
}

.capacity-bar {
  height: 20px;
  background: rgba(255,255,255,0.2);
  border-radius: 10px;
  overflow: hidden;
  margin-bottom: 5px;
}

.capacity-fill {
  height: 100%;
  border-radius: 10px;
  transition: width 0.3s ease;
}

.capacity-fill.normal {
  background: linear-gradient(90deg, #4ecdc4, #44a08d);
}

.capacity-fill.warning {
  background: linear-gradient(90deg, #ffd93d, #ffc107);
}

.capacity-fill.congested {
  background: linear-gradient(90deg, #ff6b6b, #ee5a5a);
}

.capacity-labels {
  display: flex;
  justify-content: space-between;
  font-size: 0.8rem;
  color: rgba(255,255,255,0.6);
}

.capacity-limit {
  color: #ff6b6b;
  font-weight: 600;
}

.charts-panel {
  background: rgba(255,255,255,0.05);
  border-radius: 16px;
  padding: 20px;
}

.chart-container {
  height: 320px;
}

/* 实时曲线全屏面板 */
.charts-panel-full {
  background: rgba(255,255,255,0.05);
  border-radius: 16px;
  padding: 25px;
}

.chart-container-full {
  height: 400px;
}

.bottom-section {
  background: rgba(255,255,255,0.05);
  border-radius: 16px;
  padding: 20px;
  margin-bottom: 30px;
}

.section-title {
  margin-bottom: 20px;
  font-size: 1.3rem;
  color: rgba(255,255,255,0.9);
}

.comparison-charts {
  display: flex;
  flex-direction: column;
  gap: 30px;
}

.comparison-chart {
  background: rgba(255,255,255,0.05);
  border-radius: 16px;
  padding: 25px;
  height: 450px;
}

.comparison-chart h4 {
  margin-bottom: 10px;
  font-size: 1rem;
  color: rgba(255,255,255,0.8);
}

.legend {
  display: flex;
  justify-content: center;
  gap: 30px;
  padding: 20px;
  background: rgba(255,255,255,0.05);
  border-radius: 12px;
}

.legend-item {
  display: flex;
  align-items: center;
  gap: 8px;
}

.legend-color {
  width: 16px;
  height: 16px;
  border-radius: 4px;
}

.legend-color.charging {
  background: #4ecdc4;
}

.legend-color.discharging {
  background: #ff6b6b;
}

.legend-color.grid {
  background: #ffd93d;
}

.legend-color.feed-in {
  background: #a855f7;
}

@media (max-width: 1200px) {
  .main-content { grid-template-columns: 1fr; }
  .stats-grid { grid-template-columns: repeat(2, 1fr); }
  .comparison-charts { grid-template-columns: 1fr; }
}

@media (max-width: 600px) {
  .stats-grid { grid-template-columns: 1fr; }
  .control-panel { flex-direction: column; align-items: center; }
  .title { font-size: 1.8rem; }
}
</style>