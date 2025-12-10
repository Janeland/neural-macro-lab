import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import time

# ==========================================
# 0. 页面配置 & 硬件设置
# ==========================================
st.set_page_config(
    page_title="Neural Macro Lab",
    page_icon="🧠",
    layout="wide"
)

# 强制使用 CPU，保证稳定性
device = torch.device("cpu")


# ==========================================
# 1. 核心模型定义 (直接包含，无需 Import)
# ==========================================
class MacroEconomy:
    def __init__(self, rho=0.9, sigma_eps=0.1, T=1000):
        self.rho = rho
        self.sigma_eps = sigma_eps
        self.T = T
        self.state = np.zeros(T)

    def generate_states(self):
        eps = np.random.normal(0, self.sigma_eps, self.T)
        self.state[0] = eps[0]
        for t in range(1, self.T):
            self.state[t] = self.rho * self.state[t - 1] + eps[t]
        return torch.tensor(self.state, dtype=torch.float32).to(device)


class LSTMAgent(nn.Module):
    def __init__(self, input_size=2, hidden_size=16, output_size=1):
        super(LSTMAgent, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x, hidden):
        out, hidden = self.lstm(x, hidden)
        prediction = self.fc(out)
        return prediction, hidden


# 缓存仿真函数，避免每次刷新页面都重跑
@st.cache_data(show_spinner=False)
def run_simulation_cached(network_type, n_agents, T, shock_size, hidden_size):
    # 这里是简化版的仿真逻辑，只为了演示动态
    torch.manual_seed(42)
    np.random.seed(42)

    if network_type == "random":
        G = nx.erdos_renyi_graph(n_agents, p=0.2)
    elif network_type == "small_world":
        G = nx.watts_strogatz_graph(n_agents, k=4, p=0.3)
    elif network_type == "scale_free":
        G = nx.barabasi_albert_graph(n_agents, m=2)  # m=2 防止节点过少报错

    adj_matrix = nx.to_numpy_array(G)
    economy = MacroEconomy(T=T)
    true_states = economy.generate_states()

    # 手动添加冲击用于演示
    shock_time = int(T * 0.7)
    true_states[shock_time] += shock_size  # 加入冲击
    # 让冲击延续一点点 (AR1 自动处理，这里只加一次性冲击)

    agents = [LSTMAgent(hidden_size=hidden_size).to(device) for _ in range(n_agents)]
    optimizers = [optim.Adam(agent.parameters(), lr=0.01) for agent in agents]
    loss_fn = nn.MSELoss()

    hidden_states = [(torch.zeros(1, 1, hidden_size).to(device),
                      torch.zeros(1, 1, hidden_size).to(device)) for _ in range(n_agents)]

    predictions_history = np.zeros((T, n_agents))
    avg_predictions = np.zeros(T)
    prev_forecasts = torch.zeros(n_agents).to(device)

    # 快速循环
    for t in range(T):
        current_state = true_states[t]
        new_forecasts = torch.zeros(n_agents).to(device)

        for i in range(n_agents):
            noise = torch.randn(1).to(device) * 0.5
            private_signal = current_state.view(1) + noise

            neighbors = np.where(adj_matrix[i] == 1)[0]
            if len(neighbors) > 0:
                social_signal = torch.mean(prev_forecasts[neighbors]).view(1)
            else:
                social_signal = torch.tensor([0.0]).to(device)

            input_tensor = torch.stack([private_signal, social_signal]).view(1, 1, 2)
            pred, hidden_states[i] = agents[i](input_tensor, hidden_states[i])
            hidden_states[i] = (hidden_states[i][0].detach(), hidden_states[i][1].detach())
            new_forecasts[i] = pred.squeeze()

            loss = loss_fn(pred.squeeze(), current_state)
            optimizers[i].zero_grad()
            loss.backward()
            optimizers[i].step()

        prev_forecasts = new_forecasts.detach()
        predictions_history[t, :] = prev_forecasts.numpy()
        avg_predictions[t] = np.mean(predictions_history[t, :])

    # 计算误差分布
    final_errors = np.abs(predictions_history[-1, :] - true_states[-1].item())

    return true_states.numpy(), avg_predictions, G, final_errors, shock_time


# ==========================================
# 2. 网页界面 (UI)
# ==========================================

st.title("🧠 Neural Expectations Laboratory")
st.markdown("### How Social Networks Shape Economic Cycles")

# --- Sidebar ---
st.sidebar.header("🔬 Experiment Controls")

net_type = st.sidebar.selectbox(
    "Network Topology",
    ("random", "small_world", "scale_free"),
    format_func=lambda x: x.replace("_", " ").title()
)

col1, col2 = st.sidebar.columns(2)
n_agents = col1.number_input("Agents (N)", 20, 1000, 40)
shock_val = col2.slider("Shock Size", 0.0, 5.0, 3.0)

# --- Main Logic ---
if st.sidebar.button("🚀 Run Simulation", type="primary"):

    with st.spinner("Simulating Neural Agents..."):
        # 运行仿真
        states, preds, G, errors, shock_t = run_simulation_cached(
            net_type, n_agents, T=200, shock_size=shock_val, hidden_size=16
        )

    # --- Layout ---
    row1_col1, row1_col2 = st.columns([2, 1])

    with row1_col1:
        st.subheader("📉 Macro Dynamics")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(states, label="Fundamental State", color="black", linewidth=2)
        ax.plot(preds, label="Neural Forecast (Avg)", color="blue", alpha=0.8, linestyle="--")
        ax.axvline(shock_t, color="red", linestyle=":", label="Shock Hits")
        ax.set_xlabel("Time")
        ax.set_ylabel("Value")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

        st.info(
            f"**Observation:** Notice how the blue line (Forecast) lags behind the black line (Reality) after the shock. This is **Information Friction**.")

    with row1_col2:
        st.subheader("🕸️ Network & Errors")
        fig_net, ax_net = plt.subplots(figsize=(4, 4))

        # 绘图：节点颜色代表误差
        pos = nx.spring_layout(G, seed=42)
        # 归一化误差用于颜色映射
        vmin, vmax = errors.min(), errors.max()
        nx.draw(G, pos,
                node_size=80,
                node_color=errors,
                cmap="Reds",
                edge_color="gray",
                width=0.5,
                ax=ax_net)
        st.pyplot(fig_net)
        st.caption("Darker Red = Higher Forecast Error")

else:
    st.markdown("""
    👈 **Instructions:**
    1. Select a **Network Topology** from the sidebar.
    2. Click **Run Simulation**.
    3. Observe how agents (Neural Networks) react to economic shocks.
    """)
