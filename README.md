# 🧠 Neural Expectations Laboratory

An interactive simulation exploring how social networks shape economic cycles through neural network agents.

## 🎯 What This Does

This app simulates a multi-agent economy where:
- Each agent is an **LSTM neural network** making economic forecasts
- Agents are connected through different **network topologies** (random, small-world, scale-free)
- You can introduce **economic shocks** and observe how information propagates

## 🚀 Live Demo

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-name.streamlit.app)

## 📦 Local Installation

```bash
# Clone the repository
git clone https://github.com/your-username/neural-macro-lab.git
cd neural-macro-lab

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## 🔬 Features

| Feature | Description |
|---------|-------------|
| Network Selection | Random, Small-World, Scale-Free topologies |
| Agent Count | 20 to 1000 neural agents |
| Shock Simulation | Adjustable economic shock magnitude |
| Real-time Visualization | Dynamic plots of forecasts vs reality |

## 📊 Key Insights

- **Information Friction**: Watch how forecasts lag behind reality after shocks
- **Network Effects**: Different topologies produce different propagation patterns
- **Error Distribution**: Node colors show which agents have higher forecast errors

## 🛠️ Tech Stack

- **Streamlit** - Web interface
- **PyTorch** - Neural network agents (LSTM)
- **NetworkX** - Graph/network modeling
- **Matplotlib** - Visualization

## 📄 License

MIT License - Feel free to use and modify!
