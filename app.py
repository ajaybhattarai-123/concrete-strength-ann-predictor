import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import joblib
import plotly.graph_objects as go
import os

# --- MODEL ARCHITECTURE (Strictly Preserved) ---
class ConcreteANN(nn.Module):
    def __init__(self, dropout_rate1=0.05, dropout_rate2=0.05):
        super(ConcreteANN, self).__init__()
        self.fc1 = nn.Linear(8, 32)
        self.bn1 = nn.BatchNorm1d(32) 
        self.fc2 = nn.Linear(32, 32)
        self.bn2 = nn.BatchNorm1d(32) 
        self.fc3 = nn.Linear(32, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.fc3(x)
        return x

# --- RESOURCE LOADING ---
@st.cache_resource
def load_assets():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    scaler = joblib.load(os.path.join(script_dir, 'concrete_scaler.joblib'))
    model = ConcreteANN()
    model.load_state_dict(torch.load(os.path.join(script_dir, 'concrete_model_weights.pt'), map_location=torch.device('cpu')))
    model.eval()
    return scaler, model

# --- FULLY CONNECTED NEURAL VISUALIZER ---
def draw_full_connected_nn(model, raw_inputs, normalized_inputs, prediction):
    layers = [8, 32, 32, 1]
    x_coords = [0, 2.5, 5.0, 7.5] # Wide horizontal spacing
    layer_names = ["Input Features", "Hidden Layer 1", "Hidden Layer 2", "Prediction"]
    feature_names = ["Cement", "Slag", "Fly Ash", "Water", "Superplasticizer", "Coarse Agg", "Fine Agg", "Age"]
    
    fig = go.Figure()
    nodes_x, nodes_y, node_hover, node_text, node_color, node_size = [], [], [], [], [], []

    # 1. Calculate Node Positions
    for i, num_nodes in enumerate(layers):
        y_spread = 15 if i == 0 else num_nodes # High margin for input layer
        y = list(np.linspace(-(y_spread/2), y_spread/2, num_nodes))
        
        for j in range(num_nodes):
            nodes_x.append(x_coords[i])
            nodes_y.append(y[j])
            
            # Gray for Input/Output, White for Hidden
            if i == 0 or i == 3:
                node_color.append("lightgray")
                node_size.append(22)
            else:
                node_color.append("white")
                node_size.append(15) # 0.7x size for hidden layers

            # Hover/Text logic
            if i == 0:
                node_text.append(f"  {feature_names[j]}")
                node_hover.append(f"<b>{feature_names[j]}</b><br>Raw: {raw_inputs[0][j]:.2f}")
            elif i == 1:
                weights = model.fc1.weight[j].detach().numpy()
                w_str = "<br>".join([f"{feature_names[idx]}: {w:.4f}" for idx, w in enumerate(weights)])
                node_text.append("")
                node_hover.append(f"<b>Node {j} (H1)</b><br>Bias: {model.fc1.bias[j].item():.4f}<br><b>Incoming Weights:</b><br>{w_str}")
            elif i == 2:
                weights = model.fc2.weight[j].detach().numpy()
                w_str = "<br>".join([f"From H1 Node {idx}: {w:.4f}" for idx, w in enumerate(weights[:10])])
                node_text.append("")
                node_hover.append(f"<b>Node {j} (H2)</b><br>Bias: {model.fc2.bias[j].item():.4f}<br><b>Incoming Weights (1-10):</b><br>{w_str}<br>...")
            else:
                node_text.append("")
                node_hover.append(f"<b>Output Node</b>")

    # 2. DRAW ALL CONNECTIONS (No nodes skipped)
    # Total connections = (8*32) + (32*32) + (32*1) = 1,312 lines
    for i in range(len(layers) - 1):
        # We find the indices for the current layer and next layer nodes in the master list
        current_layer_indices = [idx for idx, val in enumerate(nodes_x) if val == x_coords[i]]
        next_layer_indices = [idx for idx, val in enumerate(nodes_x) if val == x_coords[i+1]]
        
        for curr_idx in current_layer_indices:
            for next_idx in next_layer_indices:
                fig.add_trace(go.Scatter(
                    x=[nodes_x[curr_idx], nodes_x[next_idx]],
                    y=[nodes_y[curr_idx], nodes_y[next_idx]],
                    mode='lines',
                    line=dict(color='rgba(30,30,30,0.15)', width=0.5), # Transparent dark lines
                    hoverinfo='none',
                    showlegend=False
                ))

    # 3. Draw Nodes on top of lines
    fig.add_trace(go.Scatter(
        x=nodes_x, y=nodes_y,
        mode='markers+text',
        marker=dict(size=node_size, color=node_color, line=dict(width=2, color='black')),
        text=node_text, textposition="middle left",
        hovertext=node_hover, hoverinfo='text',
        showlegend=False
    ))

    # Right-side Result Box
    fig.add_annotation(
        x=x_coords[3] + 0.6, y=0,
        text=f"<b>PREDICTED STRENGTH:</b><br><span style='font-size:15px; color:#1f77b4;'>{prediction:.2f} MPa</span>",
        showarrow=True, arrowhead=2, ax=60, ay=0,
        bgcolor="#f0f2f6", bordercolor="black", borderwidth=2, borderpad=10
    )

    fig.update_layout(
        xaxis=dict(showgrid=False, zeroline=False, tickmode='array', tickvals=x_coords, ticktext=layer_names, range=[-1.5, 11]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor='white', height=850, margin=dict(l=150, r=150, t=20, b=20)
    )
    return fig

# --- STREAMLIT UI ---
st.set_page_config(page_title="Concrete AI Architect", layout="wide")
st.title("ANN Model for concrete compressive strength prediction")

try:
    scaler, model = load_assets()
    
    st.sidebar.header("Mix Design Inputs")
    params = [
        st.sidebar.number_input("Cement (kg/m³)", 100.0, 600.0, 280.0),
        st.sidebar.number_input("Slag (kg/m³)", 0.0, 400.0, 0.0),
        st.sidebar.number_input("Fly Ash (kg/m³)", 0.0, 300.0, 0.0),
        st.sidebar.number_input("Water (kg/m³)", 100.0, 300.0, 180.0),
        st.sidebar.number_input("Superplasticizer (kg/m³)", 0.0, 40.0, 0.0),
        st.sidebar.number_input("Coarse Aggregate (kg/m³)", 700.0, 1200.0, 950.0),
        st.sidebar.number_input("Fine Aggregate (kg/m³)", 500.0, 1000.0, 800.0),
        st.sidebar.slider("Age (Days)", 1, 365, 28)
    ]

    if st.button("Run Prediction & Generate Full Architecture"):
        raw_data = np.array([params])
        norm_data = scaler.transform(raw_data)
        
        with torch.no_grad():
            pred = model(torch.tensor(norm_data, dtype=torch.float32)).item()

        # PREDICTION AT TOP (STRICTLY PRESERVED)
        st.success(f"#### Predicted Compressive Strength: {pred:.2f} MPa")
        
        st.subheader("Model Architecture Visualization")
        
        # GENERATE MAP
        fig = draw_full_connected_nn(model, raw_data, norm_data, pred)
        st.plotly_chart(fig, use_container_width=True)

except Exception as e:
    st.error(f"Error: {e}")