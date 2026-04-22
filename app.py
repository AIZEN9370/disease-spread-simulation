import streamlit as st
import pandas as pd
import pathlib
import time
import os

from src.data_generator import generate_datasets
from src.ml_model import InfectionPredictor
from src.simulation import SimulationEngine
from src.visualization import plot_epidemic_curve, plot_daily_new_cases, get_network_plot_data

st.set_page_config(page_title="Disease Spread Simulator", layout="wide")
st.title("🦠 Disease Spread Simulation using Graph & BFS Models")

# Setup Data Paths
data_dir = pathlib.Path(__file__).parent.resolve() / "data"
people_file = data_dir / "people.csv"
interactions_file = data_dir / "interactions.csv"

# Sidebar Scenarios
st.sidebar.header("Epidemiological Controls")
days_to_run = st.sidebar.slider("Days to Simulate", 10, 100, 30, step=1)
mask_compliance = st.sidebar.slider("Mask Compliance Rate", 0.0, 1.0, 0.5, step=0.1)
vax_rate = st.sidebar.slider("Vaccination Coverage", 0.0, 1.0, 0.4, step=0.1)
lockdown_level = st.sidebar.slider("Lockdown Factor (0=Open, 1=Total Lockdown)", 0.0, 1.0, 0.0, step=0.1)
interaction_modifier = st.sidebar.slider("Interaction Intensity Scaling", 0.1, 2.0, 1.0, step=0.1)

col1, col2 = st.sidebar.columns(2)
if col1.button("Generate World Data"):
    with st.spinner("Generating 1000+ nodes and edges..."):
        generate_datasets(num_people=1000, num_edges=5000, output_dir=str(data_dir))
        st.session_state.clear() # Clear state when new data is generated
        st.success("Generated!")

if not os.path.exists(people_file):
    st.warning("Please click 'Generate World Data' on the sidebar.")
    st.stop()

# Initialize Engine
if 'engine' not in st.session_state:
    with st.spinner("Training predictive Model and assembling BFS engine..."):
        p_df = pd.read_csv(people_file)
        i_df = pd.read_csv(interactions_file)
        
        predictor = InfectionPredictor(use_rf=False)
        predictor.train()
        
        engine = SimulationEngine(p_df, i_df, predictor)
        st.session_state['engine'] = engine
        st.session_state['ran'] = False
else:
    engine = st.session_state['engine']

if st.sidebar.button("Run / Resume Simulation"):
    with st.spinner(f"Simulating BFS over {days_to_run} days..."):
        engine.apply_scenario(mask_compliance, vax_rate, lockdown_level, interaction_modifier)
        for _ in range(days_to_run):
            engine.step()
        st.session_state['ran'] = True

if st.session_state.get('ran', False):
    tab1, tab2, tab3 = st.tabs(["Epidemic Curves", "Super-Spreaders & Network", "Daily Metrics"])
    
    with tab1:
        st.plotly_chart(plot_epidemic_curve(engine.history), use_container_width=True)
        
    with tab2:
        st.subheader("Community Structure & High-Risk Hubs")
        colA, colB = st.columns(2)
        top_hubs = engine.graph.get_super_spreaders(top_n=5)
        hub_df = pd.DataFrame(top_hubs, columns=['Person ID', 'Interaction Degree (Connections)'])
        colA.markdown("Highest Degree Nodes (Super-Spreaders):")
        colA.table(hub_df)
        
        comps = engine.graph.find_communities()
        colB.markdown(f"Total Disjoint Communities Detached by Lockdown: **{len(comps)}**")
        
        st.plotly_chart(get_network_plot_data(engine.graph, engine.status), use_container_width=True)
        
    with tab3:
        st.plotly_chart(plot_daily_new_cases(engine.history), use_container_width=True)
else:
     st.info("Set your parameters on the left and click **Run / Resume Simulation** to begin!")
