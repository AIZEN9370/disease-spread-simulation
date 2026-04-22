from src.data_generator import generate_datasets
import pandas as pd
from src.ml_model import InfectionPredictor
from src.simulation import SimulationEngine

print("Generating Data...")
generate_datasets(num_people=200, num_edges=500, output_dir="data")

print("Loading Data...")
p_df = pd.read_csv("data/people.csv")
i_df = pd.read_csv("data/interactions.csv")

print("Training Predictor...")
predictor = InfectionPredictor(use_rf=False)
predictor.train()

print("Setting up Engine...")
engine = SimulationEngine(p_df, i_df, predictor)
engine.apply_scenario(mask_compliance=1.0, vax_rate=1.0, lockdown_level=0.9, interaction_modifier=0.1)

print("Running 5 Days (Strict Scenario)...")
for _ in range(5):
    res = engine.step()
    print(res)

print("Test Completed Successfully!")
