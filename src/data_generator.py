import pandas as pd
import numpy as np
import random
import os

def generate_datasets(num_people=1000, num_edges=5000, output_dir="data"):
    np.random.seed(42)
    random.seed(42)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate People
    ages = np.random.normal(loc=35, scale=15, size=num_people).astype(int)
    ages = np.clip(ages, 5, 90) # Bound ages cleanly
    city_areas = ["North", "South", "East", "West", "Downtown"]
    
    people_data = {
        "person_id": np.arange(num_people),
        "age": ages,
        "city_area": np.random.choice(city_areas, num_people),
        "vaccinated": np.random.choice([0, 1], size=num_people, p=[0.4, 0.6]),
        "mask_usage": np.random.choice([0, 1], size=num_people, p=[0.5, 0.5]),
        "health_status": ["healthy"] * num_people # Start all healthy
    }
    
    # Introduce initial infections (e.g. 5 people)
    initial_infections = random.sample(range(num_people), 5)
    for idx in initial_infections:
        people_data["health_status"][idx] = "infected"
        
    df_people = pd.DataFrame(people_data)
    
    # Generate Interactions using a preferential attachment flavor to create social hubs
    # For simplicity, we just generate random pairs. 
    # To mimic real hubs, we select heavily from a subset.
    hubs = np.random.choice(np.arange(num_people), size=int(num_people*0.05), replace=False)
    
    edges = set()
    while len(edges) < num_edges:
        if random.random() < 0.2:
            p1 = random.choice(hubs)
        else:
            p1 = random.randint(0, num_people - 1)
            
        p2 = random.randint(0, num_people - 1)
        
        if p1 != p2:
            # Undirected logic for edges
            e = tuple(sorted([p1, p2]))
            edges.add(e)
            
    interactions = []
    for p1, p2 in edges:
        # Distance (spatial proximity factor): 0 to 10
        dist = round(random.uniform(0.5, 10.0), 2)
        # Interaction frequency factor: 0.1 to 1.0
        freq = round(random.uniform(0.1, 1.0), 2)
        interactions.append([p1, p2, freq, dist])
        
    df_interactions = pd.DataFrame(interactions, columns=["person1_id", "person2_id", "interaction_frequency", "distance"])
    
    # Save
    df_people.to_csv(os.path.join(output_dir, "people.csv"), index=False)
    df_interactions.to_csv(os.path.join(output_dir, "interactions.csv"), index=False)
    print(f"Datasets generated in {output_dir}/")

if __name__ == "__main__":
    generate_datasets()
