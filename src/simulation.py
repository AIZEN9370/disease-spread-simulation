import pandas as pd
import numpy as np
import random
from src.graph_model import Graph

class SimulationEngine:
    def __init__(self, people_df, interactions_df, ml_predictor):
        self.people_df = people_df.copy()
        self.interactions_df = interactions_df.copy()
        self.ml_predictor = ml_predictor
        
        self.num_nodes = len(self.people_df)
        self.graph = Graph(self.num_nodes)
        
        self.history = [] # Tracks daily macro stats
        self.current_day = 0
        
        # Build graph base edges
        for _, row in self.interactions_df.iterrows():
            u = int(row['person1_id'])
            v = int(row['person2_id'])
            self.graph.add_edge(u, v, row['interaction_frequency'], row['distance'])
            
        # Initial status tracking
        # Enforce consistent mapping: person_id == df index
        self.status = self.people_df['health_status'].values 
        self.days_infected = np.zeros(self.num_nodes)
        
    def apply_scenario(self, mask_compliance, vax_rate, lockdown_level, interaction_modifier):
        """
        Dynamically adjusts node properties based on user sliders.
        """
        np.random.seed(self.current_day)
        random.seed(self.current_day)
        
        # Adjust masks
        self.people_df['mask_usage'] = np.random.choice(
            [0, 1], size=self.num_nodes, p=[1-mask_compliance, mask_compliance]
        )
        
        # Override vaccinations if scenario asks for more
        current_vax = self.people_df['vaccinated'].mean()
        if vax_rate > current_vax:
            needed = int((vax_rate - current_vax) * self.num_nodes)
            unvaxxed_indices = self.people_df[self.people_df['vaccinated'] == 0].index.tolist()
            if needed > len(unvaxxed_indices):
                needed = len(unvaxxed_indices)
            new_vaxxed = random.sample(unvaxxed_indices, needed)
            self.people_df.loc[new_vaxxed, 'vaccinated'] = 1
            
        self.lockdown_level = lockdown_level
        self.interaction_modifier = interaction_modifier
        
    def step(self):
        """
        Executes one BFS layer sequence representing Day N.
        """
        self.current_day += 1
        
        # Find who is infected at the start of the day
        currently_infected = np.where(self.status == 'infected')[0]
        
        # Recovery logic: if infected for > 7 days, recover or die
        new_recoveries = 0
        new_deaths = 0
        for node in currently_infected:
            self.days_infected[node] += 1
            if self.days_infected[node] > 7:
                # Age-based mortality chance
                age = self.people_df.loc[node, 'age']
                mortality_rate = 0.01 # 1% base
                if age > 60:
                    mortality_rate += (age - 60) * 0.005 # Scaing up to ~15% for 90yo
                
                if random.random() < mortality_rate:
                    self.status[node] = 'dead'
                    new_deaths += 1
                else:
                    self.status[node] = 'recovered'
                    new_recoveries += 1
                
        # Re-fetch currently infected after recoveries
        currently_infected_pool = np.where(self.status == 'infected')[0]
        
        # Prepare batch prediction data for BFS traversal
        # To make it fast, we will collect all valid edges, construct a dataframe, and predict at once.
        exposure_pairs = []
        
        for infected_node in currently_infected_pool:
            neighbors = self.graph.get_neighbors(infected_node)
            for target_node, dist, freq in neighbors:
                # Lockdown physical edge cutting (chance to simply not meet)
                if random.random() < self.lockdown_level:
                    continue
                    
                # Only healthy nodes can get infected
                if self.status[target_node] == 'healthy':
                    exposure_pairs.append({
                        'infected_node': infected_node,
                        'target_node': target_node,
                        'distance': dist,
                        'interaction_frequency': freq * self.interaction_modifier
                    })

        new_infections_count = 0
        newly_infected_nodes = set()
        
        if exposure_pairs:
            exp_df = pd.DataFrame(exposure_pairs)
            
            # Fetch target node characteristics
            target_info = self.people_df.iloc[exp_df['target_node'].values][['age', 'vaccinated', 'mask_usage']].reset_index(drop=True)
            
            # Combine
            ml_features = pd.concat([target_info, exp_df[['interaction_frequency', 'distance']]], axis=1)
            
            # Predict probabilities
            probs = self.ml_predictor.predict_probability(ml_features)
            
            # Decide infections
            random_draws = np.random.rand(len(probs))
            infected_mask = random_draws < probs
            
            success_exposures = exp_df[infected_mask]
            
            for t_node in success_exposures['target_node'].unique():
                # Node becomes infected if ANY valid exposure triggers
                if t_node not in newly_infected_nodes:
                    self.status[t_node] = 'infected'
                    newly_infected_nodes.add(t_node)
                    new_infections_count += 1

        total_infected = np.sum(self.status == 'infected')
        total_recovered = np.sum(self.status == 'recovered')
        total_healthy = np.sum(self.status == 'healthy')
        total_dead = np.sum(self.status == 'dead')
        
        self.history.append({
            'day': self.current_day,
            'healthy': total_healthy,
            'infected': total_infected,
            'recovered': total_recovered,
            'dead': total_dead,
            'new_cases': new_infections_count
        })
        
        return self.history[-1]
