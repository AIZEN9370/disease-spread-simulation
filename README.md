# Disease Spread Simulation (S-I-R-D)

A real-world deterministic simulation system modeling how diseases transmit across social populations mimicking real-world epidemiological topologies. 

Combines Graph-based Algorithms (`Breadth-First Search`) for physical transmission mapping and Machine Learning (`Logistic Regression`) assessing biological probabilities.

## Features
- Scalable custom Graph Engine handling Adjacency matrices natively in Python.
- BFS engine mapping daily infection waves while integrating strict real-time lockdown & mask parameters.
- Machine Learning models analyzing interaction distances, frequencies, age, and vaccines to calculate exact transmission risk.
- Native age-scaled Mortality modeling (Dead lines in S-I-R graphs).
- Interactive Streamlit Dashboard leveraging Plotly network graphing.

## Setup
1. Clone the repository natively.
2. `pip install -r requirements.txt`
3. Launch: `python -m streamlit run app.py`
