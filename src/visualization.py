import plotly.graph_objects as go
import pandas as pd
import numpy as np

def plot_epidemic_curve(history_list):
    if not history_list:
        return go.Figure()
        
    df = pd.DataFrame(history_list)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['day'], y=df['healthy'], mode='lines', name='Healthy', line=dict(color='blue')))
    fig.add_trace(go.Scatter(x=df['day'], y=df['infected'], mode='lines', name='Infected', line=dict(color='red')))
    fig.add_trace(go.Scatter(x=df['day'], y=df['recovered'], mode='lines', name='Recovered', line=dict(color='green')))
    if 'dead' in df.columns:
        fig.add_trace(go.Scatter(x=df['day'], y=df['dead'], mode='lines', name='Deceased', line=dict(color='black')))
    
    fig.update_layout(
        title='Disease Spread Epidemic Curve (S-I-R-D)',
        xaxis_title='Days',
        yaxis_title='Population',
        template='plotly_white'
    )
    return fig

def plot_daily_new_cases(history_list):
    if not history_list:
         return go.Figure()
         
    df = pd.DataFrame(history_list)
    fig = go.Figure(data=[go.Bar(x=df['day'], y=df['new_cases'], marker_color='orange')])
    fig.update_layout(
        title='Daily New Infections',
        xaxis_title='Days',
        yaxis_title='New Cases',
        template='plotly_white'
    )
    return fig

def get_network_plot_data(graph, status_array):
    # For large graphs, plotting everything freezes browser. Plot a subgraph of top connections.
    import networkx as nx
    
    degrees = graph.get_degrees()
    # Find active boundary (highest degrees + current infected)
    infected_nodes = np.where(status_array == 'infected')[0]
    
    # Grab subset: 50 infected, 50 random healthy to show contrast
    subset = list(np.random.choice(infected_nodes, size=min(50, len(infected_nodes)), replace=False))
    healthy_nodes = np.where(status_array == 'healthy')[0]
    subset += list(np.random.choice(healthy_nodes, size=min(50, len(healthy_nodes)), replace=False))
    
    if not subset:
        return go.Figure()
        
    # Induce subgraph
    G = nx.Graph()
    for u in subset:
        for v, dist, _ in graph.adj[u]:
            if v in subset:
                G.add_edge(u, v)
                
    if nx.is_empty(G):
        return go.Figure()
        
    pos = nx.spring_layout(G, seed=42)
    
    edge_x, edge_y = [], []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=0.5, color='#888'),
        hoverinfo='none', mode='lines')
        
    node_x, node_y, node_color = [], [], []
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        col = 'red' if status_array[node] == 'infected' else 'blue'
        col = 'green' if status_array[node] == 'recovered' else col
        col = 'black' if status_array[node] == 'dead' else col
        node_color.append(col)
        
    node_trace = go.Scatter(
        x=node_x, y=node_y, mode='markers',
        hoverinfo='text',
        marker=dict(color=node_color, size=10, line_width=2))
        
    fig = go.Figure(data=[edge_trace, node_trace],
             layout=go.Layout(
                title='<br>Contact Network Subgraph',
                showlegend=False,
                hovermode='closest',
                margin=dict(b=20,l=5,r=5,t=40),
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False))
             )
    return fig
