from collections import defaultdict

class Graph:
    def __init__(self, num_nodes):
        self.num_nodes = num_nodes
        # Adjacency list: node -> list of tuples (neighbor, distance, interaction_frequency)
        self.adj = defaultdict(list)
        self.edges = []
        
    def add_edge(self, u, v, freq, dist):
        self.adj[u].append((v, dist, freq))
        self.adj[v].append((u, dist, freq))
        self.edges.append((u, v))
        
    def get_neighbors(self, u):
        return self.adj[u]
        
    def get_degrees(self):
        """Returns a dict mapping node to its degree."""
        return {node: len(neighbors) for node, neighbors in self.adj.items()}
        
    def get_super_spreaders(self, top_n=10):
        """Identify high-degree nodes."""
        degrees = self.get_degrees()
        sorted_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)
        return sorted_nodes[:top_n]
        
    def find_communities(self):
        """
        Simple connected components search (can map to clustering).
        For advanced clustering in large networks, specialized modules are better,
        but standard BFS component search scales cleanly.
        """
        visited = set()
        components = []
        
        for node in range(self.num_nodes):
            if node not in visited:
                comp = []
                queue = [node]
                visited.add(node)
                
                while queue:
                    curr = queue.pop(0)
                    comp.append(curr)
                    for neighbor, _, _ in self.adj[curr]:
                        if neighbor not in visited:
                            visited.add(neighbor)
                            queue.append(neighbor)
                components.append(comp)
        return components
