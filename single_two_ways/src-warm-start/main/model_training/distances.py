def create_complete_distances(distances):
    # Get all unique locations
    locations = set()
    for loc1, loc2 in distances:
        locations.add(loc1)
        locations.add(loc2)
    locations = list(locations)

    # Create temporary matrix for Floyd-Warshall
    dist_matrix = {}
    for loc1 in locations:
        dist_matrix[loc1] = {}
        for loc2 in locations:
            if loc1 == loc2:
                dist_matrix[loc1][loc2] = 0
            elif (loc1, loc2) in distances:
                dist_matrix[loc1][loc2] = distances[(loc1, loc2)]
            elif (loc2, loc1) in distances:
                dist_matrix[loc1][loc2] = distances[(loc2, loc1)]
            else:
                dist_matrix[loc1][loc2] = float('inf')

    # Floyd-Warshall algorithm
    for k in locations:
        for i in locations:
            for j in locations:
                if dist_matrix[i][j] > dist_matrix[i][k] + dist_matrix[k][j]:
                    dist_matrix[i][j] = dist_matrix[i][k] + dist_matrix[k][j]

    # Convert back to original format
    complete_distances = {}
    for i in locations:
        for j in locations:
            if i != j:  # Skip self-connections
                if dist_matrix[i][j] == float('inf'):
                    # Assign a large but finite distance for unreachable pairs
                    complete_distances[(i, j)] = 999.9
                else:
                    complete_distances[(i, j)] = dist_matrix[i][j]

    return complete_distances

_distances = {
    ("J", "E"): 3.1, 
    ("E", "G"): 3.5, 
    ("E", "F"): 4.0, 
    ("F", "HI"): 2.5, 
    ("G", "HI"): 3.7, 
    ("E", "D"): 5.3,
    ("E", "C"): 4.9, 
    ("C", "B"): 4.1, 
    ("D", "C"): 5.9, 
    ("D", "B"): 7.8, 
    ("E", "B"): 6.8, 
    ("B", "A"): 3.6, 
    ("J", "K"): 4.0, 
    ("J", "L"): 6.0, 
    ("L", "D"): 1.3, 
    ("K", "D"): 1.3, 
    ("E", "L"): 7.1, 
    ("E", "K"): 4.8
}

distances = create_complete_distances(_distances)
