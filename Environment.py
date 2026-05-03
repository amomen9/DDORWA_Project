"""
Environment.py - TSP problem instance (duration matrix, uncertainty matrix, and validation).
"""

from mylibrary import generate_random_duration_matrix, generate_random_uncertainty_matrix, tour_cost
import numpy as np

class StochasticTSPEnvironment:
    """Represents a TSP problem instance defined by a duration matrix."""

    def __init__(self, duration_matrix, uncertainty_matrix=None, initialize_model=True):
        self.durn           = [row[:] for row in duration_matrix]  # deep copy
        self.unc            = [row[:] for row in uncertainty_matrix] if uncertainty_matrix is not None else None
        
        if uncertainty_matrix is not None and len(duration_matrix) != len(uncertainty_matrix):
            raise ValueError("Duration and uncertainty matrices must have the same dimensions.")
        
        self.set_size       = 0
        self.n              = len(duration_matrix)
        self.n_states       = (self.n-1) * (2 ** (self.n-2))  # Number of states in the TSP MDP (Ref: slide 15 TSP constraints intuition)
        self.dp_table_shape = (self.n-1, 2 ** (self.n-2))  # Shape of DP table for TSP solver (Ref: slide 15 TSP constraints intuition)
        self.n_actions      = self.n - 1                      # Number of actions (choosing next city to visit)
        self.start_location = 1    # Starting city (depot) is always city 1 (index 0 in 0-indexed Python)
        self.goal_location  = 1    # Goal is to return to the starting city after visiting all others (index 0 in 0-indexed Python)

        # Initialize model
        self.initialize_model = initialize_model
        if self.initialize_model:
            self._construct_model()
 


    @classmethod
    def from_matrix(cls, matrix):
        """Create a TSP environment from an explicit duration matrix."""
        return cls(matrix)

    @classmethod
    def random_instance(cls, n, min_durn=1, max_durn=100, symmetric=True, seed=None):
        """Create a random TSP instance."""
        matrix = generate_random_duration_matrix(n, min_durn, max_durn, symmetric, seed)
        return cls(matrix)
    
    @classmethod
    def random_uncertainty_instance(cls, n, min_durn=1, max_durn=100, symmetric=True, seed=None):
        """Create a random TSP uncertainty instance."""
        matrix = generate_random_uncertainty_matrix(n, min_durn, max_durn, symmetric, seed)
        return cls(matrix)

    @classmethod
    def dp_table(cls, durn, unc=None):
        """Create a TSP environment from a duration matrix, and optionally an uncertainty matrix, for DP table solver."""
        return cls(durn, unc)
    
    def _state_to_location(self,state):
        ''' bring a state index to an (x,y) location of the agent '''
        return np.array(np.unravel_index(state,self.shape))
    
    def _location_to_state(self,location):
        ''' bring an (x,y) location of the agent to a state index '''
        return np.ravel_multi_index(location,self.shape)

    def _construct_model(self):
        ''' Constructs full p(s'|s,a) and r(s,a,s') arrays
            Stores these in self.p_sas and self.r_sas '''
            
        # Initialize transition and reward (cost) functions
        p_sas = np.zeros((self.n_states,self.n_actions,self.n_states))
        r_sas = np.zeros((self.n_states,self.n_actions,self.n_states)) + self.reward_per_step # set all rewards to the default value
        
        for s in range(self.n_states):
            for a in range(self.n_actions):
                s_location       = self._state_to_location(s)  
                    
                # if s is goal state (terminal) make it a self-loop without rewards
                state_is_a_goal  = np.any([np.all(goal_location == s_location) for goal_location in self.goal_locations])
                if state_is_a_goal: 
                    # Make actions from this state a self-loop with 0 reward.
                    p_sas[s,a,s] = 1.0 
                    r_sas[s,a,]  = np.zeros(self.n_states)  
                else:
                    # check what happens if the wind blows:
                    next_location_with_wind     = np.copy(s_location) 
                    next_location_with_wind    += self.action_effects[a] # effect of action
                    next_location_with_wind     = np.clip(next_location_with_wind,(0,0),np.array(self.shape)-1) # bound within grid
                    next_location_with_wind[1] += self.winds[next_location_with_wind[0]] # Apply effect of wind
                    next_location_with_wind     = np.clip(next_location_with_wind,(0,0),np.array(self.shape)-1) # bound within grid
                    next_state_with_wind        = self._location_to_state(next_location_with_wind)   
                    
                    # Update p_sas and r_sas
                    p_sas[s,a,next_state_with_wind] += self.wind_blows_proportion
                    for (i,goal) in enumerate(self.goal_locations):
                        if np.all(next_location_with_wind == goal): # reached a goal!
                            r_sas[s,a,next_state_with_wind]  = self.goal_rewards[i]
                    
                    # check what happens if the wind does not blow:
                    next_location_without_wind  = np.copy(s_location)
                    next_location_without_wind += self.action_effects[a] # effect of action
                    next_location_without_wind  = np.clip(next_location_without_wind,(0,0),np.array(self.shape)-1) # bound within grid
                    next_state_without_wind     = self._location_to_state(next_location_without_wind)
    
                    # Update p_sas and r_sas
                    p_sas[s,a,next_state_without_wind] += (1-self.wind_blows_proportion)
                    for (i,goal) in enumerate(self.goal_locations):
                        """
                        This line below used to be
                        if np.all(next_state_without_wind == goal): # reached a goal!
                        But this was inconsistent with the similar loop used when wind does blow
                        """
                        if np.all(next_location_without_wind == goal): # reached a goal!
                            r_sas[s,a,next_state_without_wind]  = self.goal_rewards[i] 

        self.p_sas = p_sas
        self.r_sas = r_sas
        return 


    def get_duration(self, i, j):
        return self.durn[i][j]

    def get_num_cities(self):
        return self.n

    def validate_tour(self, tour):
        """Check Hamiltonian-tour validity (Ref: slide 15 TSP constraints intuition)."""
        if len(tour) != self.n + 1:
            return False
        if tour[0] != 0 or tour[-1] != 0:
            return False
        visited = set(tour[1:-1])
        return len(visited) == self.n - 1 and visited == set(range(1, self.n))

    def tour_cost(self, tour):
        """Compute the total travel cost of a tour."""
        return tour_cost(self.durn, tour)

    def __str__(self):
        lines = [f"TSP Instance with {self.n} cities", "duration matrix:"]
        header = "     " + "".join(f"{j + 1:>6}" for j in range(self.n))
        lines.append(header)
        lines.append("     " + "-" * (6 * self.n))
        for i in range(self.n):
            row = f"{i + 1:>3} |" + "".join(f"{self.durn[i][j]:>6}" for j in range(self.n))
            lines.append(row)
        return "\n".join(lines)
