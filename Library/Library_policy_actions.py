"""
Library_actions.py - Action-selection utilities.

Contents
--------
test_policy - Simple CartPole-style heuristic policy.
egreedy     - Epsilon-greedy action sampler over Q-values.
softmax     - Boltzmann action distribution.
argmax      - np.argmax with random tie breaking.
"""
import numpy as np


# Example test policy: move left if pole angle is negative, right if pole angle is positive (this is a very simple heuristic that can solve the TSP environment to some extent, but is not optimal).
@staticmethod
def test_policy(obs):
    angle = obs[2]
    return 0 if angle < 0 else 1


def egreedy(Qa_s, eps):
    """
    Sample one action using epsilon-greedy policy
    Qa_s: 1D array of Q-values for current state's actions
    eps: epsilon in the closed boundary [0,1]
    """
    n_A = len(Qa_s)     # number of actions
    greedy_a = argmax(Qa_s)  # tie breaking argmax()
    # Base probability for all actions, fill probs matrix with the same values (will not sum up to 1 yet)
    probs = np.full(n_A, eps / n_A, dtype=float)
    # Greedy action gets the remaining probability mass (1 - eps) plus its share of the exploration probability (eps/n_A)
    probs[greedy_a] = 1.0 - eps * (n_A - 1) / n_A
    selected_action = np.random.choice(n_A, p=probs)
    # Sample action from this distribution
    return selected_action


def softmax(x, temp):   # aka Boltzmann policy (Mentioned as Boltzmann in the assignment)
    ''' Computes the softmax of vector x with temperature parameter 'temp' '''
    x = x / temp # scale by temperature
    z = x - max(x) # substract max to prevent overflow of softmax
    selected_action = np.exp(z)/np.sum(np.exp(z)) # compute softmax
    return selected_action


def argmax(x):
    ''' Own variant of np.argmax with random tie breaking '''
    try:
        return np.random.choice(np.where(x == np.max(x))[0])
    except:
        return np.argmax(x)
