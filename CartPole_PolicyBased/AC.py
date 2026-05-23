"Import modules"
import torch
import numpy as np

"Import functions and classes"
from Agent import BaseAgent
from Library.Helper_progress import _create_step_progress_bar


class AC_Agent(BaseAgent):

    def __init__(self, actor_hidden_nn=np.array([16, 16]),
                 critic_hidden_nn=np.array([64, 64]),
                 actor_lr=0.001, critic_lr=0.001,
                 gamma=0.99):

        super().__init__(
            actor_hidden_nn=actor_hidden_nn,
            critic_hidden_nn=critic_hidden_nn,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
            gamma=gamma,
            use_critic=True,
            critic_type='V',
        )

    def update(self, **kwargs):
        """
        Updates the actor and critic networks with
        the given states, rewards and log_probs
        """
        states = kwargs["states"]
        rewards = kwargs["rewards"]
        log_probs = kwargs["log_probs"]

        "Determine the monte carlo return"
        G_t = self.compute_discounted_returns(rewards).detach()

        "We need to stack the list of tensors into one tensor"
        log_probs = torch.stack(log_probs)

        "Determine the policy loss. Since we're summing tensors we need to not use np.sum"
        actor_loss = -torch.sum(G_t * log_probs)

        "Make a tensor of the states"
        states_tensor = torch.as_tensor(states, dtype=torch.float32)

        "Make sure the dimension goes from (something, 1) to (something,)"
        assert self.critic is not None
        assert self.critic_optimizer is not None
        critic_values = self.critic(states_tensor).squeeze()

        "Determine the value loss. Since we're summing tensors we need to not use np.sum"
        critic_loss = torch.sum((G_t - critic_values) ** 2)

        """
        Reset the actor loss gradient to zero
        Determine how weights need to be updated
        and update the weights
        """
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        "Now do the same for the critic part"
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()


def run_ac(agent: AC_Agent, env, n_timesteps=1000000, eval_interval=250,
           enable_progress_bar=True, progress_bar_desc="Env Steps", progress_bar_position=None,
           shared_step_counter=None):
    """
    Run one AC training repetition.
    Progress handling matches the REINFORCE shared-counter pattern:
    - optional local tqdm when running single-process
    - optional shared_step_counter for parent-owned parallel progress bars
    """

    "Keep track of the actions, states, log_probs and rewards"
    states = []
    log_probs = []
    rewards = []



    "Retrieve the initial state from the environment"
    state, info = env.reset()

    "Introduce some other useful parameters"
    iteration = 0
    episode_done = False

    "Keep track of return and timestep at evaluated timesteps"
    eval_return = []
    eval_timestep = []

    "Build a progressbar"
    pbar = _create_step_progress_bar(
        total=n_timesteps,
        desc=progress_bar_desc,
        position=progress_bar_position,
        leave=False,
    ) if enable_progress_bar else None

    last_progress_update = 0

    try:
        "Calculate episode return for evaluation. This is a noisy estimate of the current policy performance, but it's much faster than calling agent.evaluate() at every eval_interval, which would significantly increase the runtime of your experiments."
        episode_return = 0
        previous_episode_return = 0
        "Loop until the max. number of timesteps is reached, but don't cut off an episode early"
        while iteration < n_timesteps:
            "Choose the action to take"
            action, log_prob = agent.select_action(state)
            
            
            "Receive the next state, reward and whether the agent is terminated/truncated"
            next_state, reward, terminated, truncated, info = env.step(action)

            "The episode is done if the agent terminates/truncates"
            episode_done = terminated or truncated

            "Store the reward, state and log probability"
            rewards.append(reward)
            states.append(state)
            log_probs.append(log_prob)
            episode_return += reward

            "Update the state"
            state = next_state

            "Increase the iteration counter by 1"
            iteration += 1

            "Update the progress bar and shared counter periodically"
            if (iteration - last_progress_update) >= 512 or iteration >= n_timesteps:
                progress_delta = iteration - last_progress_update
                if pbar is not None:
                    pbar.update(progress_delta)
                if shared_step_counter is not None:
                    shared_step_counter.value = min(iteration, n_timesteps)
                last_progress_update = iteration

            "Store the timestep and return at the correct interval"
            if iteration % eval_interval == 0:
                # evaluation is slow, so we use the last full episode return as a proxy for the current policy performance. This is a common practice in RL when evaluation is expensive, but it can be noisy. For more accurate evaluation, you could call agent.evaluate() here, but be aware that this will significantly increase the runtime of your experiments.
                "More accurate evaluation (uncomment if you want to use it, but be aware that this will significantly increase the runtime of your experiments)"
                eval_return.append(agent.evaluate(n_eval_episodes=5, max_steps=env.max_episode_length))
                "Noisy evaluation (fast)"
                # eval_return.append(previous_episode_return)
                eval_timestep.append(iteration)

            "If the agent terminates:"
            if episode_done:
                "Reset the environment"
                state, info = env.reset()
                previous_episode_return = episode_return
                episode_return = 0

                "Update the actor and critic networks"
                agent.update(states=np.array(states), rewards=np.array(rewards), log_probs=log_probs)

                "Reset the rewards and log probs array"
                rewards = []
                log_probs = []
                states = []

    finally:
        if shared_step_counter is not None:
            shared_step_counter.value = min(iteration, n_timesteps)
        if pbar is not None:
            pbar.close()
        env.close()

    "When we're done we want the timesteps and the return"
    return eval_return, eval_timestep

