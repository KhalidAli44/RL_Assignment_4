import os
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import wandb

from config import SAC_CONFIG, PPO_CONFIG, TD3_CONFIG, ENVIRONMENTS

def log(message):
    with open("output.log", "a") as f:
        print(message)
        f.write(message)
        f.write("\n")
        f.flush()

def create_directories(agent_name, env_name):
    """Create necessary directories for saving models, videos, and figures."""
    base_dir = os.path.join("results", env_name, agent_name)
    os.makedirs(base_dir, exist_ok=True)

    models_dir = os.path.join(base_dir, "models")
    videos_dir = os.path.join(base_dir, "videos")
    figures_dir = os.path.join(base_dir, "figures")
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(videos_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    
    return models_dir, videos_dir, figures_dir

def train_agent(agent, env, config, num_episodes, success_threshold):
    """Train the agent on the environment."""
    log(f"Starting training for {num_episodes} episodes")

    agent_name = type(agent).__name__
    env_name = env.spec.id
    is_ppo = "PPO" in agent_name
    is_sac = "SAC" in agent_name
    is_td3 = "TD3" in agent_name
    
    run = wandb.init(project="CMPS458_Assignment4", name=f"{agent_name}_{env_name}", config={**config, "env_id": env_name, "agent": agent_name})
    
    episode_returns = []
    episode_lengths = []

    actor_loss = 0
    critic_loss = 0
    critic_1_loss = 0
    critic_2_loss = 0
    alpha = 0
    avg_return_200 = 0

    steps = 1
    trajectory_steps = 0
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_return = 0
        episode_length = 0
        done = False
        
        while not done:
            action = agent.select_action(state, test=False)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.store_transition(state, action, next_state, reward, done)
            
            episode_return += reward
            episode_length += 1
            state = next_state

            steps += 1
            if is_ppo:
                trajectory_steps += 1

            # Update logic differs between SAC, PPO, and TD3
            if is_sac and (steps + 1) % agent.update_frequency == 0:
                alpha, actor_loss, critic_1_loss, critic_2_loss = agent.update()
            elif is_td3 and (steps + 1) % agent.update_frequency == 0:
                temp_actor_loss, critic_1_loss, critic_2_loss = agent.update()
                if temp_actor_loss is not None:
                    actor_loss = temp_actor_loss
            elif is_ppo and trajectory_steps >= agent.update_frequency:
                actor_loss, critic_loss = agent.update(next_state)
                trajectory_steps = 0
        
        episode_returns.append(episode_return)
        episode_lengths.append(episode_length)
        
        if len(episode_returns) >= 200:
            avg_return_200 = np.mean(episode_returns[-200:])
        else:
            avg_return_200 = np.mean(episode_returns)

        # Log based on agent type
        if is_sac:
            log(f"Episode {episode + 1}/{num_episodes}, Return: {episode_return:.2f}, Length: {episode_length}, Average Return (Last 200): {avg_return_200:.2f}, Entropy Coefficient: {alpha: .4f}, Actor Loss: {actor_loss:.4f}, Critic1 Loss: {critic_1_loss:.4f}, Critic2 Loss: {critic_2_loss:.4f}")
            wandb.log({
                "Return": episode_return,
                "Length": episode_length,
                "Average Return (Last 200)": avg_return_200,
                "Entropy Coefficient": alpha,
                "Actor Loss": actor_loss,
                "Critic1 Loss": critic_1_loss,
                "Critic2 Loss": critic_2_loss
            })
        elif is_td3:
            log(f"Episode {episode + 1}/{num_episodes}, Return: {episode_return:.2f}, Length: {episode_length}, Average Return (Last 200): {avg_return_200:.2f}, Actor Loss: {actor_loss:.4f}, Critic1 Loss: {critic_1_loss:.4f}, Critic2 Loss: {critic_2_loss:.4f}")
            wandb.log({
                "Return": episode_return,
                "Length": episode_length,
                "Average Return (Last 200)": avg_return_200,
                "Actor Loss": actor_loss,
                "Critic1 Loss": critic_1_loss,
                "Critic2 Loss": critic_2_loss
            })
        elif is_ppo:
            log(f"Episode {episode + 1}/{num_episodes}, Return: {episode_return:.2f}, Length: {episode_length}, Average Return (Last 200): {avg_return_200:.2f}, Actor Loss: {actor_loss:.4f}, Critic Loss: {critic_loss:.4f}")
            wandb.log({
                "Return": episode_return,
                "Length": episode_length,
                "Average Return (Last 200)": avg_return_200,
                "Actor Loss": actor_loss,
                "Critic Loss": critic_loss
            })

        if avg_return_200 >= success_threshold:
            log(f"Solved environment in {episode + 1} episodes!")
            break
    
    log(f"Training completed. Final average return: {avg_return_200:.2f}")
    return episode_returns, episode_lengths


def test_agent(agent, env, num_episodes):
    """Test the agent on the environment for num_episodes."""
    log(f"Starting testing for {num_episodes} episodes")
    
    episode_returns = []
    episode_lengths = []
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_return = 0
        episode_length = 0
        done = False
        
        while not done:
            action = agent.select_action(state, test=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            episode_return += reward
            episode_length += 1
            state = next_state
        
        episode_returns.append(episode_return)
        episode_lengths.append(episode_length)
        
        log(f"Test Episode {episode + 1}/{num_episodes}, Return: {episode_return:.2f}, Length: {episode_length}")
    
    avg_return = np.mean(episode_returns)
    log(f"Testing completed. Average return: {avg_return:.2f}")
    return episode_returns, episode_lengths


def record_videos(agent, env_name, videos_dir, num_videos=5):
    """Record test episodes using RecordVideo wrapper."""
    log(f"Recording {num_videos} test videos")
    
    env = gym.make(env_name, render_mode='rgb_array', continuous=True)
    env = RecordVideo(env, video_folder=videos_dir, episode_trigger=lambda x: x < num_videos)
    
    episode_returns = []
    for episode in range(num_videos):
        state, _ = env.reset()
        episode_return = 0
        done = False
        
        while not done:
            action = agent.select_action(state, test=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_return += reward
            state = next_state
        
        episode_returns.append(episode_return)
        log(f"Recorded video episode {episode + 1}/{num_videos}, Return: {episode_return:.2f}")
    
    env.close()
    return episode_returns


def plot_results(episode_returns, episode_lengths, figures_dir):
    """Plot test episode duration and return vs episode number."""
    log(f"Plotting results to {figures_dir}")
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot episode returns
    axes[0].plot(episode_returns, marker='o')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Return')
    axes[0].set_title('Test Episode Return')
    axes[0].grid(True)
    
    # Plot episode lengths
    axes[1].plot(episode_lengths, marker='o')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Duration (steps)')
    axes[1].set_title('Test Episode Duration')
    axes[1].grid(True)
    
    plt.tight_layout()
    plot_path = os.path.join(figures_dir, 'test_results.png')
    plt.savefig(plot_path)
    plt.close()
    
    log(f"Plots saved to {plot_path}")


def main():
    """Main training loop."""
    if os.path.exists("output.log"):
        os.remove("output.log")
    log("Starting CMPS458 Assignment 4 - RL Agent Training")
    
    agents_config = {
        "SAC": SAC_CONFIG,
        "PPO": PPO_CONFIG,
        "TD3": TD3_CONFIG
    }
    
    api_key = ""
    wandb.login(key=api_key)
    
    # Iterate over all agents
    for agent_name, config_dict in agents_config.items():
        log(f"\n{'='*60}")
        log(f"Training agent: {agent_name}")
        log(f"{'='*60}")
        
        # Iterate over all environments
        for env_name, env_config in config_dict.items():

            # If already solved, skip
            if os.path.exists(os.path.join("results", env_name, agent_name, "models", "model.pt")):
                log(f"Model for {agent_name} on {env_name} already exists. Skipping training.")
                continue

            log(f"\n{'-'*60}")
            log(f"Environment: {env_name}")
            log(f"{'-'*60}")
            
            # Create directories
            models_dir, videos_dir, figures_dir = create_directories(agent_name, env_name)
            
            # Initialize environment
            env = gym.make(env_name, continuous=True)
            env_info = ENVIRONMENTS[env_name]
            state_dim = env_info["Dimensions"]["State"]
            action_dim = env_info["Dimensions"]["Action"]
            max_action = env_info["Max Action"]
            success_threshold = env_info["Success Threshold"]
            
            # Determine the environment folder name (e.g., lunarlander_v3, carracing_v3)
            env_folder = env_name.lower().replace('-', '_')
            
            # Dynamically import the agent based on environment
            if agent_name == "SAC":
                if env_folder == "lunarlander_v3":
                    from agents.lunarlander_v3.sac_agent import SACAgent
                elif env_folder == "carracing_v3":
                    from agents.carracing_v3.sac_agent import SACAgent
                agent = SACAgent(state_dim, action_dim, max_action, env_config)
            elif agent_name == "PPO":
                if env_folder == "lunarlander_v3":
                    from agents.lunarlander_v3.ppo_agent import PPOAgent
                elif env_folder == "carracing_v3":
                    from agents.carracing_v3.ppo_agent import PPOAgent
                agent = PPOAgent(state_dim, action_dim, max_action, env_config)
            elif agent_name == "TD3":
                if env_folder == "lunarlander_v3":
                    from agents.lunarlander_v3.td3_agent import TD3Agent
                elif env_folder == "carracing_v3":
                    from agents.carracing_v3.td3_agent import TD3Agent
                agent = TD3Agent(state_dim, action_dim, max_action, env_config)
            else:
                log(f"Agent {agent_name} not implemented yet")
                continue
            
            # Train agent
            num_training_episodes = env_config.get("Training Episodes", 1000)
            train_returns, train_lengths = train_agent(agent, env, env_config, num_training_episodes, success_threshold)
            
            # Save model
            model_path = os.path.join(models_dir, "model.pt")
            agent.save(model_path)
            log(f"Model saved to {model_path}")
            
            env.close()
            
            # Test agent
            test_env = gym.make(env_name, continuous=True)
            num_test_episodes = 100
            test_returns, test_lengths = test_agent(agent, test_env, num_test_episodes)
            test_env.close()
            
            # Record videos
            video_returns = record_videos(agent, env_name, videos_dir, num_videos=5)
            
            # Plot results
            plot_results(test_returns, test_lengths, figures_dir)
            
            # Check if solved
            avg_test_return = np.mean(test_returns)
            is_solved = avg_test_return >= success_threshold
            
            log(f"\n{'*'*60}")
            log(f"Results for {agent_name} on {env_name}:")
            log(f"Average test return: {avg_test_return:.2f}")
            log(f"Success threshold: {success_threshold}")
            log(f"Status: {'SOLVED' if is_solved else 'NOT SOLVED'}")
            log(f"{'*'*60}\n")
    
    wandb.finish()
    log("All training and testing completed!")


if __name__ == "__main__":
    main()
