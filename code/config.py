SAC_CONFIG = {
    "LunarLander-v3": {
        "Actor LR": 0.0003,
        "Critic LR": 0.0003,
        "Discount Factor": 0.99,
        "Replay Memory Size": 1000000,
        "Batch Size": 256,
        "Training Episodes": 1000,
        "Update Frequency": 4,
        "Training Start": 5000
    },
    "CarRacing-v3": {
        "Actor LR": 0.0001,
        "Critic LR": 0.0001,
        "Discount Factor": 0.99,
        "Replay Memory Size": 100000,
        "Batch Size": 32,
        "Training Episodes": 1000,
        "Update Frequency": 4,
        "Training Start": 1000
    }
}

PPO_CONFIG = {
    "LunarLander-v3": {
        "Actor LR": 0.0003,
        "Critic LR": 0.001,
        "Discount Factor": 0.99,
        "GAE Lambda": 0.95,
        "Clip Epsilon": 0.2,
        "PPO Epochs": 10,
        "Batch Size": 64,
        "Training Episodes": 1000,
        "Update Frequency": 2048
    },
    "CarRacing-v3": {
        "Actor LR": 0.0001,
        "Critic LR": 0.0003,
        "Discount Factor": 0.99,
        "GAE Lambda": 0.95,
        "Clip Epsilon": 0.2,
        "PPO Epochs": 4,
        "Batch Size": 32,
        "Training Episodes": 1000,
        "Update Frequency": 1024
    }
}

TD3_CONFIG = {
    "LunarLander-v3": {
        "Actor LR": 0.0003,
        "Critic LR": 0.0003,
        "Discount Factor": 0.99,
        "Replay Memory Size": 1000000,
        "Batch Size": 256,
        "Training Episodes": 1500,
        "Update Frequency": 2,
        "Training Start": 5000,
        "Policy Delay": 2,
        "Policy Noise": 0.2,
        "Noise Clip": 0.5,
        "Exploration Noise": 0.1
    },
    "CarRacing-v3": {
        "Actor LR": 0.0001,
        "Critic LR": 0.0001,
        "Discount Factor": 0.99,
        "Replay Memory Size": 100000,
        "Batch Size": 32,
        "Training Episodes": 1500,
        "Update Frequency": 2,
        "Training Start": 1000,
        "Policy Delay": 2,
        "Policy Noise": 0.1,
        "Noise Clip": 0.3,
        "Exploration Noise": 0.1
    }
}

ENVIRONMENTS = {
    "LunarLander-v3": {
        "Dimensions": {
            "State": 8,
            "Action": 4
        },
        "Max Action": 1.0,
        "Success Threshold": 200,
        "Type": "vector"
    },
    "CarRacing-v3": {
        "Dimensions": {
            "State": (96, 96, 3),
            "Action": 3
        },
        "Max Action": 1.0,
        "Success Threshold": 900,
        "Type": "image"
    }
}

HUGGINGFACE_TOKEN = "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"