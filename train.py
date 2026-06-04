from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from football_env import FootballEnv
import os

# --------------------

# CREATE ENV
# --------------------
env = FootballEnv(render_mode=False)
env.defensive_start_chance = 0.3
env.enemy_deterministic = True

# --------------------
# PATHS
# --------------------

# FROZEN DEFENDER
FROZEN_MODEL_PATH = "models/football_ai_v19"

# CURRENT LEARNING BRAIN
CURRENT_MODEL_PATH = "models/football_ai_checkpoint_553808_steps"

# NEW EVOLVED BRAIN
NEW_MODEL_PATH = "models/football_ai_v20"

# --------------------
# CREATE SAVE FOLDER
# --------------------
os.makedirs("models", exist_ok=True)

# --------------------
# LOAD FROZEN DEFENDER
# --------------------
print("Loading frozen defender...")

frozen_model = PPO.load(
    FROZEN_MODEL_PATH
)

# --------------------
# GIVE DEFENDER TO ENV
# --------------------
env.enemy_model = frozen_model

# --------------------
# LOAD CURRENT LEARNING BRAIN
# --------------------
if os.path.exists(CURRENT_MODEL_PATH + ".zip"):

    print("Loading evolving brain...")

    model = PPO.load(
        CURRENT_MODEL_PATH,
        env=env
    )

    model.ent_coef = 0.0

else:
    model = None

if model is None:

    if not os.path.exists(CURRENT_MODEL_PATH + ".zip"):
        print("Current brain not found.")

    print("Creating fresh learning brain...")

    model = PPO(

        "MlpPolicy",

        env,

        verbose=1,

        # --------------------
        # LEARNING
        # --------------------
        learning_rate=0.0002,

        # --------------------
        # PPO SETTINGS
        # --------------------
        n_steps=4096,

        batch_size=128,

        gamma=0.995,

        gae_lambda=0.95,

        clip_range=0.2,

        # --------------------
        # EXPLORATION
        # --------------------
        ent_coef=0.0,

        # --------------------
        # STABILITY
        # --------------------
        vf_coef=0.5,

        max_grad_norm=0.5,

        # --------------------
        # TENSORBOARD
        # --------------------
        tensorboard_log="./logs/"
    )

# --------------------
# TRAIN NEW VERSION
# --------------------
print("================================")
print("Training current brain against frozen AI...")
print("Frozen Defender :", FROZEN_MODEL_PATH)
print("Learning Brain  :", CURRENT_MODEL_PATH)
print("Saving As       :", NEW_MODEL_PATH)
print("Exploration     : OFF ent_coef=0.0")
print("================================")

checkpoint_callback = CheckpointCallback(
    save_freq=50_000,
    save_path="models",
    name_prefix="football_ai_v20_checkpoint"
)

model.learn(

    total_timesteps=500_000,

    reset_num_timesteps=False,

    callback=checkpoint_callback,

    
)

# --------------------
# SAVE NEW EVOLVED BRAIN
# --------------------
model.save(NEW_MODEL_PATH)

print("================================")
print("New evolved brain saved!")
print("Saved to:", NEW_MODEL_PATH)
print("================================")

env.close()
