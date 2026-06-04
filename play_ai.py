import argparse
import time

import pygame
from stable_baselines3 import PPO

from football_env import FootballEnv


PLAYER_MODEL_PATH = "models/football_ai_checkpoint_553808_steps"
ENEMY_MODEL_PATH = "models/football_ai_v19"


def get_human_action():
    keys = pygame.key.get_pressed()

    move_x = 1
    move_y = 1

    if keys[pygame.K_LEFT] or keys[pygame.K_a]:
        move_x = 0
    elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
        move_x = 2

    if keys[pygame.K_UP] or keys[pygame.K_w]:
        move_y = 0
    elif keys[pygame.K_DOWN] or keys[pygame.K_s]:
        move_y = 2

    kick = 1 if keys[pygame.K_SPACE] else 0

    return [move_x, move_y, kick]


def main():
    parser = argparse.ArgumentParser(
        description="Watch AI vs AI or play blue against the red AI."
    )

    parser.add_argument(
        "--mode",
        choices=["ai", "human"],
        default="ai",
        help="human = you play blue vs red AI, ai = red AI plays blue AI"
    )

    parser.add_argument(
        "--sample",
        action="store_true",
        help="sample actions from the policy instead of using the single most likely action"
    )

    parser.add_argument(
        "--player-model",
        default=PLAYER_MODEL_PATH,
        help="model path for the red/player AI"
    )

    parser.add_argument(
        "--enemy-model",
        default=ENEMY_MODEL_PATH,
        help="model path for the blue/enemy AI"
    )

    args = parser.parse_args()

    deterministic = not args.sample

    env = FootballEnv(render_mode=True)
    env.enemy_deterministic = deterministic

    model = PPO.load(args.player_model)

    if args.mode == "ai":
        enemy_model = PPO.load(args.enemy_model)
        env.enemy_model = enemy_model

    obs, _ = env.reset()
    episode = 1

    print("================================")
    print("Football AI Viewer Started")
    print("Red model:", args.player_model)
    print("Blue model:", args.enemy_model if args.mode == "ai" else "human")
    print("Mode:", "Blue Human vs Red AI" if args.mode == "human" else "AI vs AI")
    print("Blue controls: arrows/WASD, Space to kick")
    print("================================")

    while True:
        action, _ = model.predict(
            obs,
            deterministic=deterministic
        )

        if args.mode == "human":
            env.enemy_manual_action = get_human_action()
        else:
            env.enemy_manual_action = None

        obs, reward, done, truncated, info = env.step(action)

        if done or truncated:
            print(
                f"Episode {episode} Finished | "
                f"Player Score: {env.player_score} | "
                f"Enemy Score: {env.enemy_score}"
            )

            episode += 1
            time.sleep(1)
            obs, _ = env.reset()


if __name__ == "__main__":
    main()
