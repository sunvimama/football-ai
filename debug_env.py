from football_env import FootballEnv
import random

env = FootballEnv(render_mode=False)
obs, _ = env.reset()

print('Step,player_x,player_y,ball_x,ball_y,ball_vel_x,ball_vel_y')
for step in range(1000):
    action = env.action_space.sample()
    obs, reward, done, trunc, info = env.step(action)
    print(f"{step},{env.player_x:.1f},{env.player_y:.1f},{env.ball_x:.1f},{env.ball_y:.1f},{env.ball_vel_x:.2f},{env.ball_vel_y:.2f}")
    if (env.player_x < 60 and env.player_y < 60) or (env.player_x > env.WIDTH-60 and env.player_y < 60) or (env.player_x < 60 and env.player_y > env.HEIGHT-60) or (env.player_x > env.WIDTH-60 and env.player_y > env.HEIGHT-60):
        print(f"Player reached corner at step {step}")
        break

print('Done')
