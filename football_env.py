import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import math
import random
from stable_baselines3 import PPO


class FootballEnv(gym.Env):

    def __init__(self, render_mode=False):

        super(FootballEnv, self).__init__()

        # --------------------
        # SETTINGS
        # --------------------
        self.WIDTH = 1000
        self.HEIGHT = 600

        self.PLAYER_RADIUS = 20
        self.BALL_RADIUS = 12

        self.PLAYER_SPEED = 6
        self.ENEMY_SPEED = 5.5

        self.BALL_FRICTION = 0.98
        self.KICK_POWER = 14

        self.GOAL_HEIGHT = 250
        self.GOAL_DEPTH = 80

        self.goal_top = (
            self.HEIGHT // 2 -
            self.GOAL_HEIGHT // 2
        )

        self.goal_bottom = (
            self.HEIGHT // 2 +
            self.GOAL_HEIGHT // 2
        )

        # --------------------
        # ACTION SPACE
        # --------------------
        self.action_space = spaces.MultiDiscrete([3, 3, 2])

        # --------------------
        # OBS SPACE
        # KEEP 12 FOR OLD BRAIN
        # --------------------
        self.observation_space = spaces.Box(
            low=-1,
            high=1,
            shape=(12,),
            dtype=np.float32
        )



        # --------------------
        # RENDER
        # --------------------
        self.render_mode = render_mode
        self.enemy_deterministic = False
        self.enemy_manual_action = None
        self.defensive_start_chance = 0.0

        if self.render_mode:

            pygame.init()

            self.screen = pygame.display.set_mode(
                (self.WIDTH, self.HEIGHT)
            )

            pygame.display.set_caption(
                "Football RL"
            )

            self.clock = pygame.time.Clock()

        self.reset()

    # --------------------
    # RESET
    # --------------------
    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        # --------------------
        # RANDOMIZED STARTS
        # --------------------
        self.player_x = random.randint(140, 260)
        self.player_y = random.randint(120, 480)

        self.enemy_x = random.randint(720, 860)
        self.enemy_y = random.randint(120, 480)

        self.ball_x = random.randint(420, 580)
        self.ball_y = random.randint(160, 440)

        if random.random() < self.defensive_start_chance:
            self.ball_x = random.randint(130, 260)
            self.ball_y = random.randint(
                self.goal_top + 25,
                self.goal_bottom - 25
            )

            self.player_x = max(
                self.PLAYER_RADIUS,
                self.ball_x - random.randint(45, 75)
            )
            self.player_y = self.ball_y + random.randint(-35, 35)

            self.enemy_x = min(
                self.WIDTH - self.PLAYER_RADIUS,
                self.ball_x + random.randint(55, 130)
            )
            self.enemy_y = self.ball_y + random.randint(-45, 45)

        # --------------------
        # RANDOM BALL MOTION
        # --------------------
        self.ball_vel_x = random.uniform(-1, 1)
        self.ball_vel_y = random.uniform(-1, 1)

        if self.ball_x < self.WIDTH * 0.3:
            self.ball_vel_x = random.uniform(-0.5, 1.5)

        self.player_score = 0
        self.enemy_score = 0

        self.done = False

        self.stuck_frames = 0
        self.corner_trap_frames = 0
        self.enemy_manual_action = None

        self.touch_cooldown = 0
        self.enemy_touch_cooldown = 0

        self.steps = 0

        self.last_ball_x = self.ball_x
        self.last_ball_y = self.ball_y

        # --------------------
        # ANTI EXPLOIT MEMORY
        # --------------------
        self.no_progress_frames = 0
        self.wall_frames = 0
        self.body_fight_frames = 0

        # --------------------
        # ATTACK VARIETY MEMORY
        # --------------------
        self.attack_side_memory = []

        self.last_touch_frame = 0
        return self._get_obs(), {}

    # --------------------
    # OBSERVATION
    # --------------------
    def _get_obs(self):

        return np.array([

            self.player_x / self.WIDTH,
            self.player_y / self.HEIGHT,

            self.enemy_x / self.WIDTH,
            self.enemy_y / self.HEIGHT,

            self.ball_x / self.WIDTH,
            self.ball_y / self.HEIGHT,

            self.ball_vel_x / 20,
            self.ball_vel_y / 20,

            (self.ball_x - self.player_x) / self.WIDTH,
            (self.ball_y - self.player_y) / self.HEIGHT,

            (self.WIDTH - self.ball_x) / self.WIDTH,

            (
                (self.HEIGHT // 2) -
                self.ball_y
            ) / self.HEIGHT

        ], dtype=np.float32)

    # --------------------
    # ENEMY OBS
    # MIRRORED OBS
    # --------------------
    def get_enemy_obs(self):

        return np.array([

            (self.WIDTH - self.enemy_x) / self.WIDTH,
            self.enemy_y / self.HEIGHT,

            (self.WIDTH - self.player_x) / self.WIDTH,
            self.player_y / self.HEIGHT,

            (self.WIDTH - self.ball_x) / self.WIDTH,
            self.ball_y / self.HEIGHT,

            (-self.ball_vel_x) / 20,
            self.ball_vel_y / 20,

            (
                (
                    self.WIDTH - self.ball_x
                ) -
                (
                    self.WIDTH - self.enemy_x
                )
            ) / self.WIDTH,

            (
                self.ball_y - self.enemy_y
            ) / self.HEIGHT,

            self.ball_x / self.WIDTH,

            (
                (self.HEIGHT // 2) -
                self.ball_y
            ) / self.HEIGHT

        ], dtype=np.float32)

    # --------------------
    # RESET BALL
    # --------------------
    def reset_ball(self):

        self.ball_x = self.WIDTH // 2
        self.ball_y = self.HEIGHT // 2

        self.ball_vel_x = random.uniform(-2, 2)
        self.ball_vel_y = random.uniform(-2, 2)

    # --------------------
    # KICK BALL
    # --------------------
    def kick_ball(
        self,
        px,
        py,
        power_bonus=0
    ):

        dx = self.ball_x - px
        dy = self.ball_y - py

        distance = math.sqrt(dx**2 + dy**2)

        touched = False

        if distance < (

            self.PLAYER_RADIUS +
            self.BALL_RADIUS + 5
        ):

            touched = True

            if distance == 0:
                distance = 0.1

            power = self.KICK_POWER

            # SOFT TOUCH
            if distance < 25:
                power = 8

            # RANDOM POWER
            power += random.uniform(-1.5, 1.5)

            power += power_bonus

            self.ball_vel_x = (
                dx / distance
            ) * power

            self.ball_vel_y = (
                dy / distance
            ) * power

        return touched

    # --------------------
    # PLAYER BALL COLLISION
    # --------------------
    def handle_player_collision(
        self,
        px,
        py,
        force=1.5
    ):

        dx = self.ball_x - px
        dy = self.ball_y - py

        distance = math.sqrt(dx**2 + dy**2)

        minimum_distance = (

            self.PLAYER_RADIUS +
            self.BALL_RADIUS + 4
        )

        if distance < minimum_distance:

            if distance == 0:
                distance = 0.1

            overlap = (
                minimum_distance -
                distance
            )

            self.ball_x += (
                dx / distance
            ) * overlap

            self.ball_y += (
                dy / distance
            ) * overlap

            self.ball_vel_x += (
                dx / distance
            ) * force

            self.ball_vel_y += (
                dy / distance
            ) * force

            return True

        return False

    # --------------------
    # PLAYER COLLISION
    # --------------------
    def handle_player_player_collision(self):

        dx = self.enemy_x - self.player_x
        dy = self.enemy_y - self.player_y

        distance = math.sqrt(dx**2 + dy**2)

        minimum_distance = (
            self.PLAYER_RADIUS * 2
        )

        if distance < minimum_distance:

            if distance == 0:
                distance = 0.1

            overlap = (
                minimum_distance -
                distance
            ) * 0.3

            move_x = (
                dx / distance
            ) * overlap

            move_y = (
                dy / distance
            ) * overlap

            self.enemy_x += move_x
            self.enemy_y += move_y

            self.player_x -= move_x
            self.player_y -= move_y

            return True

        return False

    # --------------------
    # FROZEN AI
    # --------------------
    def update_frozen_ai(self):

        manual_enemy = self.enemy_manual_action is not None

        if manual_enemy:
            enemy_action = self.enemy_manual_action
        else:
            enemy_obs = self.get_enemy_obs()

            enemy_action, _ = self.enemy_model.predict(
                enemy_obs,
                deterministic=self.enemy_deterministic
            )

        move_x = enemy_action[0]
        move_y = enemy_action[1]
        kick = enemy_action[2]

        enemy_speed = self.ENEMY_SPEED

        if not manual_enemy:

            # AGGRESSIVE MODE
            if self.ball_x > self.WIDTH * 0.7:
                enemy_speed = 7

            # FAST RECOVERY
            if abs(self.ball_vel_x) > 6:
                enemy_speed = 8

        if manual_enemy:

            # DIRECT SCREEN MOVEMENT
            if move_x == 0:
                self.enemy_x -= enemy_speed

            elif move_x == 2:
                self.enemy_x += enemy_speed

        else:

            # MIRRORED MOVEMENT
            if move_x == 0:
                self.enemy_x += enemy_speed

            elif move_x == 2:
                self.enemy_x -= enemy_speed

        if move_y == 0:
            self.enemy_y -= enemy_speed

        elif move_y == 2:
            self.enemy_y += enemy_speed

        if not manual_enemy:

            # INTERCEPT BOOST
            if self.ball_x > self.WIDTH * 0.7:

                if self.ball_y > self.enemy_y:
                    self.enemy_y += 1.5
                else:
                    self.enemy_y -= 1.5

        # KICK COOLDOWN
        if self.enemy_touch_cooldown > 0:
            self.enemy_touch_cooldown -= 1

        # ENEMY KICK
        if (
            kick == 1 and
            self.enemy_touch_cooldown == 0
        ):

            dx = self.ball_x - self.enemy_x
            dy = self.ball_y - self.enemy_y

            distance = math.sqrt(
                dx**2 + dy**2
            )

            if distance < (

                self.PLAYER_RADIUS +
                self.BALL_RADIUS + 5
            ):

                if distance == 0:
                    distance = 0.1

                power = self.KICK_POWER + 2

                self.ball_vel_x = (
                    dx / distance
                ) * power

                self.ball_vel_y = (
                    dy / distance
                ) * power

                self.enemy_touch_cooldown = 6

    # --------------------
    # STEP
    # --------------------
    def step(self, action):

        reward = 0

        self.steps += 1

        old_ball_x = self.ball_x

        old_distance = math.sqrt(

            (self.player_x - self.ball_x) ** 2 +
            (self.player_y - self.ball_y) ** 2
        )

        # --------------------
        # ACTIONS
        # --------------------
        move_x = action[0]
        move_y = action[1]
        kick = action[2]

        # --------------------
        # DISTANCE TO BALL
        # --------------------
        dx_ball = self.ball_x - self.player_x
        dy_ball = self.ball_y - self.player_y

        distance_to_ball = math.sqrt(
            dx_ball**2 + dy_ball**2
        )

        # --------------------
        # PLAYER SPEED
        # --------------------
        speed = self.PLAYER_SPEED

        if distance_to_ball < 40:
            speed = 2.5

        if abs(self.ball_vel_x) > 5:
            speed = 7

        # LEFT
        if move_x == 0:
            self.player_x -= speed

        # RIGHT
        elif move_x == 2:
            self.player_x += speed

        # UP
        if move_y == 0:
            self.player_y -= speed

        # DOWN
        elif move_y == 2:
            self.player_y += speed

        # --------------------
        # PLAYER KICK
        # --------------------
        touched = False
        kick_attempt = False

        if self.touch_cooldown > 0:
            self.touch_cooldown -= 1

        if (
            kick == 1 and
            self.touch_cooldown == 0
        ):

            kick_attempt = True

            touched = self.kick_ball(
                self.player_x,
                self.player_y
            )

            if touched:

                self.touch_cooldown = 8

                self.last_touch_frame = self.steps

        # --------------------
        # UPDATE FROZEN AI
        # --------------------
        self.update_frozen_ai()

        # --------------------
        # COLLISIONS
        # --------------------
        player_collision = self.handle_player_collision(
            self.player_x,
            self.player_y,
            force=1.5
        )

        self.handle_player_collision(
            self.enemy_x,
            self.enemy_y,
            force=5
        )

        player_player_collision = self.handle_player_player_collision()

        # --------------------
        # KEEP INSIDE
        # --------------------
        self.player_x = max(
            self.PLAYER_RADIUS,
            min(
                self.WIDTH - self.PLAYER_RADIUS,
                self.player_x
            )
        )

        self.player_y = max(
            self.PLAYER_RADIUS,
            min(
                self.HEIGHT - self.PLAYER_RADIUS,
                self.player_y
            )
        )

        self.enemy_x = max(
            self.PLAYER_RADIUS,
            min(
                self.WIDTH - self.PLAYER_RADIUS,
                self.enemy_x
            )
        )

        self.enemy_y = max(
            self.PLAYER_RADIUS,
            min(
                self.HEIGHT - self.PLAYER_RADIUS,
                self.enemy_y
            )
        )

        # --------------------
        # MOVE BALL
        # --------------------
        self.ball_x += self.ball_vel_x
        self.ball_y += self.ball_vel_y

        # --------------------
        # FRICTION
        # --------------------
        self.ball_vel_x *= self.BALL_FRICTION
        self.ball_vel_y *= self.BALL_FRICTION

        # --------------------
        # STOP MICRO MOVEMENT
        # --------------------
        if abs(self.ball_vel_x) < 0.03:
            self.ball_vel_x = 0

        if abs(self.ball_vel_y) < 0.03:
            self.ball_vel_y = 0

        # --------------------
        # GOALS
        # --------------------
        if (

            self.ball_x >=
            self.WIDTH - self.GOAL_DEPTH

            and

            self.goal_top <
            self.ball_y <
            self.goal_bottom
        ):

            reward += 100

            # TOP SHOT
            if self.ball_y < self.HEIGHT * 0.35:

                reward += 8
                self.attack_side_memory.append("top")

            # BOTTOM SHOT
            elif self.ball_y > self.HEIGHT * 0.65:

                reward += 8
                self.attack_side_memory.append("bottom")

            # CENTER SHOT
            else:

                reward += 4
                self.attack_side_memory.append("center")

            # ATTACK VARIETY BONUS
            if len(set(self.attack_side_memory[-5:])) >= 3:
                reward += 12

            self.player_score += 1

            self.done = True

        # ENEMY SCORES
        elif (

            self.ball_x <=
            self.GOAL_DEPTH

            and

            self.goal_top <
            self.ball_y <
            self.goal_bottom
        ):

            reward -= 100

            self.enemy_score += 1

            self.done = True

        # --------------------
        # WALLS
        # --------------------
        if self.ball_x <= self.BALL_RADIUS:

            if not (
                self.goal_top <
                self.ball_y <
                self.goal_bottom
            ):

                self.ball_x = self.BALL_RADIUS + 2
                self.ball_vel_x *= -0.8

        elif (
            self.ball_x >=
            self.WIDTH - self.BALL_RADIUS
        ):

            if not (
                self.goal_top <
                self.ball_y <
                self.goal_bottom
            ):

                self.ball_x = (
                    self.WIDTH -
                    self.BALL_RADIUS - 2
                )

                self.ball_vel_x *= -0.8

        if self.ball_y <= self.BALL_RADIUS:

            self.ball_y = self.BALL_RADIUS + 2
            self.ball_vel_y *= -0.8

        elif (
            self.ball_y >=
            self.HEIGHT - self.BALL_RADIUS
        ):

            self.ball_y = (
                self.HEIGHT -
                self.BALL_RADIUS - 2
            )

            self.ball_vel_y *= -0.8

        # --------------------
        # STUCK DETECTION
        # --------------------
        center_x = self.WIDTH // 2
        center_y = self.HEIGHT // 2

        ball_move = math.sqrt(

            (
                self.ball_x -
                self.last_ball_x
            ) ** 2 +

            (
                self.ball_y -
                self.last_ball_y
            ) ** 2
        )

        old_center_distance = math.sqrt(
            (self.last_ball_x - center_x) ** 2 +
            (self.last_ball_y - center_y) ** 2
        )

        new_center_distance = math.sqrt(
            (self.ball_x - center_x) ** 2 +
            (self.ball_y - center_y) ** 2
        )

        self.last_ball_x = self.ball_x
        self.last_ball_y = self.ball_y

        near_corner = (

            (
                self.ball_x < 60 and
                self.ball_y < 60
            )

            or

            (
                self.ball_x >
                self.WIDTH - 60 and

                self.ball_y < 60
            )

            or

            (
                self.ball_x < 60 and

                self.ball_y >
                self.HEIGHT - 60
            )

            or

            (
                self.ball_x >
                self.WIDTH - 60 and

                self.ball_y >
                self.HEIGHT - 60
            )
        )

        if near_corner and ball_move < 0.5:
            self.stuck_frames += 1
        else:
            self.stuck_frames = 0

        player_corner_distance = math.sqrt(
            (self.player_x - self.ball_x) ** 2 +
            (self.player_y - self.ball_y) ** 2
        )

        enemy_corner_distance = math.sqrt(
            (self.enemy_x - self.ball_x) ** 2 +
            (self.enemy_y - self.ball_y) ** 2
        )

        contested_corner = (
            near_corner and
            player_corner_distance < 70 and
            enemy_corner_distance < 70
        )

        escaping_corner = (
            old_center_distance -
            new_center_distance
        ) > 1.0

        if contested_corner and not escaping_corner:
            self.corner_trap_frames += 1
        else:
            self.corner_trap_frames = 0

        # --------------------
        # AUTO ESCAPE
        # --------------------
        if (
            self.stuck_frames > 12 or
            self.corner_trap_frames > 10
        ):

            center_dx = (
                center_x
            ) - self.ball_x

            center_dy = (
                center_y
            ) - self.ball_y

            distance = math.sqrt(
                center_dx**2 +
                center_dy**2
            )

            if distance == 0:
                distance = 1

            self.ball_vel_x = (
                center_dx / distance
            ) * 20

            self.ball_vel_y = (
                center_dy / distance
            ) * 20

            self.ball_x += (
                center_dx / distance
            ) * 55

            self.ball_y += (
                center_dy / distance
            ) * 55

            self.stuck_frames = 0
            self.corner_trap_frames = 0
            self.touch_cooldown = max(
                self.touch_cooldown,
                3
            )
            self.enemy_touch_cooldown = max(
                self.enemy_touch_cooldown,
                3
            )

            reward -= 3

        # --------------------
        # DISTANCES
        # --------------------
        new_distance = math.sqrt(

            (self.player_x - self.ball_x) ** 2 +
            (self.player_y - self.ball_y) ** 2
        )

        player_ball_distance = math.sqrt(

            (self.player_x - self.ball_x) ** 2 +
            (self.player_y - self.ball_y) ** 2
        )

        enemy_ball_distance = math.sqrt(

            (self.enemy_x - self.ball_x) ** 2 +
            (self.enemy_y - self.ball_y) ** 2
        )

        player_contact = touched or player_collision

        player_behind_ball = (
            self.player_x < self.ball_x -
            self.PLAYER_RADIUS * 0.6
        )

        ball_progress = (
            self.ball_x -
            old_ball_x
        )

        facing_own_goal = (
            self.ball_vel_x < -1.5 or
            ball_progress < -1.0
        )

        own_goal_danger = (
            self.ball_x < self.WIDTH * 0.3
        )

        ball_speed = math.sqrt(
            self.ball_vel_x ** 2 +
            self.ball_vel_y ** 2
        )

        # --------------------
        # REWARDS
        # --------------------

        # MOVE TO BALL
        if (
            new_distance <
            old_distance
            and
            new_distance > 30
        ):
            reward += 0.04

        if (
            new_distance >
            old_distance + 1
            and
            new_distance > 45
        ):
            reward -= 0.01

        # POSSESSION
        if (
            player_ball_distance <
            enemy_ball_distance
        ):
            reward += 0.03

        # BALL FORWARD
        reward += ball_progress * 0.04

        # TOUCH BALL
        if player_contact:

            reward += 0.7

            reward += ball_speed * 0.02

            # GOOD CONTACT COMES FROM BEHIND THE BALL
            if player_behind_ball:
                reward += 0.25
            else:
                reward -= 0.03

            # FORWARD SHOT
            if self.ball_vel_x > 0:
                reward += self.ball_vel_x * 0.08

            # OWN-GOAL DANGER
            if facing_own_goal:
                reward -= min(0.8, abs(self.ball_vel_x) * 0.08)

            # DEFENSIVE CLEARANCE
            if own_goal_danger:

                if self.ball_vel_x > 2:
                    reward += 1.0

                elif self.ball_vel_x < -1:
                    reward -= 0.8

            # CURVE BONUS
            if abs(self.ball_vel_y) > 3:
                reward += 0.3

            self.last_touch_frame = self.steps

        # QUICK COMBO
        if (
            self.steps -
            self.last_touch_frame
        ) < 20:

            reward += 0.01

        # MISSED KICK
        if kick_attempt and not touched:
            reward -= 0.05

        # BODY FIGHTING ONLY MATTERS WHEN IT STALLS PLAY
        if (
            player_player_collision and
            abs(ball_progress) < 0.2 and
            ball_speed < 1.0
        ):
            self.body_fight_frames += 1
        else:
            self.body_fight_frames = 0

        if self.body_fight_frames > 30:
            reward -= 0.2

        # ATTACKING HALF
        if self.ball_x > self.WIDTH * 0.5:
            reward += 0.03

        if self.ball_x > self.WIDTH * 0.7:
            reward += 0.08

        if self.ball_x > self.WIDTH * 0.85:
            reward += 0.15

        # --------------------
        # DEFENSIVE LEARNING
        # --------------------

        # RECOVER BALL
        if (
            old_ball_x > self.ball_x
            and
            self.ball_vel_x > 0
        ):
            reward += 0.15

        # BLOCKING
        if (
            self.ball_x > self.WIDTH * 0.75
            and
            player_ball_distance <
            enemy_ball_distance
        ):
            reward += 0.1

        # CHASING BACK
        if (
            self.ball_vel_x < -2
            and
            self.player_x > self.WIDTH * 0.5
        ):
            reward += 0.08

        # CLEAR DANGER INSTEAD OF FREEZING
        if (
            own_goal_danger and
            player_ball_distance < 45 and
            not player_contact and
            ball_speed < 2.5
        ):
            reward -= 0.02

        # --------------------
        # ANTI EXPLOIT
        # --------------------
        # NO PROGRESS
        if abs(ball_progress) < 0.15:
            self.no_progress_frames += 1
        else:
            self.no_progress_frames = 0

        if self.no_progress_frames > 120:
            reward -= 0.5

        # BACKWARD PLAY
        if self.ball_vel_x < -2:
            reward -= 0.08

        # WALL FARMING
        if (
            self.ball_x < 35
            or
            self.ball_x > self.WIDTH - 35
        ):
            self.wall_frames += 1
        else:
            self.wall_frames = 0

        if self.wall_frames > 80:
            reward -= 0.5

        # TIME PENALTY
        reward -= 0.001

        # --------------------
        # EPISODE LIMIT
        # --------------------
        if self.steps > 1200:
            self.done = True

        # --------------------
        # RENDER
        # --------------------
        if self.render_mode:
            self.render()

        return (
            self._get_obs(),
            reward,
            self.done,
            False,
            {}
        )

    # --------------------
    # RENDER
    # --------------------
    def render(self):

        WHITE = (255, 255, 255)
        GREEN = (30, 120, 30)
        RED = (220, 50, 50)
        BLUE = (50, 50, 220)
        BLACK = (0, 0, 0)
        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                pygame.quit()

        self.screen.fill(GREEN)

        # FIELD
        pygame.draw.rect(
            self.screen,
            WHITE,
            (0, 0, self.WIDTH, self.HEIGHT),
            5
        )

        pygame.draw.line(
            self.screen,
            WHITE,
            (self.WIDTH // 2, 0),
            (self.WIDTH // 2, self.HEIGHT),
            5
        )

        pygame.draw.circle(
            self.screen,
            WHITE,
            (
                self.WIDTH // 2,
                self.HEIGHT // 2
            ),
            80,
            5
        )

        # GOAL BOXES
        pygame.draw.rect(
            self.screen,
            WHITE,
            (
                0,
                self.goal_top - 60,
                120,
                self.GOAL_HEIGHT + 120
            ),
            3
        )

        pygame.draw.rect(
            self.screen,
            WHITE,
            (
                self.WIDTH - 120,
                self.goal_top - 60,
                120,
                self.GOAL_HEIGHT + 120
            ),
            3
        )

                # --------------------
        # REALISTIC GOALS
        # DOES NOT CHANGE HITBOX
        # --------------------

        GOAL_COLOR = (200, 200, 200)

        # LEFT GOAL BACK FRAME
        pygame.draw.line(
            self.screen,
            GOAL_COLOR,
            (80, self.goal_top),
            (80, self.goal_bottom),
            5
        )

        pygame.draw.line(
            self.screen,
            GOAL_COLOR,
            (10, self.goal_top),
            (80, self.goal_top),
            5
        )

        pygame.draw.line(
            self.screen,
            GOAL_COLOR,
            (10, self.goal_bottom),
            (80, self.goal_bottom),
            5
        )

        # RIGHT GOAL BACK FRAME
        pygame.draw.line(
            self.screen,
            GOAL_COLOR,
            (self.WIDTH - 80, self.goal_top),
            (self.WIDTH - 80, self.goal_bottom),
            5
        )

        pygame.draw.line(
            self.screen,
            GOAL_COLOR,
            (self.WIDTH - 10, self.goal_top),
            (self.WIDTH - 80, self.goal_top),
            5
        )

        pygame.draw.line(
            self.screen,
            GOAL_COLOR,
            (self.WIDTH - 10, self.goal_bottom),
            (self.WIDTH - 80, self.goal_bottom),
            5
        )

        # FRONT POSTS
        pygame.draw.rect(
            self.screen,
            WHITE,
            (
                0,
                self.goal_top,
                10,
                self.GOAL_HEIGHT
            )
        )

        pygame.draw.rect(
            self.screen,
            WHITE,
            (
                self.WIDTH - 10,
                self.goal_top,
                10,
                self.GOAL_HEIGHT
            )
        )

        # PLAYER
        pygame.draw.circle(
            self.screen,
            RED,
            (
                int(self.player_x),
                int(self.player_y)
            ),
            self.PLAYER_RADIUS
        )

        # ENEMY
        pygame.draw.circle(
            self.screen,
            BLUE,
            (
                int(self.enemy_x),
                int(self.enemy_y)
            ),
            self.PLAYER_RADIUS
        )

        # BALL
        pygame.draw.circle(
            self.screen,
            WHITE,
            (
                int(self.ball_x),
                int(self.ball_y)
            ),
            self.BALL_RADIUS
        )

        # SCORE
        font = pygame.font.SysFont(
            None,
            60
        )

        text = font.render(
            f"{self.player_score}",
            True,
            BLACK
        )

        self.screen.blit(
            text,
            (
                self.WIDTH // 2 - 10,
                20
            )
        )

        # --------------------
        # SIDEBAR UI
        # --------------------

        sidebar_width = 220

        pygame.draw.rect(
            self.screen,
            (20, 20, 20),
            (
                self.WIDTH - sidebar_width,
                0,
                sidebar_width,
                90
            )
        )

        ui_font = pygame.font.SysFont(
            None,
            42
        )

        score_text = ui_font.render(
            f"{self.player_score}  -  {self.enemy_score}",
            True,
            WHITE
        )

        self.screen.blit(
            score_text,
            (
                self.WIDTH - 150,
                25
            )
        )

        pygame.display.flip()

        self.clock.tick(60)
    # --------------------
    # CLOSE
    # --------------------
    def close(self):

        if self.render_mode:
            pygame.quit()
