
import ale_py
import gymnasium as gym
import numpy as np

class AtariPreprocessing(gym.Wrapper):
    """
    自定义包装器，用于处理 Atari Breakout 环境的帧跳过和预处理
    """
    def __init__(self, env, frame_skip=4, screen_size=84):
        super().__init__(env)
        self.frame_skip = frame_skip
        self.screen_size = screen_size
        
        # 定义观察空间: 4帧堆叠, 84x84, 单通道
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(4, screen_size, screen_size), dtype=np.uint8
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # 初始状态需要重复4次以填充帧堆叠
        processed_obs = self._process_frame(obs)
        self.stacked_frames = np.stack([processed_obs] * 4, axis=0)
        return self.stacked_frames, info

    def step(self, action):
        total_reward = 0.0
        done = False
        truncated = False
        info = {}
        
        # 执行帧跳过
        for _ in range(self.frame_skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            done = terminated or truncated
            if done:
                break
        
        processed_obs = self._process_frame(obs)
        
        # 更新帧堆叠: 移除最旧帧，加入新帧
        self.stacked_frames = np.roll(self.stacked_frames, shift=-1, axis=0)
        self.stacked_frames[-1, :, :] = processed_obs
        
        return self.stacked_frames, total_reward, done, truncated, info

    def _process_frame(self, frame):
        """将原始帧转换为灰度并调整大小"""
        # Gymnasium Atari 默认输出可能是 RGB 或 Gray，这里确保统一处理
        if len(frame.shape) == 3:
            # 如果是 RGB，转为灰度
            frame = np.mean(frame, axis=2).astype(np.uint8)
        
        # 调整大小为 84x84
        import cv2
        resized = cv2.resize(frame, (self.screen_size, self.screen_size), interpolation=cv2.INTER_AREA)
        return resized

def make_env(render_mode=None):
    """创建并封装 Breakout 环境"""
    # 使用 NoFrameskip 版本以便我们自己控制帧跳过
    env = gym.make("ALE/Breakout-v5", render_mode=render_mode)
    
    # 应用预处理包装器
    env = AtariPreprocessing(env, frame_skip=4, screen_size=84)
    
    return env

