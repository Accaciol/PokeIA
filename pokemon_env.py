import gymnasium as gym
from gymnasium import spaces
import numpy as np
from pyboy import PyBoy
from pyboy.utils import WindowEvent
import os

class PokemonEnv(gym.Env):
    def __init__(self, rom_path, headless=True, save_state_path="start.state"):
        super(PokemonEnv, self).__init__()
        
        self.pyboy = PyBoy(rom_path, window="null" if headless else "SDL2")
        self.pyboy.set_emulation_speed(1 if headless else 1)
        self.save_state_path = save_state_path
        
        self.action_space = spaces.Discrete(8)
        
        # 11 valores de RAM + 49 Tiles = 60 valores
        self.observation_space = spaces.Box(low=0, high=1024, shape=(60,), dtype=np.int32)
        
        self.visited_locations = set()
        self.visited_maps = set()
        self.last_hp = 0
        self.last_enemy_hp = 0
        self.last_level = 0
        self.last_party_count = 0
        self.last_bag_count = 0

        self.buttons = [
            WindowEvent.PRESS_ARROW_UP, WindowEvent.PRESS_ARROW_DOWN,
            WindowEvent.PRESS_ARROW_LEFT, WindowEvent.PRESS_ARROW_RIGHT,
            WindowEvent.PRESS_BUTTON_A, WindowEvent.PRESS_BUTTON_B,
            WindowEvent.PRESS_BUTTON_START, WindowEvent.PRESS_BUTTON_SELECT
        ]
        self.release_buttons = [
            WindowEvent.RELEASE_ARROW_UP, WindowEvent.RELEASE_ARROW_DOWN,
            WindowEvent.RELEASE_ARROW_LEFT, WindowEvent.RELEASE_ARROW_RIGHT,
            WindowEvent.RELEASE_BUTTON_A, WindowEvent.RELEASE_BUTTON_B,
            WindowEvent.RELEASE_BUTTON_START, WindowEvent.RELEASE_BUTTON_SELECT
        ]

    def _get_tiles_around_player(self, radius=3):
        tilemap = self.pyboy.tilemap_background
        player_screen_x, player_screen_y = 10, 9
        tiles = []
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                t = tilemap.tile((player_screen_x + dx) % 32, (player_screen_y + dy) % 32)
                tiles.append(t.tile_identifier)
        return np.array(tiles, dtype=np.int32)

    def _get_obs(self):
        # Dados da RAM essenciais
        hp_atual = self.pyboy.memory[0xD16D]
        hp_max = self.pyboy.memory[0xD16F]
        hp_inimigo = self.pyboy.memory[0xCFE6]
        level = self.pyboy.memory[0xD18C]
        map_id = self.pyboy.memory[0xD35E]
        pos_x = self.pyboy.memory[0xD362]
        pos_y = self.pyboy.memory[0xD361]
        in_battle = 1 if self.pyboy.memory[0xD057] != 0 else 0
        party_count = self.pyboy.memory[0xD2F7]
        
        # NOVOS DADOS PARA AJUDAR NA CAPTURA:
        bag_count = self.pyboy.memory[0xD31D] # Quantidade de itens diferentes na mochila
        menu_cursor = self.pyboy.memory[0xCC26] # Posição do cursor no menu
        
        ram_data = np.array([
            hp_atual, hp_max, hp_inimigo, level, map_id, 
            pos_x, pos_y, in_battle, party_count, bag_count, menu_cursor
        ], dtype=np.int32)
        
        tiles_data = self._get_tiles_around_player(radius=3)
        return np.concatenate([ram_data, tiles_data])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.visited_locations = set()
        self.visited_maps = set()
        
        self.pyboy.tick()

        if os.path.exists(self.save_state_path):
            try:
                with open(self.save_state_path, "rb") as f:
                    self.pyboy.load_state(f)
                for _ in range(60):
                    self.pyboy.tick()
                obs = self._get_obs()
                self.last_hp = obs[0]
                self.last_enemy_hp = obs[2]
                self.last_level = obs[3]
                self.last_party_count = obs[8]
                self.last_bag_count = obs[9]
            except Exception as e:
                print(f"Erro ao carregar estado: {e}")
        
        return self._get_obs(), {}

    def step(self, action):
        old_obs = self._get_obs()
        
        self.pyboy.send_input(self.buttons[action])
        for _ in range(16):
            self.pyboy.tick()
        self.pyboy.send_input(self.release_buttons[action])
        self.pyboy.tick()
        
        new_obs = self._get_obs()
        reward = 0.0
        
        # 1. Exploração
        loc_tuple = (new_obs[4], new_obs[5], new_obs[6])
        if loc_tuple not in self.visited_locations:
            reward += 0.5
            self.visited_locations.add(loc_tuple)
            
        # 2. Novo Mapa
        if new_obs[4] not in self.visited_maps:
            reward += 100.0
            self.visited_maps.add(new_obs[4])

        # 3. Level Up
        if new_obs[3] > self.last_level and self.last_level > 0:
            reward += 100.0
        self.last_level = new_obs[3]

        # 4. CAPTURA (PARTY_COUNT aumentou)
        if new_obs[8] > self.last_party_count and self.last_party_count > 0:
            reward += 500.0 # Aumentei para quinhentos para ser prioridade máxima!
            print("--- IA CAPTUROU UM POKEMON! ---")
        self.last_party_count = new_obs[8]

        # 5. Incentivo para usar a Mochila (BAG_COUNT diminuiu em batalha)
        if new_obs[7] == 1: # Em batalha
            if new_obs[9] < self.last_bag_count:
                reward += 50.0 # IA usou um item (provavelmente uma Poke Ball!)
                print("IA usou um item na batalha!")
        self.last_bag_count = new_obs[9]

        # 6. Vitória
        if new_obs[7] == 1 and new_obs[2] == 0 and self.last_enemy_hp > 0:
            reward += 100.0
        self.last_enemy_hp = new_obs[2]

        # 7. Penalidades
        if action in [0,1,2,3] and new_obs[5] == old_obs[5] and new_obs[6] == old_obs[6]:
            reward -= 0.1
        if new_obs[0] == 0 and new_obs[1] > 0:
            reward -= 50.0
            terminated = True
        else:
            terminated = False
        
        truncated = False
        return new_obs, reward, terminated, truncated, {}

    def close(self):
        self.pyboy.stop()
