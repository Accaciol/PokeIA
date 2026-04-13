import os
import numpy as np
from sb3_contrib import RecurrentPPO # Usando a versão com memória (LSTM)
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from pokemon_env import PokemonEnv

# Configurações
ROM_PATH = "Pokemon_blue.gb"
LOG_DIR = "./logs/"
CHECKPOINT_DIR = "./checkpoints/"
NUM_CPU = 12
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

class PokemonStatsCallback(BaseCallback):
    def __init__(self, verbose=0):
        super(PokemonStatsCallback, self).__init__(verbose)
        self.last_report_step = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_report_step >= 5000:
            self.last_report_step = self.num_timesteps
            obs = self.locals['new_obs']
            avg_hp = np.mean(obs[:, 0])
            avg_level = np.mean(obs[:, 3])
            avg_party = np.mean(obs[:, 8])
            print(f"\n--- [Status aos {self.num_timesteps} passos] ---")
            print(f"Level Médio: {avg_level:.2f} | HP Médio: {avg_hp:.2f} | Pokémons: {avg_party:.1f}")
            print("-------------------------------------------\n")
        return True

def make_env(rank, seed=0):
    def _init():
        env = PokemonEnv(ROM_PATH, headless=True)
        return env
    set_random_seed(seed)
    return _init

def main():
    print("--- Testando 1 instância (RecurrentPPO) ---")
    test_env = PokemonEnv(ROM_PATH, headless=True)
    test_env.reset()
    test_env.step(0)
    test_env.close()
    print("Teste inicial OK! Iniciando paralelo com LSTM...")

    env = SubprocVecEnv([make_env(i) for i in range(NUM_CPU)])
    env = VecMonitor(env, LOG_DIR)

    checkpoint_callback = CheckpointCallback(
        save_freq=50000 // NUM_CPU, 
        save_path=CHECKPOINT_DIR,
        name_prefix="pokemon_lstm_model"
    )
    
    stats_callback = PokemonStatsCallback()

    # IMPORTANTE: RecurrentPPO usa MlpLstmPolicy para ter MEMÓRIA
    model = RecurrentPPO(
        "MlpLstmPolicy", 
        env, 
        verbose=0,
        tensorboard_log=LOG_DIR,
        n_steps=128, # Menor n_steps ajuda no treino de sequências curtas
        device="cpu" 
    )

    try:
        # Treino por 2.000.000 passos (com memória, a IA demora mais para convergir, mas fica muito melhor)
        model.learn(
            total_timesteps=2000000, 
            callback=[checkpoint_callback, stats_callback]
        )
        model.save("ppo_pokemon_lstm_final")
        print("--- Treinamento finalizado com sucesso! ---")
    except KeyboardInterrupt:
        print("--- Salvando progresso antes de fechar... ---")
        model.save("ppo_pokemon_lstm_interrupted")
    finally:
        env.close()

if __name__ == "__main__":
    main()
