from sb3_contrib import RecurrentPPO
from pokemon_env import PokemonEnv
import time
import os

# Escolha o novo modelo LSTM
MODEL_NAME = "ppo_pokemon_lstm_interrupted"
ROM_PATH = "Pokemon_blue.gb"

def main():
    if not os.path.exists(f"{MODEL_NAME}.zip"):
        print(f"Erro: O arquivo '{MODEL_NAME}.zip' não foi encontrado!")
        return

    # Inicia com janela
    env = PokemonEnv(ROM_PATH, headless=False, save_state_path="start.state")
    
    try:
        model = RecurrentPPO.load(MODEL_NAME, env=env)
        print(f"Modelo LSTM '{MODEL_NAME}' carregado com sucesso!")
    except Exception as e:
        print(f"Erro: {e}")
        env.close()
        return

    obs, _ = env.reset()
    
    print("--- Assistindo a IA com Memória (LSTM) jogar... ---")
    
    try:
        while True:
            # RecurrentPPO.predict retorna (action, state)
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            time.sleep(0.01)
            
            if terminated or truncated:
                obs, _ = env.reset()
    except KeyboardInterrupt:
        print("\nFinalizando teste...")
    finally:
        env.close()

if __name__ == "__main__":
    main()
