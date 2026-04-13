from pyboy import PyBoy
import os

ROM_PATH = "Pokemon_blue.gb"
STATE_NAME = "start.state"

def main():
    if not os.path.exists(ROM_PATH):
        print(f"ERRO: A ROM '{ROM_PATH}' não foi encontrada!")
        return

    # Abre com janela SDL2 para jogo manual
    pyboy = PyBoy(ROM_PATH, window="SDL2")
    pyboy.set_emulation_speed(1) # Velocidade normal

    print("\n" + "="*30)
    print("🎮 CONTROLES DO GAMEBOY:")
    print("Setas     : Movimentação")
    print("Z         : Botão A (Confirmar)")
    print("X         : Botão B (Cancelar)")
    print("Enter     : Botão START")
    print("Shift     : Botão SELECT")
    print("="*30)
    print("\nINSTRUÇÕES:")
    print("1. Clique na janela do jogo para dar foco.")
    print("2. Jogue até onde o treino deve começar (ex: sair do laboratório).")
    print("3. FECHE A JANELA para salvar o estado automaticamente.")
    print("="*30 + "\n")
    
    try:
        # Loop principal: pyboy.tick() processa um frame e lida com o teclado
        while pyboy.tick():
            pass
        
        # Salvamento
        print(f"\nJanela fechada. Gravando '{STATE_NAME}'...")
        with open(STATE_NAME, "wb") as f:
            pyboy.save_state(f)
        print("✅ Estado salvo com sucesso! Agora você pode rodar o 'train.py'.")

    except Exception as e:
        print(f"Erro: {e}")
    finally:
        pyboy.stop()

if __name__ == "__main__":
    main()
