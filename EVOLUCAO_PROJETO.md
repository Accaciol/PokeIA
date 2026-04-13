# 📜 Evolução do Projeto: Pokémon AI (Reinforcement Learning)

Este documento registra a jornada de aprendizado e implementação de uma Inteligência Artificial capaz de jogar Pokémon utilizando Aprendizado por Reforço (RL).

---

## 🚀 Fase 1: Concepção e Stack Tecnológica
*   **Emulador:** `PyBoy`.
*   **Framework de IA:** `stable-baselines3` e `sb3-contrib`.
*   **Interface:** `gymnasium`.

---

## 🧠 Fase 3: Modelagem do Ambiente (`pokemon_env.py`)
### 1. O que a IA "Vê" (Estado/Observação)
*   **RAM:** HP, Level, Map ID, Coordenadas (X, Y), Status de Batalha.
*   **Novos Dados:** Quantidade de Pokémons na equipe (`party_count`), Itens na Mochila (`bag_count`) e Posição do Cursor no Menu.

---

## 👀 Fase 6: Visão de Tiles e Refatoração
*   **Implementação de Tiles:** Radar de **7x7 Tiles** ao redor do jogador.
*   **Impacto:** Navegação consciente de obstáculos (paredes, água, grama).

---

## 🏆 Fase 7: Sistema de Recompensas de Mestre Pokémon
*   **Exploração (+0.5 por tile, +50 por mapa).**
*   **Combate (+10 por dano, +100 por vitória).**
*   **Progressão (+100 por Level Up, +500 por Captura).**
*   **Incentivo de Mochila (+50):** Recompensa ao detectar redução de itens na mochila durante batalhas (uso de Poke Balls).

---

## 🧠 Fase 8: Memória de Curto Prazo (LSTM)
**Objetivo:** Permitir que a IA aprenda sequências complexas de botões (como usar itens).

*   **Algoritmo:** Migração do PPO puro para o **RecurrentPPO**.
*   **Política:** `MlpLstmPolicy`.
*   **Vantagem:** A IA agora lembra de ações passadas, permitindo navegar em menus de múltiplos passos e manter direções de exploração consistentes.
*   **Escala:** Treinamento paralelizado em 8 instâncias com foco em 2 milhões de passos.

---

## 📈 Próximos Passos Sugeridos
*   **CNN (Redes Convolucionais):** Treinar a IA para ver a imagem bruta.
*   **Curriculum Learning:** Treinar especificamente o uso de itens em um ambiente controlado.

---
*Documento gerado em 12/04/2026.*
