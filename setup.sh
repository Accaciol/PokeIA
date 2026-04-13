#!/bin/bash
set -e

echo "============================================"
echo "  Bootstrap - Pokemon RL Training Environment"
echo "============================================"

# 1. Atualiza o sistema
echo "[1/6] Atualizando sistema..."
sudo dnf update -y

# 2. Dependências de sistema
echo "[2/6] Instalando dependências de sistema..."
sudo dnf install -y \
    python3 \
    python3-pip \
    python3-devel \
    gcc \
    gcc-c++ \
    SDL2 \
    SDL2-devel \
    git \
    wget \
    htop

# 3. Atualiza pip
echo "[3/6] Atualizando pip..."
pip3 install --upgrade pip --user

# 4. Instala dependências Python
echo "[4/6] Instalando bibliotecas Python..."
pip3 install --user \
    pyboy \
    stable-baselines3 \
    sb3-contrib \
    gymnasium \
    numpy \
    tensorboard

# 5. Cria estrutura de pastas do projeto
echo "[5/6] Criando estrutura de pastas..."
mkdir -p ~/pokemon-rl/{logs,checkpoints}

# 6. Mensagem final
echo ""
echo "============================================"
echo "  Ambiente pronto!"
echo ""
echo "  Próximo passo:"
echo "  1. Copie os arquivos para ~/pokemon-rl/"
echo "     - train.py"
echo "     - pokemon_env.py"
echo "     - Pokemon_blue.gb  (a ROM)"
echo ""
echo "  2. Para treinar:"
echo "     cd ~/pokemon-rl && python3 train.py"
echo ""
echo "  3. Para acompanhar pelo TensorBoard:"
echo "     tensorboard --logdir=./logs/ --host=0.0.0.0"
echo "     Acesse: http://IP_DA_MAQUINA:6006"
echo "============================================"