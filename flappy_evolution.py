import pygame
import random
import torch
import torch.nn as nn
import numpy as np  # Necessário para a visualização

# =====================
# CONFIGURAÇÕES
# =====================
WIDTH, HEIGHT = 400, 600
BIRD_X = 80
GRAVITY = 0.5
JUMP = -8
PIPE_WIDTH = 60
PIPE_GAP = 150
PIPE_SPEED = 3

POPULATION = 100
SURVIVORS = 10
MUTATION_RATE = 0.1
PIPE_DISTANCE = WIDTH // 2

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Flappy IA - [S] Salvar | [L] Carregar")
clock = pygame.time.Clock()
font = pygame.font.SysFont("Arial", 16)

# Cores
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)


# =====================
# REDE NEURAL
# =====================
class Brain(nn.Module):
    def __init__(self):
        super().__init__()
        # Arquitetura: 4 Inputs -> 8 Hidden -> 1 Output
        self.input_layer = nn.Linear(4, 8)
        self.relu = nn.ReLU()
        self.output_layer = nn.Linear(8, 1)
        self.sigmoid = nn.Sigmoid()

        # Armazenar ativações para visualização
        self.last_input = None
        self.hidden_activations = None
        self.output_activation = None

    def forward(self, x):
        # Guardamos o input para desenhar
        self.last_input = x.detach().numpy()

        # Passa pela camada oculta
        hidden = self.input_layer(x)
        hidden = self.relu(hidden)

        # Guarda ativação oculta para desenhar
        self.hidden_activations = hidden.detach().numpy()

        # Passa pela saída
        out = self.output_layer(hidden)
        out = self.sigmoid(out)

        # Guarda saída para desenhar
        self.output_activation = out.detach().numpy()

        return out

    def clone(self):
        clone = Brain()
        clone.load_state_dict(self.state_dict())
        return clone

    def mutate(self):
        with torch.no_grad():  # Importante para não bugar os gradientes
            for p in self.parameters():
                if random.random() < MUTATION_RATE:
                    p.add_(torch.randn_like(p) * 0.5)

    def save_model(self, filename="flappy_best.pth"):
        torch.save(self.state_dict(), filename)
        print("Modelo salvo com sucesso!")

    def load_model(self, filename="flappy_best.pth"):
        try:
            self.load_state_dict(torch.load(filename))
            self.eval()  # Modo de avaliação
            print("Modelo carregado com sucesso!")
            return True
        except FileNotFoundError:
            print("Arquivo de save não encontrado.")
            return False


# =====================
# PÁSSARO
# =====================
class Bird:
    def __init__(self, brain=None):
        self.y = HEIGHT // 2
        self.vel = 0
        self.alive = True
        self.score = 0
        self.brain = brain or Brain()

    def think(self, pipe):
        # Normalização dos inputs
        dx = (pipe["x"] - BIRD_X) / WIDTH
        dy = ((pipe["gap"] + PIPE_GAP / 2) - self.y) / HEIGHT
        norm_y = self.y / HEIGHT
        norm_vel = self.vel / 10

        state = torch.tensor([norm_y, norm_vel, dx, dy], dtype=torch.float32)

        return self.brain(state).item() > 0.5


# =====================
# VISUALIZAÇÃO DA REDE (PYTORCH VERSION)
# =====================
def draw_network(surface, brain, x_start, y_start):
    # Extrair pesos do PyTorch para Numpy
    # Transpomos (.T) porque o PyTorch armazena como [out, in] e queremos [in, out]
    w1 = brain.input_layer.weight.detach().numpy().T
    w2 = brain.output_layer.weight.detach().numpy().T

    weights = [w1, w2]

    # Inputs, Hidden (8), Output (1)
    layer_sizes = [4, 8, 1]

    # Ativações atuais
    if brain.last_input is None:
        return  # Não desenha se ainda não rodou

    activations = [brain.last_input, brain.hidden_activations, brain.output_activation]

    node_radius = 6
    layer_spacing = 60
    node_spacing = 20

    coords = []

    # 1. Calcular coordenadas
    for i, size in enumerate(layer_sizes):
        layer_coords = []
        layer_height = (size - 1) * node_spacing
        y_offset = (max(layer_sizes) * node_spacing - layer_height) / 2

        for j in range(size):
            cx = x_start + i * layer_spacing
            cy = y_start + y_offset + j * node_spacing
            layer_coords.append((cx, cy))
        coords.append(layer_coords)

    # 2. Desenhar conexões (Pesos)
    for l in range(len(weights)):
        w_matrix = weights[l]
        # w_matrix shape: [origem, destino]
        for i in range(w_matrix.shape[0]):
            for j in range(w_matrix.shape[1]):
                weight_val = w_matrix[i, j]
                color = BLUE if weight_val > 0 else RED
                thickness = min(3, max(1, int(abs(weight_val) * 1.5)))

                if abs(weight_val) > 0.1:
                    pygame.draw.line(
                        surface, color, coords[l][i], coords[l + 1][j], thickness
                    )

    # 3. Desenhar Neurônios
    for l in range(len(layer_sizes)):
        for j in range(layer_sizes[l]):
            cx, cy = coords[l][j]

            # Pega valor da ativação
            val = activations[l][j] if l < len(activations) else 0

            # Cor baseada na intensidade (Sigmoid/ReLU vai de 0 a 1 ou mais)
            intensity = min(1.0, max(0.0, val))
            color_val = int(intensity * 255)
            color = (color_val, color_val, color_val)

            pygame.draw.circle(surface, color, (cx, cy), node_radius)
            pygame.draw.circle(surface, WHITE, (cx, cy), node_radius, 1)

    # Rótulos
    lbl_font = pygame.font.SysFont("Arial", 10)
    labels = ["Y", "Vel", "DX", "DY"]
    for i, txt in enumerate(labels):
        t = lbl_font.render(txt, True, WHITE)
        surface.blit(t, (coords[0][i][0] - 25, coords[0][i][1] - 5))

    out_lbl = lbl_font.render("Pular", True, WHITE)
    surface.blit(out_lbl, (coords[2][0][0] + 10, coords[2][0][1] - 5))


# =====================
# CANOS
# =====================
def new_pipe(x):
    return {"x": x, "gap": random.randint(100, HEIGHT - 200)}


# =====================
# INICIALIZAÇÃO
# =====================
birds = [Bird() for _ in range(POPULATION)]
pipes = [new_pipe(WIDTH), new_pipe(WIDTH + PIPE_DISTANCE)]
generation = 1
msg_text = ""
msg_timer = 0

# =====================
# LOOP PRINCIPAL
# =====================
running = True
while running:
    clock.tick(60)
    screen.fill((135, 206, 235))

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:
            # --- SALVAR ---
            if event.key == pygame.K_s:
                birds.sort(key=lambda b: b.score, reverse=True)
                if len(birds) > 0:
                    birds[0].brain.save_model()
                    msg_text = "CEREBRO SALVO!"
                    msg_timer = 60

            # --- CARREGAR ---
            if event.key == pygame.K_l:
                temp_brain = Brain()
                if temp_brain.load_model():
                    new_birds = []
                    # Cria população baseada no carregado
                    new_birds.append(Bird(brain=temp_brain))  # 1 Clone perfeito
                    for _ in range(POPULATION - 1):
                        clone = temp_brain.clone()
                        clone.mutate()
                        new_birds.append(Bird(brain=clone))

                    birds = new_birds
                    pipes = [new_pipe(WIDTH), new_pipe(WIDTH + PIPE_DISTANCE)]
                    generation += 1
                    msg_text = "CARREGADO & REINICIADO!"
                    msg_timer = 60

    # mover canos
    for p in pipes:
        p["x"] -= PIPE_SPEED

    # remover cano que saiu e criar novo
    if pipes[0]["x"] < -PIPE_WIDTH:
        pipes.pop(0)
        new_x = pipes[-1]["x"] + PIPE_DISTANCE
        pipes.append(new_pipe(new_x))

        for b in birds:
            if b.alive:
                b.score += 5

    # próximo cano à frente
    try:
        pipe = next(p for p in pipes if p["x"] + PIPE_WIDTH > BIRD_X)
    except StopIteration:
        pipe = pipes[0]

    alive_count = 0

    # Encontra o melhor pássaro vivo para desenhar a rede dele
    best_bird_now = None
    max_score = -1

    for bird in birds:
        if not bird.alive:
            continue

        alive_count += 1
        if bird.score > max_score:
            max_score = bird.score
            best_bird_now = bird

        if bird.think(pipe):
            bird.vel = JUMP

        bird.vel += GRAVITY
        bird.y += bird.vel
        bird.score += 0.1

        # colisão
        if (
            bird.y < 0
            or bird.y > HEIGHT
            or (
                BIRD_X + 20 > pipe["x"]
                and BIRD_X < pipe["x"] + PIPE_WIDTH
                and (bird.y < pipe["gap"] or bird.y > pipe["gap"] + PIPE_GAP)
            )
        ):
            bird.alive = False

        # Desenha Pássaro
        color = (255, 255, 0) if bird == best_bird_now else (200, 200, 200)
        pygame.draw.rect(screen, color, (BIRD_X, bird.y, 20, 20))

    # desenhar canos
    for p in pipes:
        pygame.draw.rect(screen, (0, 200, 0), (p["x"], 0, PIPE_WIDTH, p["gap"]))
        pygame.draw.rect(
            screen, (0, 200, 0), (p["x"], p["gap"] + PIPE_GAP, PIPE_WIDTH, HEIGHT)
        )

    # =====================
    # UI & VISUALIZAÇÃO
    # =====================
    # Fundo transparente para a rede neural
    ui_bg = pygame.Surface((200, 180), pygame.SRCALPHA)
    ui_bg.fill((0, 0, 0, 128))
    screen.blit(ui_bg, (10, 10))

    if best_bird_now:
        draw_network(screen, best_bird_now.brain, 40, 40)

    # Textos
    info_text = [
        f"Gen: {generation}",
        f"Vivos: {alive_count}",
        f"Score: {int(max_score) if best_bird_now else 0}",
        "[S] Save  [L] Load",
    ]
    for i, line in enumerate(info_text):
        txt = font.render(line, True, WHITE)
        screen.blit(txt, (10, HEIGHT - 100 + i * 20))

    if msg_timer > 0:
        mtxt = font.render(msg_text, True, (255, 255, 0))
        screen.blit(mtxt, (WIDTH // 2 - 50, HEIGHT // 2))
        msg_timer -= 1

    pygame.display.update()

    # =====================
    # NOVA GERAÇÃO
    # =====================
    if alive_count == 0:
        birds.sort(key=lambda b: b.score, reverse=True)
        best = birds[:SURVIVORS]

        print(f"Geração {generation} | Melhor score: {best[0].score:.1f}")

        new_birds = []
        for i in range(POPULATION):
            if i == 0:
                # Mantém o melhor pássaro idêntico (Elitismo)
                clone = best[0].brain.clone()
                new_birds.append(Bird(clone))
            else:
                parent = random.choice(best)
                brain = parent.brain.clone()
                brain.mutate()
                new_birds.append(Bird(brain))

        birds = new_birds
        pipes = [new_pipe(WIDTH), new_pipe(WIDTH + PIPE_DISTANCE)]
        generation += 1

pygame.quit()
