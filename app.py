import pygame
import numpy as np
import math
import random
import pickle

# ---------------- CONFIG ----------------
WIDTH, HEIGHT = 900, 600
POPULATION = 50
MUTATION_RATE = 0.1
SENSORS = 5
MAX_SPEED = 4
FPS = (
    60  # Alterei para 60 para visualização ficar fluida, se quiser ultra-rápido ponha 0
)

# Cores para Visualização
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 50, 50)
GREEN = (50, 255, 50)
BLUE = (50, 50, 255)
YELLOW = (255, 255, 0)

# ----------------------------------------

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Race AI - [S] Save | [L] Load")
clock = pygame.time.Clock()
font = pygame.font.SysFont("Arial", 18)


# ------------ REDE NEURAL ---------------
class NeuralNetwork:
    def __init__(self):
        self.input_size = SENSORS + 2
        self.hidden_size = 8
        self.output_size = 2

        # Entradas: 5 sensores + velocidade + angulo = 7 neurônios
        self.w1 = np.random.randn(self.input_size, self.hidden_size)
        self.w2 = np.random.randn(self.hidden_size, self.output_size)

        # Para visualização
        self.last_inputs = np.zeros(self.input_size)
        self.hidden_activations = np.zeros(self.hidden_size)
        self.output_activations = np.zeros(self.output_size)

    def forward(self, x):
        self.last_inputs = x

        # Camada Oculta
        self.hidden_activations = np.tanh(x @ self.w1)

        # Saída
        self.output_activations = np.tanh(self.hidden_activations @ self.w2)

        return self.output_activations

    def copy(self):
        nn = NeuralNetwork()
        nn.w1 = self.w1.copy()
        nn.w2 = self.w2.copy()
        return nn

    def mutate(self):
        # Mutação: altera levemente os pesos
        self.w1 += np.random.randn(*self.w1.shape) * MUTATION_RATE
        self.w2 += np.random.randn(*self.w2.shape) * MUTATION_RATE

    # --- SAVE / LOAD ---
    def save(self, filename="race_ai.pkl"):
        data = {"w1": self.w1, "w2": self.w2}
        with open(filename, "wb") as f:
            pickle.dump(data, f)
        print("Cérebro salvo!")

    def load(self, filename="race_ai.pkl"):
        try:
            with open(filename, "rb") as f:
                data = pickle.load(f)
                self.w1 = data["w1"]
                self.w2 = data["w2"]
            print("Cérebro carregado!")
            return True
        except FileNotFoundError:
            print("Arquivo não encontrado.")
            return False


# --------------- PISTA (Definição) ------------------
CHECKPOINTS = [
    pygame.Rect(390, 90, 120, 20),  # 1
    pygame.Rect(790, 240, 20, 120),  # 2
    pygame.Rect(390, 490, 120, 20),  # 3
    pygame.Rect(90, 240, 20, 120),  # 4
]

WALLS = [
    pygame.Rect(50, 50, 800, 20),  # Topo
    pygame.Rect(50, 530, 800, 20),  # Fundo
    pygame.Rect(50, 50, 20, 500),  # Esq
    pygame.Rect(830, 50, 20, 500),  # Dir
]


# --------------- CARRO ------------------
class Car:
    def __init__(self, brain=None):
        self.x, self.y = 450, 300
        self.angle = -90  # Começa apontando para cima
        self.speed = 0
        self.alive = True
        self.fitness = 0
        self.checkpoint_id = 0
        self.brain = brain if brain else NeuralNetwork()

        # Timeout para evitar carros que ficam parados ganhando ponto
        self.time_to_live = 200

        # Calcular distância inicial até o primeiro alvo para usar na recompensa
        target = CHECKPOINTS[self.checkpoint_id]
        self.dist_to_target = math.hypot(
            self.x - target.centerx, self.y - target.centery
        )

    def get_sensors(self):
        readings = []
        # Sensores espalhados em leque (-60 a +60 graus)
        for i in range(SENSORS):
            angle = math.radians(self.angle - 60 + i * 30)

            # Raycasting simples
            reading = 1.0  # 1.0 significa "livre"
            for d in range(1, 150, 5):  # Pula de 5 em 5 para performance
                check_x = int(self.x + math.cos(angle) * d)
                check_y = int(self.y + math.sin(angle) * d)

                # Colisão com paredes
                hit = False
                if check_x < 0 or check_x >= WIDTH or check_y < 0 or check_y >= HEIGHT:
                    hit = True
                else:
                    for w in WALLS:
                        if w.collidepoint(check_x, check_y):
                            hit = True
                            break

                if hit:
                    reading = d / 150  # Normaliza entre 0 e 1 (perto é pequeno)
                    break
            readings.append(reading)
        return readings

    def update(self):
        if not self.alive:
            return

        # Reduz tempo de vida
        self.time_to_live -= 1
        if self.time_to_live <= 0:
            self.alive = False
            return

        # IA Decide
        sensors = self.get_sensors()
        inputs = np.array(sensors + [self.speed / MAX_SPEED, self.angle / 360])
        outputs = self.brain.forward(inputs)

        steer = outputs[0]  # -1 a 1
        accel = outputs[1]  # -1 a 1

        # Física simples
        self.angle += steer * 5
        self.speed = max(0, min(MAX_SPEED, self.speed + accel * 0.5))

        self.x += math.cos(math.radians(self.angle)) * self.speed
        self.y += math.sin(math.radians(self.angle)) * self.speed

        car_rect = pygame.Rect(int(self.x) - 5, int(self.y) - 5, 10, 10)

        # Colisão Parede
        if any(car_rect.colliderect(w) for w in WALLS):
            self.alive = False
            self.fitness -= 2  # Penalidade por bater
            return

        # Lógica de Checkpoint e Fitness por Aproximação
        target = CHECKPOINTS[self.checkpoint_id]
        dist = math.hypot(self.x - target.centerx, self.y - target.centery)

        # Se aproximou do alvo, ganha ponto. Se afastou, não ganha.
        if dist < self.dist_to_target:
            self.fitness += 0.1  # Recompensa constante por ir na direção certa
            self.dist_to_target = dist

        # Checkpoint atingido
        if car_rect.colliderect(target):
            self.fitness += 10  # Grande recompensa
            self.time_to_live += 150  # Ganha mais tempo de vida
            self.checkpoint_id = (self.checkpoint_id + 1) % len(CHECKPOINTS)

            # Atualiza alvo para o próximo
            target = CHECKPOINTS[self.checkpoint_id]
            self.dist_to_target = math.hypot(
                self.x - target.centerx, self.y - target.centery
            )

    def draw(self, is_best=False):
        if self.alive:
            color = (0, 255, 255) if is_best else (0, 100, 0)
            # Desenha o carro orientado
            end_x = self.x + math.cos(math.radians(self.angle)) * 15
            end_y = self.y + math.sin(math.radians(self.angle)) * 15
            pygame.draw.line(screen, color, (self.x, self.y), (end_x, end_y), 4)
            pygame.draw.circle(screen, color, (int(self.x), int(self.y)), 5)


# ------------- VISUALIZAÇÃO DA REDE -----------------
def draw_network(surface, brain, x, y):
    # Coleta de dados
    layer_sizes = [brain.input_size, brain.hidden_size, brain.output_size]
    activations = [
        brain.last_inputs,
        brain.hidden_activations,
        brain.output_activations,
    ]
    weights = [brain.w1, brain.w2]

    # Configuração visual
    node_radius = 5
    layer_spacing = 60
    node_spacing = 15

    coords = []

    # 1. Calcular posições
    for i, size in enumerate(layer_sizes):
        layer_coords = []
        layer_h = (size - 1) * node_spacing
        y_offset = (max(layer_sizes) * node_spacing - layer_h) / 2
        for j in range(size):
            cx = x + i * layer_spacing
            cy = y + y_offset + j * node_spacing
            layer_coords.append((cx, cy))
        coords.append(layer_coords)

    # 2. Desenhar Pesos (Linhas)
    for l in range(len(weights)):
        w = weights[l]
        for i in range(w.shape[0]):
            for j in range(w.shape[1]):
                val = w[i, j]
                color = BLUE if val > 0 else RED
                thickness = max(1, min(3, int(abs(val) * 2)))
                if abs(val) > 0.1:
                    pygame.draw.line(
                        surface, color, coords[l][i], coords[l + 1][j], thickness
                    )

    # 3. Desenhar Neurônios (Círculos)
    for l in range(len(layer_sizes)):
        for j in range(layer_sizes[l]):
            val = activations[l][j]
            # Normalizar visualização da cor
            intensity = min(1, max(0, abs(val)))
            color_val = int(intensity * 255)

            # Input layer (0-1), outras camadas (-1 a 1)
            if l == 0:
                color = (color_val, color_val, color_val)
            else:
                if val > 0:
                    color = (0, color_val, 0)
                else:
                    color = (color_val, 0, 0)

            pygame.draw.circle(surface, color, coords[l][j], node_radius)
            pygame.draw.circle(surface, WHITE, coords[l][j], node_radius, 1)

    # Labels
    font_s = pygame.font.SysFont("Arial", 12)
    surface.blit(font_s.render("In", True, WHITE), (x, y - 15))
    surface.blit(font_s.render("Hid", True, WHITE), (x + layer_spacing, y - 15))
    surface.blit(font_s.render("Out", True, WHITE), (x + layer_spacing * 2, y - 15))


# ------------- EVOLUÇÃO -----------------
def evolve(cars):
    # Ordena pelo fitness
    cars.sort(key=lambda c: c.fitness, reverse=True)

    best_fitness = cars[0].fitness
    print(f"Melhor fitness: {best_fitness:.2f}")  # Formatação para ver decimais

    new_cars = []

    # Elitismo: Mantém os 5 melhores sem mutação
    for i in range(5):
        new_cars.append(Car(cars[i].brain.copy()))

    # O resto são filhos mutados dos melhores (Top 15)
    parents = cars[:15]
    while len(new_cars) < POPULATION:
        parent = random.choice(parents)
        brain = parent.brain.copy()
        brain.mutate()
        new_cars.append(Car(brain))

    return new_cars


# -------------- LOOP --------------------
cars = [Car() for _ in range(POPULATION)]
generation = 1
running = True
msg_text = ""
msg_timer = 0

while running:
    clock.tick(FPS)
    screen.fill((30, 30, 30))

    # Eventos
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:
            # SAVE
            if event.key == pygame.K_s:
                cars.sort(key=lambda c: c.fitness, reverse=True)
                if cars:
                    cars[0].brain.save()
                    msg_text = "SALVO!"
                    msg_timer = 60

            # LOAD
            if event.key == pygame.K_l:
                loaded_brain = NeuralNetwork()
                if loaded_brain.load():
                    # Reinicia população com clones do carregado
                    new_cars = []
                    new_cars.append(Car(loaded_brain))  # 1 Clone exato
                    for _ in range(POPULATION - 1):
                        clone = loaded_brain.copy()
                        clone.mutate()  # O resto mutado
                        new_cars.append(Car(clone))

                    cars = new_cars
                    generation += 1
                    msg_text = "CARREGADO!"
                    msg_timer = 60

    # Desenha Paredes
    for w in WALLS:
        pygame.draw.rect(screen, (200, 200, 200), w)

    # Desenha Checkpoints
    best_car_now = max(cars, key=lambda c: c.fitness) if cars else None

    for i, c in enumerate(CHECKPOINTS):
        # Destaca o alvo do melhor carro
        color = (
            (255, 255, 0)
            if best_car_now and i == best_car_now.checkpoint_id
            else (0, 0, 100)
        )
        pygame.draw.rect(screen, color, c, 2)

    alive_count = 0
    for car in cars:
        car.update()
        # Desenha o melhor carro diferente
        is_best = car == best_car_now
        if car.alive:
            car.draw(is_best)
            alive_count += 1
        elif is_best:  # Desenha o melhor mesmo se morreu, para ver onde bateu
            car.draw(is_best)

    # Visualização da Rede
    if best_car_now:
        # Fundo semi-transparente
        bg_net = pygame.Surface((220, 150), pygame.SRCALPHA)
        bg_net.fill((0, 0, 0, 180))
        screen.blit(bg_net, (10, HEIGHT - 160))
        draw_network(screen, best_car_now.brain, 30, HEIGHT - 130)

    # Mensagens e HUD
    hud_texts = [
        f"Gen: {generation} | Vivos: {alive_count}",
        f"Melhor Fit: {int(best_car_now.fitness) if best_car_now else 0}",
        "[S] Salvar | [L] Carregar",
    ]

    for i, txt in enumerate(hud_texts):
        t = font.render(txt, True, WHITE)
        screen.blit(t, (10, 10 + i * 25))

    if msg_timer > 0:
        mtxt = font.render(msg_text, True, YELLOW)
        screen.blit(mtxt, (WIDTH // 2 - 30, HEIGHT // 2))
        msg_timer -= 1

    # Troca de geração
    if alive_count == 0:
        print(f"--- Geração {generation} finalizada ---")
        cars = evolve(cars)
        generation += 1

    pygame.display.flip()

pygame.quit()
