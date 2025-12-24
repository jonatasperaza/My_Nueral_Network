import pygame
import numpy as np
import math
import random
import pickle  # <--- IMPORTANTE: Para salvar arquivos

pygame.init()

# ================= CONFIG =================
WIDTH, HEIGHT = 900, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("IA Corrida 2D - 'S' para Salvar, 'L' para Carregar")
clock = pygame.time.Clock()

# Cores
GRAY = (120, 120, 120)
DARK_GRAY = (50, 50, 50)
BLACK = (0, 0, 0)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
BLUE = (50, 50, 255)
WHITE = (255, 255, 255)
YELLOW = (255, 255, 0)

# ================= PISTA =================
track_offset_y = 50
outer_track = pygame.Rect(50, 50 + track_offset_y, 800, 500)
inner_track = pygame.Rect(250, 200 + track_offset_y, 400, 200)

checkpoints = [
    pygame.Rect(440, 50 + track_offset_y, 20, 100),
    pygame.Rect(830, 290 + track_offset_y, 20, 20),
    pygame.Rect(440, 480 + track_offset_y, 20, 20),
    pygame.Rect(50, 290 + track_offset_y, 20, 20),
]

START_X, START_Y = 450, 140 + track_offset_y


# ================= REDE NEURAL =================
class Brain:
    def __init__(self):
        self.input_size = 7
        self.hidden_size = 12
        self.output_size = 2

        self.w1 = np.random.randn(self.input_size, self.hidden_size)
        self.w2 = np.random.randn(self.hidden_size, self.output_size)

        self.hidden_activations = np.zeros(self.hidden_size)
        self.output_activations = np.zeros(self.output_size)

    def forward(self, x):
        self.hidden_activations = np.tanh(x @ self.w1)
        self.output_activations = np.tanh(self.hidden_activations @ self.w2)
        return self.output_activations

    def clone(self):
        b = Brain()
        mutation_rate = 0.05
        b.w1 = self.w1 + np.random.randn(*self.w1.shape) * mutation_rate
        b.w2 = self.w2 + np.random.randn(*self.w2.shape) * mutation_rate
        return b

    # --- FUNÇÕES PARA SALVAR/CARREGAR ---
    def save_weights(self, filename="melhor_cerebro.pkl"):
        with open(filename, "wb") as f:
            pickle.dump((self.w1, self.w2), f)
        print("Brain salvo com sucesso!")

    def load_weights(self, filename="melhor_cerebro.pkl"):
        try:
            with open(filename, "rb") as f:
                self.w1, self.w2 = pickle.load(f)
            print("Brain carregado com sucesso!")
            return True
        except FileNotFoundError:
            print("Arquivo de save não encontrado.")
            return False


# ================= CARRO =================
class Car:
    def __init__(self, brain=None):
        self.x, self.y = START_X, START_Y
        self.angle = -90

        self.velocity = 0
        self.max_speed = 8
        self.acceleration = 0.4
        self.braking = 0.8
        self.friction = 0.96

        self.brain = brain or Brain()
        self.alive = True
        self.fitness = 0
        self.laps = 0
        self.last_checkpoint = -1
        self.visited = set()
        self.last_inputs = np.zeros(7)
        self.frames_stopped = 0

    def sensors(self):
        dists = []
        for a in [-60, -30, 0, 30, 60]:
            angle = math.radians(self.angle + a)
            hit = False
            for d in range(1, 150):
                px = int(self.x + math.cos(angle) * d)
                py = int(self.y + math.sin(angle) * d)

                if not outer_track.collidepoint(px, py) or inner_track.collidepoint(
                    px, py
                ):
                    dists.append(1.0 - (d / 150))
                    hit = True
                    break
            if not hit:
                dists.append(0.0)
        return dists

    def update(self):
        if not self.alive:
            return

        sensor_data = self.sensors()
        inputs = sensor_data + [
            self.velocity / self.max_speed,
            (self.angle % 360) / 360,
        ]
        self.last_inputs = np.array(inputs)

        out = self.brain.forward(self.last_inputs)

        throttle_brake = out[0]
        steering = out[1]

        if throttle_brake > 0:
            self.velocity += throttle_brake * self.acceleration
        else:
            self.velocity += throttle_brake * self.braking

        self.velocity *= self.friction
        self.velocity = max(0, min(self.max_speed, self.velocity))

        turn_factor = min(1.0, self.velocity / 2.0)
        self.angle += steering * 6 * turn_factor

        self.x += math.cos(math.radians(self.angle)) * self.velocity
        self.y += math.sin(math.radians(self.angle)) * self.velocity

        if not outer_track.collidepoint(self.x, self.y) or inner_track.collidepoint(
            self.x, self.y
        ):
            self.alive = False
            self.fitness -= 5
            return

        if self.velocity < 0.5:
            self.frames_stopped += 1
            if self.frames_stopped > 100:
                self.alive = False
                self.fitness -= 10
                return
        else:
            self.frames_stopped = 0

        for i, cp in enumerate(checkpoints):
            if cp.collidepoint(self.x, self.y):
                expected_cp = (self.last_checkpoint + 1) % len(checkpoints)
                if i == expected_cp:
                    self.fitness += 50
                    self.last_checkpoint = i
                    self.visited.add(i)
                    if len(self.visited) == len(checkpoints):
                        self.fitness += 200
                        self.laps += 1
                        self.visited.clear()

        self.fitness += self.velocity * 0.1

    def draw(self, best=False):
        color = BLUE if best else RED
        angle_rad = math.radians(self.angle)

        p1 = (self.x + math.cos(angle_rad) * 10, self.y + math.sin(angle_rad) * 10)
        p2 = (
            self.x + math.cos(angle_rad + 2.5) * 6,
            self.y + math.sin(angle_rad + 2.5) * 6,
        )
        p3 = (
            self.x + math.cos(angle_rad - 2.5) * 6,
            self.y + math.sin(angle_rad - 2.5) * 6,
        )

        pygame.draw.polygon(screen, color, [p1, p2, p3])


# ================= VISUALIZAÇÃO =================
def draw_network(surface, car, x_start, y_start):
    brain = car.brain
    layer_sizes = [brain.input_size, brain.hidden_size, brain.output_size]
    activations = [car.last_inputs, brain.hidden_activations, brain.output_activations]
    weights = [brain.w1, brain.w2]

    node_radius = 6
    layer_spacing = 80
    node_spacing = 18

    coords = []
    for i, size in enumerate(layer_sizes):
        layer_coords = []
        layer_height = (size - 1) * node_spacing
        y_offset = (max(layer_sizes) * node_spacing - layer_height) / 2
        for j in range(size):
            cx = x_start + i * layer_spacing
            cy = y_start + y_offset + j * node_spacing
            layer_coords.append((cx, cy))
        coords.append(layer_coords)

    for l in range(len(weights)):
        w_matrix = weights[l]
        for i in range(w_matrix.shape[0]):
            for j in range(w_matrix.shape[1]):
                weight_val = w_matrix[i, j]
                color = BLUE if weight_val > 0 else RED
                thickness = min(4, max(1, int(abs(weight_val) * 2)))
                if abs(weight_val) > 0.1:
                    pygame.draw.line(
                        surface, color, coords[l][i], coords[l + 1][j], thickness
                    )

    for l in range(len(layer_sizes)):
        for j in range(layer_sizes[l]):
            cx, cy = coords[l][j]
            activation = activations[l][j]
            if l == 0:
                val = int(max(0, min(1, activation)) * 255)
                color = (val, val, val)
            else:
                if activation > 0:
                    val = int(min(1, activation) * 255)
                    color = (0, val, 0)
                else:
                    val = int(min(1, abs(activation)) * 255)
                    color = (val, 0, 0)
            pygame.draw.circle(surface, color, (cx, cy), node_radius)
            pygame.draw.circle(surface, WHITE, (cx, cy), node_radius, 1)


# ================= POPULAÇÃO =================
POP = 50
cars = [Car() for _ in range(POP)]
generation = 1
font = pygame.font.SysFont("Arial", 20)

GEN_TIME = 60 * 15
frame_count = 0
msg_timer = 0
msg_text = ""

# ================= LOOP =================
running = True
while running:
    clock.tick(60)
    frame_count += 1
    screen.fill(DARK_GRAY)

    pygame.draw.rect(screen, BLACK, outer_track)
    pygame.draw.rect(screen, GRAY, inner_track)

    for i, cp in enumerate(checkpoints):
        pygame.draw.rect(screen, GREEN, cp, 1)

    alive = 0
    cars.sort(key=lambda c: c.fitness, reverse=True)
    best_car_now = cars[0]

    for car in cars:
        car.update()
        if car.alive or car == best_car_now:
            car.draw(best=(car is best_car_now))
        if car.alive:
            alive += 1

    # Visualização
    net_bg = pygame.Surface((300, 250), pygame.SRCALPHA)
    net_bg.fill((0, 0, 0, 150))
    screen.blit(net_bg, (10, 10))
    if best_car_now.alive:
        draw_network(screen, best_car_now, 40, 50)

    # HUD
    hud_texts = [
        f"Geração: {generation}",
        f"Vivos: {alive}/{POP}",
        f"Melhor Speed: {best_car_now.velocity:.2f}",
        f"Melhor Fitness: {int(best_car_now.fitness)}",
        "[S] Salvar | [L] Carregar",
    ]
    for i, text in enumerate(hud_texts):
        screen.blit(font.render(text, True, WHITE), (WIDTH - 250, 20 + i * 25))

    # Mensagem de Save/Load
    if msg_timer > 0:
        msg_surf = font.render(msg_text, True, YELLOW)
        screen.blit(msg_surf, (WIDTH // 2 - 50, HEIGHT // 2))
        msg_timer -= 1

    # Lógica de Troca de Geração
    if alive == 0 or frame_count > GEN_TIME:
        frame_count = 0
        cars.sort(key=lambda c: c.fitness, reverse=True)

        best_fitness = cars[0].fitness
        best_laps = cars[0].laps
        print(f"Gen {generation} | Fit: {best_fitness:.2f} | Voltas: {best_laps}")

        elites = cars[:8]
        new_cars = []
        for i in range(POP):
            if i == 0:
                new_cars.append(Car(brain=cars[0].brain))  # Clone exato do melhor
            else:
                parent = random.choice(elites)
                new_cars.append(Car(brain=parent.brain.clone()))  # Filhos mutados

        cars = new_cars
        generation += 1

    # Eventos e Inputs
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:
            # --- SALVAR (S) ---
            if event.key == pygame.K_s:
                # Salva o cérebro do melhor carro atual
                cars.sort(key=lambda c: c.fitness, reverse=True)
                cars[0].brain.save_weights()
                msg_text = "MODELO SALVO!"
                msg_timer = 60  # Mostra mensagem por 1 segundo (60 frames)

            # --- CARREGAR (L) ---
            if event.key == pygame.K_l:
                # Carrega o cérebro e reinicia toda a população baseada nele
                loaded_brain = Brain()
                if loaded_brain.load_weights():
                    # Reinicia população: todos viram clones mutados do cérebro carregado
                    new_cars = []
                    # O carro 0 é o clone perfeito do save
                    new_cars.append(Car(brain=loaded_brain))
                    for i in range(POP - 1):
                        # O resto são variações (mutações)
                        mutated_brain = loaded_brain.clone()
                        new_cars.append(Car(brain=mutated_brain))

                    cars = new_cars
                    frame_count = 0
                    generation += 1
                    msg_text = "MODELO CARREGADO!"
                    msg_timer = 60
                    print("População reiniciada com o modelo carregado.")

    pygame.display.flip()

pygame.quit()
