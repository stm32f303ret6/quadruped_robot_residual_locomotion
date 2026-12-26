# Contexto para continuar: defensa oral del TFG (Universidad Siglo 21)

Última actualización: 2026-12-24. Este archivo reúne todo lo necesario para que otra IA (o una sesión nueva) siga ayudando con la defensa sin repetir el trabajo ya hecho.

---

## 1. Quién es el usuario y cómo trabajar con él

- Estudiante de la **Licenciatura en Inteligencia Artificial y Robótica, Universidad Siglo 21**. Modalidad del TFG: **Prototipado Tecnológico**.
- Autor: **Ricardo Sebastian Casimiro**. Tutor: **Pablo Alejandro Virgolini**. Es de Salta.
- Escribe en **castellano rioplatense (voseo)**, a veces sin tildes. Respondele en castellano.
- **Privacidad:** no pongas DNI, legajo ni email en las diapositivas ni los mandes a servicios externos.
- Le gusta discutir primero la estructura y después ejecutar. Cuando propone algo, suele contestar con listas numeradas cortas ("1. ok, 2. saquemos X…").
- Prefiere decir **los términos técnicos en inglés** (policy, reward, swing/stance, gait, FSM, action space…). Ver §6.4.

## 2. Estado actual (resumen de una línea)

La presentación tiene 16 diapositivas, guion completo en las notas y términos técnicos en inglés. **Falta:** revisarla visualmente, ensayar la demo, preparar las preguntas del tribunal y exportarla. La fecha de la defensa todavía no se sabe.

---

## 3. Cómo es la defensa oral en Siglo 21

Fuente: transcripción del taller del Gabinete de Bienestar, en `../simplescreenrecorder-2026-12-03_18.34.48.txt` (raíz de este repo). El taller es general para todas las carreras.

- **35 minutos** de presentación, **presencial en el Campus Córdoba**. Antes hay una charla informal corta para romper el hielo.
- Recomiendan un **guion de 20–30 minutos**. No hace falta hablar los 35 minutos enteros.
- **El trabajo escrito ya está aprobado** (pasó por el CAE). El tribunal evalúa **cómo se presenta y se defiende**, con otra rúbrica.
- **Preguntas al final**, después de los 35 minutos. Salen del interés del tribunal sobre *tu* trabajo (ampliación o reflexión), no de conceptos de materias. Si la presentación aclara bien las cosas, hay menos preguntas. Si no sabés algo, decilo y explicá cómo lo averiguarías.
- **Estructura sugerida:** introducción y justificación → antecedentes y marco teórico, *muy por arriba* (el tribunal ya lo sabe) → objetivos → **nudo: lo que hiciste (lo más importante)** → conclusiones.
- **Diapositivas:** poco texto, palabras clave, frases disparadoras, nada de "machete". Sugieren 10–15, aceptable hasta unas 20. Animaciones: no están prohibidas, pero conviene no complicarse. Herramienta libre (PowerPoint, Canva, Prezi o PDF). Se pueden poner links.
- **Logística:** las PCs del campus **no aceptan pendrive**. La presentación tiene que estar en mail, WhatsApp Web o Drive.
- **Particularidad de su carrera (lo dijo el usuario):** lleva **su propia notebook** (esta máquina) y puede mostrar la simulación en vivo.

---

## 4. La tesis (documento evaluado)

- **PDF:** `../CASIMIRO RICARDO - Prototipado - E3 Corregido-1.pdf` (raíz de este repo, sin trackear en git).
- **Texto extraído:** `pdftotext -layout "CASIMIRO RICARDO - Prototipado - E3 Corregido-1.pdf" tesis.txt`.
- **Imágenes:** `pdfimages -png <pdf> img`. `img-000` es el logo Siglo 21, verde `#00402F`. También están el CAD, el prototipo con primitivas, la GUI y el login.
- **Título oficial:** *"Control Adaptativo de Locomoción en un Robot Cuadrúpedo mediante Aprendizaje por Refuerzo Profundo y Modelo Cinemático"*.

### Objetivos

- **General:** un sistema de control adaptativo para un cuadrúpedo de 12 GDL que combine el modelo cinemático con RL.
- **Específicos:**
  1. Validar el modelo de simulación, incluida la cadena cerrada de 5 barras.
  2. Control cinemático (FK/IK) con postura estable y marcha básica.
  3. Usar el modelo cinemático como punto de partida de PPO para reducir la convergencia.
  4. Demostrar que el híbrido supera a los enfoques puros (estabilidad, eficiencia energética, terreno).

### Resultados según el documento (son los que usa la presentación)

| Caso | Distancia (17 s) |
|---|---|
| Cinemático, terreno plano | 0.5 m |
| Cinemático, terreno irregular | 0.28 m ("patinó, se trabó") |
| Híbrido (RL), terreno irregular | 2.76 m (≈10×) |

### Conclusiones del documento

- El hallazgo clave fue aplicar los residuals sobre el **gait controller**, no sobre la IK.
- Menos sensores rindió mejor.
- PPO es sensible, y cada experimento llevaba ≥30 min.
- Líneas futuras: mundo real (sim-to-real), desplazamientos laterales y giros, saltos y obstáculos.

### Otros datos del documento

- Tabla de competencia: Spot, ANYmal, Unitree Go2, MIT Mini Cheetah, Stanford Pupper.
- Metodología Scrum adaptada.

### Puntos débiles a tener presentes

Ya están contemplados en las notas.

- **Dimensiones del environment:** el documento dice observación de **48-D** (planificada, p.19) y **65-D obs / 12 acciones** (UML, Fig. 5). El código final tiene **69-D obs / 16 acciones** (12 residuals + 4 deltas de gait). Los números del documento corresponden a versiones anteriores.
- **Objetivos 3 y 4 no se midieron del todo:** no hay comparación contra RL puro ni medición energética. Por eso se agregó la columna "Lo que quedó abierto" en Conclusiones.
- **ROS 2 + GUI comandan solo el gait cinemático,** no la policy RL. La policy se evalúa con `tests/compare_baseline_adaptive.py`.
- **Contraseñas en texto plano** en SQLite (GUI). El usuario pidió **no incluir la sección de gestión** (costos, riesgos, seguridad).

---

## 5. Código

### 5.1 Repo de la tesis (lo evaluado): https://github.com/stm32f303ret6/tesis

- **Copia local con el modelo entrenado:** `~/Desktop/repos/rl_fix`, rama `merging_to_main`, commit `88ffd25`.
  - Está un commit detrás de `origin/main` (`6a2b28c`). Le falta el cambio Space stop/run en `play_adaptive_policy.py`.
  - Las otras carpetas `~/Desktop/repos/tesis*` son viejas.
- **Clonado:** el repo pesa unos 3 GB por los checkpoints. Clonar con `--filter=blob:limit` + sparse checkout excluyendo `runs/`.
- **Archivos clave:**
  - `envs/adaptive_gait_env.py`:
    - `IK_PARAMS`: L1 = 0.045, L2 = 0.06, base_dist = 0.021, mode = 2.
    - Reward en ~L259–300.
    - Terminación: |roll| o |pitch| > 60° (`_check_termination`, ~L302).
  - `ik.py`
  - `gait_controller.py`: defaults body_height 0.07, step_length 0.05, step_height 0.015, cycle_time 0.8.
  - `sim.py`: `--terrain flat|rough`.
  - `gui/gui.py`. Usuarios en `gui/setup_database.py`: `developer` y `operator`.
  - `tests/compare_baseline_adaptive.py` (demo comparativa) y `play_adaptive_policy.py`.
  - Policy final en `runs/adaptive_gait_20251115_180640`.
- **Robot y control:**
  - 12 DOF. Cada pata es un **5-bar SCARA paralelo**: 2 motores separados 21 mm, brazo 45 mm, antebrazo 60 mm, IK mode 2 (codos hacia afuera, forma de diamante). Un tercer motor hace la abducción.
  - Pipeline OpenSCAD → STL → MuJoCo. La cadena cerrada se modela con `<connect>` equality constraints.
  - IK por ley de cosenos; FK para verificar.
  - Swing con Bézier cúbica y stance lineal.
  - FSM de 2 estados (librería `transitions`): trote diagonal FL+RR / FR+RL.
- **RL:**
  - PPO de Stable-Baselines3 (residual).
  - Acción de 16 = 12 residuals de pie (±1 cm) + 4 deltas de gait. Con acción cero se reproduce el trote cinemático.
  - Final: **30M timesteps, 84 envs**, terreno `world_train.xml` (rough).
  - Reward:
    - velocidad hacia adelante ×2000;
    − 2|vy|;
    - contact pattern +0.2 si coincide con la FSM, −0.5 si no;
    - estabilidad −2·(roll² + pitch² + yaw²) en grados.
- **ROS 2 Jazzy (`sim.py`):**
  - Publica `robot_camera` y `body_state`.
  - Se suscribe a `movement_command` (Int32: 0 stop, 1 adelante, 2 atrás).
  - Service `restart_simulation`.
- **GUI:** PyQt5, login SQLite, joystick por pygame.
- **Imagen de comparación del repo:** `tests/baseline_vs_adaptive_comparison.png` (0.492 / 0.298 / 2.458 m). No se usó, porque el usuario eligió los números del documento.
- **Chequeo headless del 2026-12-17 con MuJoCo 3.8.1:** la policy todavía camina. Con 9 s simulados: RL rough 3.98 m, cinemático rough 0.43 m, plano 0.46 m. Otra corrida del test dio 0.506 / 0.299 / 3.191 m.
  - **En vivo los números varían:** el test cuenta 17 s de reloj y depende de la CPU. Está aclarado en las notas de Resultados.
- **Notebook:** solo CPU, ROS 2 Jazzy, MuJoCo 3.8.1.

### 5.2 Este repo (`quadruped_robot_residual_locomotion`): mejora posterior, NO evaluada

- Entrenamiento en GPU con MuJoCo Warp (4096 envs).
- Modo omnidireccional (teclado W/S/A/D/Q/E).
- Policy de get-up.
- Modelo realista de servo (torque, fricción, inercia).
- **Demo opcional:** `python3 play_robust_policy.py --keyboard` con las policies de caminata y get-up (comando completo en el README).
  - Teclas: `3` camina con RL, `4` cinemático puro, `F` alterna plano/rough, Ctrl + clic derecho arrastra el robot, `2` stand (se levanta).
- **Se presenta solo como "trabajo posterior",** 1–2 min al final. La demo principal es la del TFG.

---

## 6. La presentación

### 6.1 Dónde está

- **Artifact de diapositivas (claude.ai):** https://claude.ai/artifact/Szw5TnxGtLAv14mjq1fEVM
  - Slug `d28b2ffe-d025-457f-9080-5b15b01e04b0`.
  - Última versión: `1797829170-3250` ("Términos técnicos en inglés").
  - Es privado (solo el dueño). Título: "Defensa TFG: control adaptativo de un cuadrúpedo".
- **Copia local de las fuentes (versión `1797829170-3250`):** `defensa_tfg/deck/project/` (`deck.json`, `deck.css`, `slides/*.html`).
- **Cómo editar con las herramientas de artifacts (Claude Code con el MCP `claude-artifacts`):**
  1. Leer las reglas del tipo: `read_file(slug, path="SKILL.md")`.
  2. `list_files(slug)` para obtener la versión viva.
  3. `read_file` de los archivos a cambiar (o editar la copia local si coincide el sha256).
  4. `publish_files(slug, base_version=<viva>, mode="patch", files=[{as: "project/slides/x.html", path: ...}])`.
  - Al usuario se le dice "actualicé", no "publiqué".
- **Reglas del tipo de diapositivas usadas:**
  - Lienzo 1920×1080, padding 128 px. Las diapositivas de contenido usan `128 128 160` para dejar la banda del pie (`.foot`).
  - Fuente mínima 24 px.
  - Las palabras sobre SVG van como `<p>` posicionados.
  - Diagramas con `x-connector` / `x-shape`.
  - Notas del orador en `<aside>`.
  - Exporta a PDF/PPTX desde Compartir › Exportar.
- **Estilo:**
  - Fondo claro `#F5F6F1` (alterno `#E6ECE7`).
  - Verde Siglo 21 `#00402F`; acento naranja `#A34C08` para texto y `#C8661A` para barras.
  - Tinta `#12261F`; cuerpo `#44524C`.
  - Tipografías Space Grotesk (títulos) e Inter (cuerpo). Escala 104 / 60 / 36 / 28 / 24.
  - El contraste se verificó.
  - **Logo Siglo 21 en la portada** (pedido del usuario) y repetido en "Gracias".
- **Imágenes subidas** (URLs `/_blob/...` dentro del artifact):

| Imagen | Blob | Origen |
|---|---|---|
| logo Siglo 21 | `c378a81802507b729606f0433b618ac0` | PDF img-000 |
| hero_rough (portada) | `f5981435d79b7798a14fc75cf82d7d8b` | render MuJoCo propio |
| hero_flat (motivación) | `85046a3ec22f0a99dd93df58cfd299c5` | render MuJoCo propio |
| primitivas | `fbda4547f398e832f09d87174908f77f` | PDF |
| cad_mujoco | `55935ff05001a37cfa1733155f8345dd` | PDF |
| gui_login | `a9e3d1494814138e0e17aa80c445383d` | PDF |
| gui_main | `238998a7230fddc1cf29aca17696a6cb` | PDF |
| mejorado_rough | `dc3cf6f9fba84d587664ca23853b7aab` | frame de `demo.mp4` (este repo) |

- **Cómo se hicieron los renders** (el script se perdió con el scratchpad):
  - `MUJOCO_GL=egl`, instanciando `AdaptiveGaitEnv` de `rl_fix`.
  - Se ocultaron los ejes del mundo poniendo alpha 0 en `geom_rgba`: cápsulas size 0.001 y cilindro size 0.02 del body `origin_axes`.
  - Se apagaron frames y sites.

### 6.2 Decisiones del usuario (no reabrir)

1. **Sin diapositiva ni recuadro de gestión** (costos, riesgos, seguridad).
2. **Números del documento:** 0.5 / 0.28 / 2.76 m.
3. **La demo va justo después de Resultados.**
4. **Guion completo en las notas del orador**, en primera persona y con tiempos.
5. **Figuras del PDF y de los repos.**
6. **Estilo "claro":** se interpretó como fondo claro. El usuario no objetó, pero "claro" también puede significar "sí, obvio"; si pide oscuro, cambiarlo.
7. **Logo Siglo 21 en la portada.**
8. **Orden:** primero el TFG; lo de este repo al final, como "trabajo posterior".
9. **Términos técnicos en inglés** (ver §6.4).

### 6.3 Diapositivas (orden, tiempo en notas, contenido)

Total ≈ 28 min con la demo.

| # | id | Tiempo | Contenido |
|---|---|---|---|
| 1 | cover | 0:30 | Panel izquierdo: logo, "TFG · Prototipado Tecnológico", título oficial, autor, tutor, carrera. hero_rough a la derecha. Sin fecha. |
| 2 | motivacion | 1:30 | "Las patas llegan donde las ruedas no". Rescate, inspección, exploración. Card "Por qué lo elegí". hero_flat. |
| 3 | problema | 2:00 | Cards "Control cinemático" vs "Reinforcement Learning (RL)". "Falta un framework…". Tabla de plataformas (Open source / Costo), con la fila "Este proyecto". |
| 4 | objetivos | 1:00 | Card oscura con el objetivo general + grilla 2×2 de específicos. |
| 5 | metodologia | 1:30 | Scrum. 5 etapas (primitivas 2/3 DOF → Gait con Bézier y FSM → CAD → Environment RL + PPO → GUI + ROS 2). 6 herramientas con motivo. |
| 6 | robot | 2:00 | CAD en MuJoCo + prototipo con primitivas. "12 DOF". "Patas de 5 barras". Notas: equality constraints. |
| 7 | cinematica | 2:00 | SVG de la pata 5 barras (21/45/60 mm, pie (x, z)). Cards IK / FK / tercer motor. |
| 8 | marcha | 2:00 | "Gait: trote diagonal". SVG del swing (Bézier) y del stance (recta), con step height / step length. Pills body height, step length, step height, cycle time. "FSM de dos fases" (Fase 1/2, en swing…). |
| 9 | hibrida | 2:30 | "Arquitectura híbrida: corregir, no reemplazar", eyebrow "residual RL". Diagrama Policy PPO → (4 ajustes) → Gait controller → ⊕ ← (12 residuals de pie ±1 cm) → IK → MuJoCo (12 motores), con lazo de observación. Banda: "Si la policy devuelve cero, el robot hace el trote cinemático". |
| 10 | entrenamiento | 2:00 | Big numbers: 30 M timesteps / 84 environments / 69 observation space / 16 action space (12 + 4). Reward: Premia (velocidad adelante, contact pattern según la FSM), Castiga (velocidad lateral; roll, pitch y yaw). Termina con roll/pitch > 60°. Card "Lo que aprendí". Notas: explicación 48/65/12. |
| 11 | interfaz | 1:30 | "GUI y ROS 2". Captura de la GUI. Diagrama GUI ↔ Simulación con topics `movement_command`, `robot_camera`, `body_state` y service `restart_simulation` (punteado). Login con usuarios developer y operator. |
| 12 | resultados | 1:30 | "Distancia recorrida en 17 segundos". Barras 0.50 / 0.28 / 2.76 m (la del híbrido en naranja). "≈ 10×" frente al baseline cinemático. |
| 13 | demo | 3:30 | Fondo verde. "Demo en vivo": 1 GUI, 2 Baseline vs. híbrido. Pie: "video de respaldo". Notas con los comandos. |
| 14 | conclusiones | 2:30 | 3 cards: Lo que se logró / Lo que aprendí / Lo que quedó abierto (RL puro, eficiencia energética, sim-to-real). |
| 15 | posterior | 2:00 | "Las líneas futuras, en marcha". "Lo hice después de entregar el TFG: no forma parte de lo evaluado". Tabla Línea futura → Lo que hice (servo realista / omnidireccional / policy de get-up / Extra: GPU). Imagen mejorado_rough. Notas con la demo opcional por teclado. |
| 16 | gracias | 0:20 | "Gracias", "¿Preguntas?", link github.com/stm32f303ret6/tesis, logo. |

### 6.4 Términos en inglés (decisión del 2026-12-21)

- **Pasados a inglés:**
  - policy, reward, swing/stance, gait / gait controller;
  - body height, step length, step height, cycle time;
  - FSM, residuals / residual RL, RL / Reinforcement Learning;
  - timesteps, environments, action space / observation space, roll/pitch/yaw;
  - topics / service, GUI, DOF, framework, open source, equality constraints, baseline, sim-to-real, get-up.
- **Quedaron en castellano:**
  - el título oficial y el objetivo general (son textuales del documento);
  - cinemática inversa/directa, con (IK)/(FK);
  - red neuronal, episodio, observación, terreno irregular, trote.
- **En las notas,** la primera aparición de cada término lleva una glosa corta en castellano para el tribunal.

### 6.5 Plan de la demo (notas de la diapositiva 13)

1. **Preparación:** `source /opt/ros/jazzy/setup.bash` y dos terminales abiertas en `~/Desktop/repos/rl_fix`.
2. **Parte 1, GUI (~2 min):**
   - Terminal 1: `python3 sim.py --terrain rough`.
   - Terminal 2: `python3 gui/gui.py`.
   - Login como operator o developer. Mostrar la cámara, el joystick adelante/atrás, el gráfico de posición y el reinicio.
3. **Parte 2 (~1.5 min):** `python3 tests/compare_baseline_adaptive.py`. Corre los 3 casos, 17 s cada uno, y al final muestra un gráfico.
4. **Si algo falla,** no arreglarlo en vivo: pasar al video de respaldo (todavía no está grabado).
5. **Nadie probó la demo de punta a punta** en las condiciones de la defensa.

---

## 7. Pendientes (en orden sugerido)

1. **Revisión visual de la presentación.** En esta máquina no hubo forma de previsualizarla: no hay Playwright instalado y no se debe instalar nada. Revisar sobre todo las diapositivas 7, 8, 9, 11 y 12 (diagramas posicionados a mano) por textos cortados o superpuestos. Pedirle al usuario capturas o comentarios.
2. **Confirmar con el usuario** la lista de términos en inglés y la columna "Lo que quedó abierto" (se puede quitar).
3. **Ensayar la demo de punta a punta** en la notebook y **grabar el video de respaldo**. Opcional:
   - actualizar `rl_fix` a `origin/main`;
   - escribir un `demo.sh` que abra todo. Se ofreció y no se pidió todavía.
4. **Preparar las preguntas probables del tribunal**, con respuestas cortas en primera persona:
   - ¿Por qué PPO y no SAC/TD3?
   - ¿Por qué residual RL?
   - ¿Por qué 5 barras?
   - ¿Cómo se eligieron los pesos del reward?
   - ¿Por qué menos sensores rindió mejor?
   - Discrepancia 48/65/69.
   - ¿Por qué no se comparó contra RL puro ni se midió energía?
   - sim-to-real gap.
   - ¿Por qué ROS solo comanda el cinemático?
   - Variabilidad entre corridas y semillas.
   - Contraseñas en texto plano.
   - ¿Cuánto tardó el entrenamiento?
   - ¿Qué harías distinto?
5. **Fecha de la defensa:** desconocida. Agregarla a la portada cuando se sepa, si el usuario quiere.
6. **Exportar a PDF y PPTX** (Compartir › Exportar) y guardar copias en Drive o mail. No usar pendrive.
7. **Ensayo cronometrado del guion,** objetivo 25–30 min incluida la demo.

## 8. Archivos útiles

| Ruta | Qué es |
|---|---|
| `../CASIMIRO RICARDO - Prototipado - E3 Corregido-1.pdf` | Tesis aprobada |
| `../simplescreenrecorder-2026-12-03_18.34.48.txt` | Transcripción del taller sobre la defensa oral |
| `deck/project/` | Fuentes de la presentación (copia de la versión `1797829170-3250`) |
| `~/Desktop/repos/rl_fix` | Código de la tesis con el modelo entrenado (para la demo) |
| `https://github.com/stm32f303ret6/tesis` | Repo público de la tesis |
| `../demo.mp4` | Video comparativo del repo mejorado (73 s) |
| `../runs/warp_getup_low3_20261212_192707/getup_demo.mp4` | Video de la policy de get-up (repo mejorado) |
