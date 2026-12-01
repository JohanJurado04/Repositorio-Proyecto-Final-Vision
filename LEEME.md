# Control del Rover (versión 2)

## Modo continuo
Botón **Encender modo continuo**: ejecuta `generador.py` → crea un lote (20 por defecto) →
apaga el generador → analiza cada imagen con tu `joblib` → mueve el rover digital y la ESP32.
Si "Repetir lotes" está marcado, vuelve a empezar hasta que pulses **Apagar**.
Si el modelo dice `detenerse`, el rover para 2 s y pasa a la siguiente imagen (otra vista).

### Instalar el generador (aparte, en el mismo entorno virtual)
1. Si tienes GPU NVIDIA, instala primero PyTorch **con CUDA** usando el comando que da
   https://pytorch.org/get-started/locally/
2. `pip install -r requirements-generador.txt`
3. Opcional, para probarlo solo: `python generador.py --n 2 --salida generadas/prueba`

La primera vez descarga el modelo (varios GB). Como referencia, conviene una GPU NVIDIA con
6 GB o más; en CPU es muy lento y pide bastante RAM. Revisa la licencia de SDXL-Turbo en su
página de Hugging Face si vas a usar el proyecto más allá de lo académico.

**Sin GPU:** genera las imágenes en Colab, descárgalas a una carpeta y elige
**Fuente: Carpeta de mi PC** (toma las primeras N en orden alfabético).

Cada lote se guarda en `generadas/` y no se borra solo. Las imágenes son independientes:
no forman un recorrido continuo del mismo terreno.

## Instalar y ejecutar
1. **Modelo:** al final del notebook (sección 10) se crea `rover_navegacion.zip`. Saca de ahí
   `modelo_terreno.joblib` y cópialo en la carpeta `modelos/`. Usa solo modelos generados por ti:
   abrir un `.joblib` ajeno puede ejecutar código.
2. En una terminal, dentro de esta carpeta:

       python -m venv .venv
       .venv\Scripts\activate          (Linux/Mac: source .venv/bin/activate)
       pip install -r requirements.txt
       python app.py

3. Abre http://127.0.0.1:5000

`scikit-learn` debe ser la misma versión con la que entrenaste (tu notebook muestra 1.6.1).
Si vuelves a entrenar con otra, cambia el número en `requirements.txt`. Si al cargar el modelo
sale un error de versiones, iguala en tu PC las de numpy y scikit-learn que muestra el notebook.
La prueba manual y la ESP32 funcionan aunque todavía no tengas el modelo.

## Circuito (sin robot)
Cinco LED, cada uno con su resistencia de 220 Ω hacia GND:

| GPIO | Significado          |
|------|----------------------|
| 25   | Izquierda adelante   |
| 26   | Izquierda atrás      |
| 32   | Derecha adelante     |
| 33   | Derecha atrás        |
| 27   | Detenido (rojo)      |

El brillo representa la velocidad. Adelante: 25 y 32. Giro a la derecha: 25 y 33.
Giro a la izquierda: 26 y 32.

Opcional con motores DC: GPIO 25, 26, 32, 33 a IN1..IN4 de un L298N (con los puentes ENA y ENB
puestos), motores con fuente propia y GND común con la ESP32. Nunca conectes un motor a un GPIO.

## ESP32
En Arduino IDE instala el soporte "esp32" (Espressif), abre `esp32/rover_esp32/rover_esp32.ino`
y súbelo.
- **USB (recomendado para empezar):** cierra el Monitor Serie, elige "USB" en la app, escribe el
  puerto (ej. COM3) y pulsa Conectar.
- **WiFi:** escribe tu red (2,4 GHz) en el `.ino`, súbelo, mira la IP en el Monitor Serie
  (115200) y escríbela en la app. El comando WiFi no tiene contraseña: úsalo solo en una red
  de confianza.

La app corre en `localhost` (tu PC). La ESP32 no es parte de localhost: Python le reenvía las
órdenes por USB o por su IP. Si deja de recibirlas durante 0,8 s, se detiene sola.

## Cómo decide el movimiento
Ruta del modelo → en cada tramo gira (si cambia el rumbo) y avanza.
`avanzar` = 70 %, `avanzar_con_precaucion` = 45 %, `detenerse` = no se mueve.
En modo autónomo pasa a la siguiente imagen al terminar, y se pausa si el modelo dice detenerse.
Velocidades y tiempos se cambian al inicio de `control.py`.

**Límites:** es control en lazo abierto (sin sensores). Los ángulos y distancias salen de la
rejilla de la imagen e ignoran la perspectiva: ilustran la decisión, no miden el terreno.

## Archivos
`app.py` servidor · `control.py` órdenes · `enlace_esp32.py` comunicación ·
`static/index.html` interfaz · `nucleo/` módulos de tu notebook, sin cambios
