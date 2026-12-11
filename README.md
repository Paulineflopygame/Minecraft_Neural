https://app.notion.com/p/Pruebas-Red-Neuronal-41fc6679efa980afa2e6fd873d0535cb?source=copy_link

# Minecraft Neural

Aplicación de escritorio para clasificar biomas de Minecraft con Python,
Tkinter y PyTorch. Entrena en el ordenador del usuario con CPU o CUDA NVIDIA;
permite configurar arquitecturas JSON, comparar métricas y guardar modelos.

## Instalar desde cero en Windows con PyCharm

Esta guía está pensada para alguien que recibe **solo el enlace a GitHub** (por ejemplo,
un profesor). No necesita copiar archivos ni entornos virtuales de otro ordenador.

### 1. Instalar los requisitos antes de clonar

1. Instala [Python 3.12 de 64 bits](https://www.python.org/downloads/) con **pip**
   y **Tcl/Tk (Tkinter)**. Python 3.11–3.13 también se admite, pero se recomienda 3.12.
2. Instala [Git para Windows](https://git-scm.com/downloads/win).
3. Instala [Git LFS](https://git-lfs.com/) **antes de clonar**. Git LFS es necesario
   para descargar los modelos históricos `.pth` y las imágenes publicadas mediante LFS.
   En PowerShell ejecuta una vez:

   ```powershell
   git lfs install
   ```

4. Instala [PyCharm](https://www.jetbrains.com/pycharm/download/).
5. Si quieres entrenar con **CUDA**, necesitas una GPU NVIDIA con controlador compatible
   y actualizado. **Sin GPU NVIDIA también funciona**: se instalará PyTorch para CPU.

> Los modelos históricos de Git LFS y las dependencias pueden requerir varios GB.
> Para la primera descarga de los dos datasets conviene disponer de 2 GiB libres adicionales.

### 2. Clonar desde PyCharm

1. Abre PyCharm y selecciona **Clone Repository** / **Get from VCS**
   (si ya tienes otro proyecto abierto: **Git → Clone**).
2. En **URL** pega:

   ```text
   https://github.com/Paulineflopygame/Minecraft_Neural.git
   ```

3. Elige una carpeta local vacía (por ejemplo
   `C:\Users\Profesor\PycharmProjects\Minecraft_Neural`) y pulsa **Clone**.
   El repositorio es público y no exige iniciar sesión en GitHub para leerlo.
4. Abre el proyecto clonado y, si PyCharm propone crear un entorno virtual,
   **no es necesario crearlo manualmente**: `setup.py` creará `.venv`.

Una vez clonado, en la terminal de PyCharm (situada **en la raíz del proyecto**)
comprueba que Git LFS ha terminado de descargar los modelos:

```powershell
git lfs pull
```

Si prefieres **entrenar desde cero** y no necesitas cargar los modelos históricos,
puedes omitir `git lfs pull`; para cargar uno de esos `.pth` más adelante sí
deberás descargarlo. Un archivo `.pth` de unos pocos bytes es solo un puntero
LFS, **no** un modelo cargable.

### 3. Instalar y abrir la aplicación

Abre **Terminal** dentro de PyCharm. Debes ver una ruta terminada en
`Minecraft_Neural>`. Comprueba Python:

```powershell
py -3.12 --version
```

Después ejecuta **desde la raíz**, donde están `README.md` y `setup.py`:

```powershell
py -3.12 setup.py
```

La primera ejecución descarga y comprueba los 41 biomas y la clase `Null`, genera la clase agrupada `snowy`, crea `.venv`,
instala PyTorch/torchvision y las dependencias de `minecraft_biomas/requirements.txt`,
verifica el entorno y **abre automáticamente la aplicación gráfica**.
No hace falta ejecutar `pip install` manualmente. La descarga total puede ser
de varios GB; las ejecuciones posteriores reutilizan el entorno y los datos.

Si quieres forzar CPU aunque tengas NVIDIA:

```powershell
py -3.12 setup.py --cpu
```

También puedes importar los ZIP de Kaggle desde disco, como se explica en
[Dataset reproducible](#dataset-reproducible). Para abrir la app con datos propios, ejecuta

```powershell
py -3.12 setup.py --skip-dataset
```

> `setup.py` es un **instalador y lanzador**, no un paquete setuptools:
> no uses `pip install .`.

### 4. Seleccionar el intérprete correcto en PyCharm

Cuando termine el instalador, ve a **Settings → Project → Python Interpreter**,
elige **Add Interpreter → Add Local Interpreter → Existing** (el texto puede variar
entre versiones de PyCharm) y selecciona el Python ya creado:

```text
<carpeta del repositorio>\.venv\Scripts\python.exe
```

**No** selecciones el Python global ni crees otro `venv`: `.venv` es el entorno
utilizado por `setup.py`. Para reabrir la aplicación más adelante, usa de nuevo
`py -3.12 setup.py` en la terminal; si instalaste el modo CPU con `--cpu`,
vuelve a indicar `--cpu`.

### 5. Comprobar que funciona

En la ventana **Biomas de Minecraft** tienes dos formas de comprobarlo:

- **Entrenar desde cero:** pulsa **Explorar carpeta raíz…**, acepta la ruta del
  dataset preparado y activa entre **5 y 10 clases**. Para reconocer imágenes ajenas
  a Minecraft, marca **Null** junto con tus biomas. Por ejemplo, cinco biomas y
  `Null` dan seis salidas. Configura el entrenamiento y pulsa **Entrenar**.
- **Cargar un modelo ya entrenado:** pulsa **Cargar modelo / resultados…**
  y escoge un `biomas_cnn.pth` de `minecraft_biomas/resultados/`. Esto permite
  ver resultados y probar imágenes sin volver a entrenar; **requiere haber
  descargado esos modelos con Git LFS**.

Para iterar sobre una versión, pulsa **Cargar versión…** en **Datos y entrenamiento**.
Se recuperan los parámetros guardados, la arquitectura y las carpetas de los biomas
en el orden de las salidas. Si moviste las imágenes, **Vincular dataset…** permite
seleccionar su nueva raíz. En versiones anteriores conserva `resultados.json`
junto al modelo para recuperar las rutas originales.

Con **Reutilizar pesos** activado, **Entrenar** parte de los pesos de la versión activa.
Si la versión anterior carece de `Null`, desactiva **Reutilizar pesos** para entrenar
con la nueva lista de clases.
Las épocas indican cuántas épocas adicionales entrenar. El optimizador y su plan de
learning rate comienzan con los ajustes visibles. Cada iteración se guarda en una
carpeta nueva de `OutPut/`. En **Resultados → Guardar copia como…** puedes conservar
la versión activa con un nombre propio. En un barrido, todas las combinaciones parten de la
misma versión. Para comparar sobre la misma partición, conserva las imágenes, la
semilla, el límite por bioma y el porcentaje de validación.

En **Probar imagen** puedes seleccionar una captura de Minecraft para obtener
la predicción y los porcentajes de las clases del modelo cargado.
Para el resto de opciones consulta el [Manual de uso](docs/USO.md).

Si quieres comprobar además el código con los tests:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest tests -q
```

### 6. Si algo falla

| Síntoma | Qué comprobar |
| --- | --- |
| `py -3.12` no se reconoce | Instala Python 3.12 para Windows y comprueba `py -3.12 --version`. |
| Falta `tkinter` | Reinstala Python incluyendo Tcl/Tk y IDLE. |
| No se detecta CUDA o falla su instalación | Actualiza el driver NVIDIA o prueba `py -3.12 setup.py --cpu`. |
| Error al descargar Kaggle | Usa `--dataset-source` para los biomas o `--null-source` para Caltech-256. |
| Un `.pth` no carga y ocupa ~130 bytes | No se ha descargado de Git LFS: ejecuta `git lfs pull`. |
| PyCharm marca `torch` como inexistente | Selecciona el intérprete `.venv\Scripts\python.exe`. |

## Opciones del instalador

| Opción tras `py -3.12 setup.py` | Uso |
| --- | --- |
| `--cpu` | Instalar y ejecutar con PyTorch CPU. |
| `--cuda` | Exigir CUDA; informar si no está disponible. |
| `--install-only` | Preparar datos y dependencias sin abrir la ventana. |
| `--dataset-only` | Preparar solo los datos, sin PyTorch ni interfaz. |
| `--dataset-source "C:/Descargas/minecraft-biomes.zip"` | Importar un ZIP local en lugar de descargarlo. |
| `--dataset-source "C:/Datos/preprocessed_data"` | Copiar y renombrar una carpeta local, conservando el origen. |
| `--null-source "C:/Descargas/caltech256raw.zip"` | Leer el ZIP de Caltech-256. También admite la carpeta `Null` de otra instalación. |
| `--skip-dataset` | Trabajar con otros datos o solo cargar modelos, sin preparar el dataset. |
| `--reinstall` | Reinstalar dependencias en `.venv`. |

Para preparar ambos datasets desde ZIP locales, usa
`--dataset-only --dataset-source RUTA_BIOMAS --null-source RUTA_CALTECH`.
Si instalas con `--cpu`, úsalo de nuevo al abrir para mantener esa distribución.

## Dataset reproducible

Fuente: [Minecraft Biomes de Willow C en Kaggle](https://www.kaggle.com/datasets/willowc/minecraft-biomes),
versión 1, licencia CC0. Contiene **22.169 imágenes y 41 biomas**.
La descarga pública se ha probado sin credenciales. Si Kaggle rechaza la descarga,
puedes obtener el ZIP desde su web e importarlo con `--dataset-source`.

El instalador transforma `preprocessed_data/biome_ID` en
`minecraft_biomas/minecraft_biomas/nombre_del_bioma`, conservando exactamente los
nombres publicados anteriormente, incluido `Plains`. No cambia las imágenes ni
sus nombres de archivo. La correspondencia, recuentos y huellas SHA-256 están en
[`scripts/dataset_manifest.json`](scripts/dataset_manifest.json).

La clase **Null** reúne **2.048 imágenes**, ocho por cada una de las 256 categorías
de Caltech-256 (Griffin, Holub y Perona). Incluye bonsáis, palmeras, perros,
cucharas, cuchillos, cometas y galaxias. El instalador reproduce la misma selección
en cada equipo y la guarda en `minecraft_biomas/minecraft_biomas/Null`. La primera
descarga de Caltech ocupa 1,14 GB. Las fotos se guardan en JPEG RGB de **320 × 180 píxeles**, como las capturas
de Minecraft. El instalador conserva la proporción y recorta el centro a 16:9.
También convierte una muestra anterior desde disco. Git ignora estos archivos. [Caltech-256 Raw v1 en Kaggle](https://www.kaggle.com/datasets/yiklunchow/caltech256raw/versions/1) · [Publicación de Caltech](https://data.caltech.edu/records/nyy15-4j048)

Si ya tienes los 41 biomas preparados, vuelve a ejecutar `setup.py`. El instalador
comprueba sus huellas y añade las clases auxiliares que falten (`Null` y `snowy`). Las siguientes ejecuciones
verifican y reutilizan los datos locales.

### Clase agrupada `snowy`

El setup crea una carpeta `snowy` con 2.262 copias de las imágenes de
`snowy_tundra`, `snowy_mountains`, `snowy_beach`, `snowy_taiga`,
`snowy_taiga_hills` y `snowy_taiga_mountains`. Conserva los originales,
sus dimensiones y su contenido; los nombres de las copias llevan el prefijo
del bioma de origen. No incluye `frozen_ocean` ni `frozen_river`.
Si ya tienes el dataset, ejecuta `python setup.py --dataset-only`:
no es necesario descargar de nuevo los biomas ni reinstalar PyTorch.

**No selecciones `snowy` junto con ninguno de sus seis biomas originales
en el mismo entrenamiento.** Son copias de las mismas imágenes y tendrían
etiquetas contradictorias, además del riesgo de fuga entre train, validación
y test. Selecciona la clase agrupada o los biomas individuales, no ambos.
Los checkpoints anteriores conservan sus clases y no se convierten automáticamente.

La preparación se hace en una carpeta temporal y se valida antes de colocar el
resultado en su destino. Si hay un dataset existente incompleto o modificado,
**no se sobrescribe ni se borra**: muévelo a otra carpeta para regenerarlo, o usa
`--skip-dataset` para seguir trabajando con él. La misma opción permite abrir la
app sin conexión cuando se usan datos propios.

## Documentación y estructura

- [Manual de uso](docs/USO.md): datos, entrenamiento, validación, gráficas y predicción.
- [Arquitecturas JSON](docs/ARQUITECTURAS.md): formato de capas y ejemplos.
- `setup.py`: entrada única para instalar y ejecutar.
- `scripts/`: preparación del dataset, sin dependencias de PyTorch.
- `minecraft_biomas/app.py`: interfaz; `core.py`: datos y entrenamiento;
  `architectures.py`: construcción de redes; `plots.py`: gráficas.
- `tests/`: pruebas de datos, arquitecturas, entrenamiento e instalador.
- `minecraft_biomas/resultados/`: experimentos históricos publicados para ver
  la evolución y cargar redes entrenadas. `archivo_OutPut/` conserva las salidas antiguas.
- `OutPut/`: nuevos entrenamientos y destino inicial para exportar gráficas;
  Git solo guarda `.gitkeep`. El resto son archivos personales ignorados.
- `.venv/` y `minecraft_biomas/minecraft_biomas/`: dependencias y datos locales,
  generados por el instalador y excluidos de Git.

`setup.py` es un instalador/lanzador, no un archivo de empaquetado setuptools.
No se instala el proyecto con `pip install .`.

## Desarrollo y pruebas

```powershell
py -3.12 setup.py --cpu --skip-dataset --install-only
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest tests -q
```

En Linux sustituye `.\.venv\Scripts\python.exe` por `.venv/bin/python`.
Se utiliza `pytest` porque recoge tanto las pruebas `unittest` como las funciones
de prueba de arquitecturas. Las pruebas sintéticas de CPU no miden precisión
sobre Minecraft ni validan el rendimiento CUDA. Las pruebas del importador son
offline; la descarga completa se comprueba aparte con `--dataset-only`.

## Actualizar una copia existente

Antes del primer `git pull` que retire los datos de Git, copia fuera del repositorio
tu dataset, `OutPut` y cualquier configuración local que quieras conservar:
Git puede eliminar archivos que antes estaban versionados. Después puedes importar
la copia con `--dataset-source` y devolver tus salidas personales a `OutPut`.
Los modelos históricos siguen publicados. Las selecciones antiguas con rutas
absolutas de otro ordenador requieren volver a elegir las carpetas desde la app.

Los modelos e imágenes históricos usan Git LFS. Sigue la instalación de Git LFS
[antes de clonar](#1-instalar-los-requisitos-antes-de-clonar) y ejecuta `git lfs pull`.
Un ZIP de código de GitHub puede contener punteros LFS en lugar de los modelos.

Eliminar datos del árbol actual no borra los commits antiguos: reducir el tamaño
del historial requeriría una operación separada con copias de seguridad.

